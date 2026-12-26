#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#include <process.h>
#include <sys/stat.h>
#else
#include <fcntl.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace minitts::server::frontends {

inline std::vector<std::string> & encoded_audio_format_registry() {
    static std::vector<std::string> names;
    return names;
}

inline void register_encoded_audio_format(const std::string & name) {
    auto & names = encoded_audio_format_registry();
    if (std::find(names.begin(), names.end(), name) == names.end()) {
        names.push_back(name);
    }
}

inline bool encoded_audio_format_registered(std::string_view name) {
    const auto & names = encoded_audio_format_registry();
    return std::find(names.begin(), names.end(), std::string(name)) != names.end();
}

inline std::vector<std::string> encoded_audio_format_names() {
    return encoded_audio_format_registry();
}

inline std::string encoded_audio_formats_json() {
    std::string json = "{\"formats\":[\"wav\"";
    for (const auto & name : encoded_audio_format_names()) {
        json += ",\"";
        json += name;
        json += '"';
    }
    json += "]}";
    return json;
}

inline std::filesystem::path make_temp_audio_path(const std::string & extension) {
    static std::atomic<uint64_t> counter{0};
    const auto stamp = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
#if defined(_WIN32)
    const int pid = _getpid();
#else
    const int pid = static_cast<int>(getpid());
#endif
    const auto name = "audiocpp_" + std::to_string(pid) + "_" + std::to_string(stamp) + "_" +
                      std::to_string(counter.fetch_add(1)) + "." + extension;
    return std::filesystem::temp_directory_path() / name;
}

class TemporaryAudioFile {
public:
    explicit TemporaryAudioFile(const std::string & extension) : path_(make_temp_audio_path(extension)) {}

    TemporaryAudioFile(const TemporaryAudioFile &) = delete;
    TemporaryAudioFile & operator=(const TemporaryAudioFile &) = delete;

    ~TemporaryAudioFile() {
        std::error_code ignored;
        std::filesystem::remove(path_, ignored);
    }

    const std::filesystem::path & path() const { return path_; }

private:
    std::filesystem::path path_;
};

struct FfmpegResult {
    int exit_code = -1;
    std::string stderr_text;
};

inline FfmpegResult run_ffmpeg(const std::vector<std::string> & args) {
    FfmpegResult result;
    std::vector<std::string> full_args{"-y", "-hide_banner", "-loglevel", "error"};
    full_args.insert(full_args.end(), args.begin(), args.end());

#if defined(_WIN32)
    std::vector<std::wstring> wide_args;
    wide_args.reserve(full_args.size() + 1);
    wide_args.push_back(L"ffmpeg");
    for (const auto & arg : full_args) {
        wide_args.push_back(std::filesystem::path(arg).wstring());
    }
    std::vector<const wchar_t *> argv;
    argv.reserve(wide_args.size() + 1);
    for (const auto & arg : wide_args) {
        argv.push_back(arg.c_str());
    }
    argv.push_back(nullptr);

    const auto error_path = make_temp_audio_path("log");
    const int error_fd = _wopen(error_path.c_str(), _O_CREAT | _O_TRUNC | _O_WRONLY | _O_BINARY, _S_IREAD | _S_IWRITE);
    const int saved_stderr = _dup(_fileno(stderr));
    const int saved_stdout = _dup(_fileno(stdout));
    if (error_fd >= 0) {
        _dup2(error_fd, _fileno(stderr));
        _close(error_fd);
    }
    const int null_fd = _wopen(L"NUL", _O_WRONLY | _O_BINARY);
    if (null_fd >= 0) {
        _dup2(null_fd, _fileno(stdout));
        _close(null_fd);
    }

    const intptr_t rc = _wspawnvp(_P_WAIT, wide_args.front().c_str(), argv.data());
    std::fflush(stderr);
    std::fflush(stdout);
    if (saved_stderr >= 0) {
        _dup2(saved_stderr, _fileno(stderr));
        _close(saved_stderr);
    }
    if (saved_stdout >= 0) {
        _dup2(saved_stdout, _fileno(stdout));
        _close(saved_stdout);
    }
    if (rc == -1) {
        result.stderr_text = "failed to launch ffmpeg: ";
        result.stderr_text += std::strerror(errno);
    } else {
        result.exit_code = static_cast<int>(rc);
    }
    if (std::FILE * capture = std::fopen(error_path.string().c_str(), "rb")) {
        char buffer[4096];
        for (;;) {
            const size_t count = std::fread(buffer, 1, sizeof(buffer), capture);
            if (count > 0) {
                result.stderr_text.append(buffer, count);
            }
            if (count < sizeof(buffer)) break;
        }
        std::fclose(capture);
    }
    std::error_code ignored;
    std::filesystem::remove(error_path, ignored);
    return result;
#elif defined(__EMSCRIPTEN__)
    result.stderr_text = "external processes are unavailable in the browser";
    return result;
#else
    int pipe_fds[2];
    if (pipe(pipe_fds) != 0) {
        result.stderr_text = "failed to create ffmpeg pipe: ";
        result.stderr_text += std::strerror(errno);
        return result;
    }

    std::vector<char *> argv;
    argv.reserve(full_args.size() + 2);
    argv.push_back(const_cast<char *>("ffmpeg"));
    for (const auto & arg : full_args) {
        argv.push_back(const_cast<char *>(arg.c_str()));
    }
    argv.push_back(nullptr);

    const pid_t pid = fork();
    if (pid < 0) {
        result.stderr_text = "failed to launch ffmpeg: ";
        result.stderr_text += std::strerror(errno);
        close(pipe_fds[0]);
        close(pipe_fds[1]);
        return result;
    }
    if (pid == 0) {
        close(pipe_fds[0]);
        if (dup2(pipe_fds[1], STDERR_FILENO) < 0) _exit(127);
        close(pipe_fds[1]);
        const int null_fd = open("/dev/null", O_WRONLY);
        if (null_fd >= 0) {
            dup2(null_fd, STDOUT_FILENO);
            close(null_fd);
        }
        execvp("ffmpeg", argv.data());
        _exit(127);
    }

    close(pipe_fds[1]);
    char buffer[4096];
    for (;;) {
        const ssize_t count = read(pipe_fds[0], buffer, sizeof(buffer));
        if (count > 0) {
            result.stderr_text.append(buffer, static_cast<size_t>(count));
        } else if (count < 0 && errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
    close(pipe_fds[0]);

    int status = 0;
    for (;;) {
        if (waitpid(pid, &status, 0) >= 0) break;
        if (errno != EINTR) {
            result.stderr_text = "failed waiting for ffmpeg: ";
            result.stderr_text += std::strerror(errno);
            return result;
        }
    }
    if (WIFEXITED(status)) {
        result.exit_code = WEXITSTATUS(status);
    } else if (WIFSIGNALED(status)) {
        result.exit_code = 128 + WTERMSIG(status);
    }
    return result;
#endif
}

inline bool ffmpeg_available() {
    static const bool available = run_ffmpeg({"-version"}).exit_code == 0;
    return available;
}

} // namespace minitts::server::frontends
