#pragma once

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#include <process.h>
#include <share.h>
#include <sys/stat.h>
#elif !defined(__EMSCRIPTEN__)
#include <fcntl.h>
#include <spawn.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
extern char ** environ;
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

inline std::string query_parameter(std::string_view query, std::string_view key) {
    size_t pos = 0;
    while (pos < query.size()) {
        const auto amp = query.find('&', pos);
        const auto pair = query.substr(pos, amp == std::string_view::npos ? std::string_view::npos : amp - pos);
        const auto eq = pair.find('=');
        if (pair.substr(0, eq) == key) {
            return eq == std::string_view::npos ? std::string() : std::string(pair.substr(eq + 1));
        }
        if (amp == std::string_view::npos) break;
        pos = amp + 1;
    }
    return {};
}

inline std::filesystem::path make_temp_audio_path(const std::string & extension) {
    const auto prefix = std::filesystem::temp_directory_path() / ("audiocpp_" + extension + "_XXXXXX");
#if defined(_WIN32)
    const auto wide = prefix.wstring();
    std::vector<wchar_t> buffer(wide.begin(), wide.end());
    buffer.push_back(L'\0');
    if (_wmktemp_s(buffer.data(), buffer.size()) != 0) {
        throw std::runtime_error("failed to create temporary audio file: " + std::string(std::strerror(errno)));
    }
    const std::filesystem::path path(buffer.data());
    int fd = -1;
    if (_wsopen_s(&fd, path.c_str(), _O_CREAT | _O_EXCL | _O_WRONLY | _O_BINARY, _SH_DENYNO,
                  _S_IREAD | _S_IWRITE) != 0 || fd < 0) {
        throw std::runtime_error(
            "failed to create temporary audio file: " + path.string() + ": " + std::strerror(errno));
    }
    _close(fd);
    return path;
#elif defined(__EMSCRIPTEN__)
    throw std::runtime_error("temporary files are unavailable in the browser");
#else
    const auto pattern = prefix.string();
    std::vector<char> buffer(pattern.begin(), pattern.end());
    buffer.push_back('\0');
    const int fd = mkstemp(buffer.data());
    if (fd < 0) {
        throw std::runtime_error("failed to create temporary audio file: " + std::string(std::strerror(errno)));
    }
    close(fd);
    return std::filesystem::path(buffer.data());
#endif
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
    std::vector<std::string> full_args{"-nostdin", "-y", "-hide_banner", "-loglevel", "error"};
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

    TemporaryAudioFile error_capture("log");
    const int error_fd = _wopen(error_capture.path().c_str(), _O_WRONLY | _O_TRUNC | _O_BINARY);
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
    if (std::FILE * capture = std::fopen(error_capture.path().string().c_str(), "rb")) {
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

    posix_spawn_file_actions_t actions;
    const int actions_rc = posix_spawn_file_actions_init(&actions);
    if (actions_rc != 0) {
        result.stderr_text = "failed to initialize ffmpeg spawn: ";
        result.stderr_text += std::strerror(actions_rc);
        close(pipe_fds[0]);
        close(pipe_fds[1]);
        return result;
    }
    posix_spawn_file_actions_adddup2(&actions, pipe_fds[1], STDERR_FILENO);
    posix_spawn_file_actions_addclose(&actions, pipe_fds[0]);
    posix_spawn_file_actions_addclose(&actions, pipe_fds[1]);
    const int null_fd = open("/dev/null", O_WRONLY);
    if (null_fd >= 0 && null_fd != STDOUT_FILENO) {
        posix_spawn_file_actions_adddup2(&actions, null_fd, STDOUT_FILENO);
        posix_spawn_file_actions_addclose(&actions, null_fd);
    }

    pid_t pid = 0;
    const int spawn_rc = posix_spawnp(&pid, "ffmpeg", &actions, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&actions);
    if (null_fd >= 0) close(null_fd);
    if (spawn_rc != 0) {
        result.stderr_text = "failed to launch ffmpeg: ";
        result.stderr_text += std::strerror(spawn_rc);
        close(pipe_fds[0]);
        close(pipe_fds[1]);
        return result;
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
