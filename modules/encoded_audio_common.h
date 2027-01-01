#pragma once

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <fcntl.h>
#include <io.h>
#include <share.h>
#include <sys/stat.h>
#include <windows.h>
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

inline bool known_encoded_audio_format(std::string_view name) {
    return name == "mp3" || name == "ogg_opus" || name == "webm_opus" ||
           name == "ogg_vorbis" || name == "m4a";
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

enum class ToolStream {
    Stdout,
    Stderr,
};

struct ToolResult {
    int exit_code = -1;
    std::string output_text;
};

#if defined(_WIN32)
inline std::wstring quote_windows_argument(const std::wstring & argument) {
    if (!argument.empty() && argument.find_first_of(L" \t\n\v\"") == std::wstring::npos) {
        return argument;
    }
    std::wstring quoted(1, L'"');
    size_t backslashes = 0;
    for (const wchar_t character : argument) {
        if (character == L'\\') {
            ++backslashes;
        } else if (character == L'"') {
            quoted.append(backslashes * 2 + 1, L'\\');
            quoted.push_back(L'"');
            backslashes = 0;
        } else {
            quoted.append(backslashes, L'\\');
            backslashes = 0;
            quoted.push_back(character);
        }
    }
    quoted.append(backslashes * 2, L'\\');
    quoted.push_back(L'"');
    return quoted;
}
#endif

inline ToolResult run_tool(
    const std::string & program,
    const std::vector<std::string> & args,
    ToolStream capture = ToolStream::Stderr) {
    ToolResult result;
    const bool capture_stdout = capture == ToolStream::Stdout;
#if defined(_WIN32)
    std::wstring command_line =
        quote_windows_argument(std::filesystem::path(program).wstring());
    for (const auto & arg : args) {
        command_line.push_back(L' ');
        command_line += quote_windows_argument(std::filesystem::path(arg).wstring());
    }

    TemporaryAudioFile capture_file("log");
    SECURITY_ATTRIBUTES security{};
    security.nLength = sizeof(security);
    security.bInheritHandle = TRUE;
    const HANDLE capture_handle = CreateFileW(
        capture_file.path().c_str(),
        GENERIC_WRITE,
        FILE_SHARE_READ | FILE_SHARE_WRITE,
        &security,
        CREATE_ALWAYS,
        FILE_ATTRIBUTE_NORMAL,
        nullptr);
    if (capture_handle == INVALID_HANDLE_VALUE) {
        result.output_text = "failed to create " + program + " capture file: Windows error " +
            std::to_string(GetLastError());
        return result;
    }
    const HANDLE null_input = CreateFileW(
        L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &security,
        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    const DWORD null_input_error = null_input == INVALID_HANDLE_VALUE ? GetLastError() : 0;
    const HANDLE null_output = CreateFileW(
        L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &security,
        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    const DWORD null_output_error = null_output == INVALID_HANDLE_VALUE ? GetLastError() : 0;
    if (null_input == INVALID_HANDLE_VALUE || null_output == INVALID_HANDLE_VALUE) {
        const DWORD error = null_input == INVALID_HANDLE_VALUE ? null_input_error : null_output_error;
        CloseHandle(capture_handle);
        if (null_input != INVALID_HANDLE_VALUE) CloseHandle(null_input);
        if (null_output != INVALID_HANDLE_VALUE) CloseHandle(null_output);
        result.output_text = "failed to open NUL for " + program + ": Windows error " +
            std::to_string(error);
        return result;
    }

    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdInput = null_input;
    startup.hStdOutput = capture_stdout ? capture_handle : null_output;
    startup.hStdError = capture_stdout ? null_output : capture_handle;

    SIZE_T attribute_size = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &attribute_size);
    LPPROC_THREAD_ATTRIBUTE_LIST attribute_list = nullptr;
    if (attribute_size > 0) {
        attribute_list = static_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(
            HeapAlloc(GetProcessHeap(), 0, attribute_size));
    }
    bool attribute_ready = false;
    if (attribute_list != nullptr &&
        InitializeProcThreadAttributeList(attribute_list, 1, 0, &attribute_size)) {
        HANDLE inherited[] = {capture_handle, null_input, null_output};
        if (UpdateProcThreadAttribute(
                attribute_list, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                inherited, sizeof(inherited), nullptr, nullptr)) {
            attribute_ready = true;
        } else {
            DeleteProcThreadAttributeList(attribute_list);
        }
    }

    std::vector<wchar_t> command_buffer(command_line.begin(), command_line.end());
    command_buffer.push_back(L'\0');
    STARTUPINFOEXW startup_info{};
    PROCESS_INFORMATION process{};
    BOOL created = FALSE;
    DWORD launch_error = 0;
    if (attribute_ready) {
        startup_info.StartupInfo = startup;
        startup_info.StartupInfo.cb = sizeof(STARTUPINFOEXW);
        startup_info.lpAttributeList = attribute_list;
        created = CreateProcessW(
            nullptr, command_buffer.data(), nullptr, nullptr, TRUE,
            EXTENDED_STARTUPINFO_PRESENT, nullptr, nullptr,
            &startup_info.StartupInfo, &process);
        if (!created) launch_error = GetLastError();
        DeleteProcThreadAttributeList(attribute_list);
    } else {
        created = CreateProcessW(
            nullptr, command_buffer.data(), nullptr, nullptr, TRUE,
            0, nullptr, nullptr, &startup, &process);
        if (!created) launch_error = GetLastError();
    }
    if (attribute_list != nullptr) {
        HeapFree(GetProcessHeap(), 0, attribute_list);
    }
    CloseHandle(capture_handle);
    CloseHandle(null_input);
    CloseHandle(null_output);
    if (!created) {
        result.output_text = "failed to launch " + program + ": Windows error " +
            std::to_string(launch_error);
        return result;
    }

    WaitForSingleObject(process.hProcess, INFINITE);
    DWORD exit_code = 0;
    if (GetExitCodeProcess(process.hProcess, &exit_code)) {
        result.exit_code = static_cast<int>(exit_code);
    }
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);

    std::ifstream input(capture_file.path(), std::ios::binary);
    if (input) {
        char buffer[4096];
        for (;;) {
            input.read(buffer, sizeof(buffer));
            const auto count = input.gcount();
            if (count > 0) {
                result.output_text.append(buffer, static_cast<size_t>(count));
            }
            if (!input) break;
        }
    }
    return result;
#elif defined(__EMSCRIPTEN__)
    (void) args;
    (void) capture_stdout;
    result.output_text = program + ": external processes are unavailable in the browser";
    return result;
#else
    int pipe_fds[2];
    if (pipe(pipe_fds) != 0) {
        result.output_text = "failed to create " + program + " pipe: ";
        result.output_text += std::strerror(errno);
        return result;
    }

    std::vector<char *> argv;
    argv.reserve(args.size() + 2);
    argv.push_back(const_cast<char *>(program.c_str()));
    for (const auto & arg : args) {
        argv.push_back(const_cast<char *>(arg.c_str()));
    }
    argv.push_back(nullptr);

    posix_spawn_file_actions_t actions;
    const int actions_rc = posix_spawn_file_actions_init(&actions);
    if (actions_rc != 0) {
        result.output_text = "failed to initialize " + program + " spawn: ";
        result.output_text += std::strerror(actions_rc);
        close(pipe_fds[0]);
        close(pipe_fds[1]);
        return result;
    }
    posix_spawn_file_actions_adddup2(
        &actions, pipe_fds[1], capture_stdout ? STDOUT_FILENO : STDERR_FILENO);
    posix_spawn_file_actions_addclose(&actions, pipe_fds[0]);
    posix_spawn_file_actions_addclose(&actions, pipe_fds[1]);
    const int null_fd = open("/dev/null", O_WRONLY);
    const int other_fd = capture_stdout ? STDERR_FILENO : STDOUT_FILENO;
    if (null_fd >= 0 && null_fd != other_fd) {
        posix_spawn_file_actions_adddup2(&actions, null_fd, other_fd);
        posix_spawn_file_actions_addclose(&actions, null_fd);
    }

    pid_t pid = 0;
    const int spawn_rc = posix_spawnp(&pid, program.c_str(), &actions, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&actions);
    if (null_fd >= 0) close(null_fd);
    if (spawn_rc != 0) {
        result.output_text = "failed to launch " + program + ": ";
        result.output_text += std::strerror(spawn_rc);
        close(pipe_fds[0]);
        close(pipe_fds[1]);
        return result;
    }

    close(pipe_fds[1]);
    char buffer[4096];
    for (;;) {
        const ssize_t count = read(pipe_fds[0], buffer, sizeof(buffer));
        if (count > 0) {
            result.output_text.append(buffer, static_cast<size_t>(count));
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
            result.output_text = "failed waiting for " + program + ": ";
            result.output_text += std::strerror(errno);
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

inline ToolResult run_ffmpeg(const std::vector<std::string> & args) {
    std::vector<std::string> full_args{"-nostdin", "-y", "-hide_banner", "-loglevel", "error"};
    full_args.insert(full_args.end(), args.begin(), args.end());
    return run_tool("ffmpeg", full_args, ToolStream::Stderr);
}

inline bool ffmpeg_available() {
    static const bool available = run_ffmpeg({"-version"}).exit_code == 0;
    return available;
}

} // namespace minitts::server::frontends
