#include "frontend.h"

#include "common.h"
#include "encoded_audio_common.h"
#include "../common/base64.h"

#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/audio/wav_writer.h"
#include "engine/framework/io/json.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace minitts::server {
namespace {

using engine::io::json::Value;

bool is_speech_request(const HttpRequest & request) {
    return request.method == "POST" && request.path == "/v1/audio/speech";
}

bool core_speech_format(std::string_view response_format) {
    return response_format == "wav" ||
           response_format == "json" ||
           response_format == "b64_json";
}

enum class OutputSampleRate {
    PreserveInput,
    Fixed48000,
    AacSupported,
};

struct EncodedFormat {
    std::string name;
    std::string content_type;
    std::vector<std::string> args;
    OutputSampleRate sample_rate;
};

bool aac_supported_sample_rate(int rate) {
    constexpr int rates[] = {7350, 8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000, 64000, 88200, 96000};
    for (const int supported : rates) {
        if (supported == rate) return true;
    }
    return false;
}

const std::vector<EncodedFormat> & audio_encode_formats() {
    static const std::vector<EncodedFormat> formats = [] {
        std::vector<EncodedFormat> rows;
#if defined(AUDIOCPP_AUDIO_ENCODE_OGG_OPUS)
        rows.push_back({"ogg_opus", "audio/ogg",
            {"-c:a", "libopus", "-b:a", "96k", "-ar", "48000", "-f", "ogg"}, OutputSampleRate::Fixed48000});
#endif
#if defined(AUDIOCPP_AUDIO_ENCODE_WEBM_OPUS)
        rows.push_back({"webm_opus", "audio/webm",
            {"-c:a", "libopus", "-b:a", "96k", "-ar", "48000", "-f", "webm"}, OutputSampleRate::Fixed48000});
#endif
#if defined(AUDIOCPP_AUDIO_ENCODE_OGG_VORBIS)
        rows.push_back({"ogg_vorbis", "audio/ogg",
            {"-c:a", "libvorbis", "-q:a", "5", "-f", "ogg"}, OutputSampleRate::PreserveInput});
#endif
#if defined(AUDIOCPP_AUDIO_ENCODE_M4A)
        rows.push_back({"m4a", "audio/mp4",
            {"-c:a", "aac", "-b:a", "128k", "-f", "ipod"}, OutputSampleRate::AacSupported});
#endif
        return rows;
    }();
    return formats;
}

const EncodedFormat * find_audio_encode_format(std::string_view name) {
    const auto & formats = audio_encode_formats();
    const auto it = std::find_if(formats.begin(), formats.end(),
        [name](const EncodedFormat & format) { return std::string_view(format.name) == name; });
    return it == formats.end() ? nullptr : &*it;
}

std::string trim_error_text(std::string text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    const auto last = text.find_last_not_of(" \t\r\n");
    return text.substr(first, last - first + 1);
}

std::string read_encoded_file(const std::filesystem::path & path, std::string_view format_name) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("failed to open encoded " + std::string(format_name) + " output");
    }
    input.seekg(0, std::ios::end);
    const auto size = input.tellg();
    if (size < 0) {
        throw std::runtime_error("failed to size encoded " + std::string(format_name) + " output");
    }
    input.seekg(0, std::ios::beg);
    std::string data(static_cast<size_t>(size), '\0');
    if (!data.empty()) {
        input.read(data.data(), static_cast<std::streamsize>(data.size()));
        if (!input) {
            throw std::runtime_error("failed to read encoded " + std::string(format_name) + " output");
        }
    }
    return data;
}

std::string encode_with_ffmpeg(
    const engine::audio::WavData & audio,
    const EncodedFormat & format,
    int * output_rate = nullptr) {
    if (audio.sample_rate <= 0 || audio.channels <= 0 || audio.samples.empty()) {
        throw std::runtime_error(format.name + " requires nonempty audio");
    }
    int rate = audio.sample_rate;
    if (format.sample_rate == OutputSampleRate::Fixed48000) {
        rate = 48000;
    } else if (format.sample_rate == OutputSampleRate::AacSupported && !aac_supported_sample_rate(audio.sample_rate)) {
        throw std::runtime_error(format.name + " (AAC) does not support " + std::to_string(audio.sample_rate) +
            " Hz input; supported rates are 7350, 8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000, "
            "64000, 88200 and 96000 Hz");
    }
    if (!frontends::ffmpeg_available()) {
        throw std::runtime_error("audio format " + format.name + " requires the ffmpeg executable");
    }

    frontends::TemporaryAudioFile input("wav");
    frontends::TemporaryAudioFile output(format.name);
    engine::audio::write_pcm16_wav(input.path(), audio.sample_rate, audio.channels, audio.samples);

    std::vector<std::string> args{"-i", input.path().string()};
    args.insert(args.end(), format.args.begin(), format.args.end());
    args.push_back(output.path().string());
    const auto result = frontends::run_ffmpeg(args);
    if (result.exit_code != 0) {
        const auto detail = trim_error_text(result.output_text);
        throw std::runtime_error("failed to encode " + format.name + " audio" +
            (detail.empty() ? ": ffmpeg exited with status " + std::to_string(result.exit_code)
                            : ": " + detail));
    }
    if (output_rate) *output_rate = rate;
    return read_encoded_file(output.path(), format.name);
}

Value encode_track(const Value & track, const EncodedFormat & format) {
    const auto * audio = track.find("audio");
    if (!audio || !audio->is_string()) return track;
    const auto bytes = app::base64_decode(audio->as_string());
    const auto wav = engine::audio::read_wav_f32(
        std::string_view(reinterpret_cast<const char *>(bytes.data()), bytes.size()));
    int rate = 0;
    const auto encoded = encode_with_ffmpeg(wav, format, &rate);
    auto fields = track.as_object();
    fields["sample_rate"] = Value::make_number(rate);
    fields["audio"] = Value::make_string(app::base64_encode(
        reinterpret_cast<const uint8_t *>(encoded.data()), encoded.size()));
    fields["format"] = Value::make_string(format.name);
    return Value::make_object(std::move(fields));
}

class AudioEncodeModule final : public ServerFrontendModule {
public:
    std::string_view name() const override { return "audio_encode"; }

    std::optional<FrontendPreContract> pre_contract() const override {
        return FrontendPreContract{
            "POST",
            "/v1/audio/speech",
            frontend_contracts::any,
            frontend_contracts::any,
        };
    }

    std::optional<FrontendPostContract> post_contract() const override {
        return FrontendPostContract{
            "POST",
            "/v1/audio/speech",
            frontend_contracts::any,
            frontend_contracts::any,
        };
    }

    void pre_process(ServerFrontendContext & context, ServerFrontendRequest & request) override {
        (void) context;
        const auto & http = request.request;
        if (http.method == "GET" && http.path == "/v1/audio/formats") {
            request.response = json_response(frontends::encoded_audio_formats_json());
            return;
        }
        if (http.method == "POST" && http.path == "/v1/audio/encode") {
            const auto requested = frontends::lower_ascii(frontends::query_parameter(http.query, "format"));
            const auto format_name = requested.empty() ? std::string("mp3") : requested;
            if (format_name == "mp3") {
                if (!frontends::encoded_audio_format_registered("mp3")) {
                    request.response = error_response(
                        400,
                        "audio format mp3 is not enabled in this build",
                        "invalid_request_error");
                }
                return;
            }
            const auto * format = find_audio_encode_format(format_name);
            if (format == nullptr) {
                request.response = error_response(
                    400,
                    frontends::known_encoded_audio_format(format_name)
                        ? "audio format " + format_name + " is not enabled in this build"
                        : "unsupported audio encode format=" + format_name,
                    "invalid_request_error");
                return;
            }
            try {
                const auto wav = engine::audio::read_wav_f32(std::string_view(http.body));
                HttpResponse result;
                result.content_type = format->content_type;
                result.body = encode_with_ffmpeg(wav, *format);
                request.response = std::move(result);
            } catch (const std::exception & e) {
                request.response = error_response(400, e.what(), "invalid_request_error");
            }
            return;
        }

        const bool task = http.method == "POST" && http.path == "/v1/tasks/run";
        if ((!is_speech_request(http) && !task) || !frontends::is_json_request(http)) {
            return;
        }
        const auto body = engine::io::json::parse(request.request.body);
        if (!body.is_object()) {
            return;
        }

        auto fields = body.as_object();
        const auto requested_format =
            frontends::lower_ascii(engine::io::json::optional_string(body, "response_format", "wav"));
        if (core_speech_format(requested_format)) {
            return;
        }
        const auto * format = find_audio_encode_format(requested_format);
        if (format == nullptr) {
            if (frontends::known_encoded_audio_format(requested_format) &&
                !frontends::encoded_audio_format_registered(requested_format)) {
                request.response = error_response(
                    400,
                    "audio format " + requested_format + " is not enabled in this build",
                    "invalid_request_error");
            }
            return;
        }
        if (!frontends::ffmpeg_available()) {
            request.response = error_response(
                400,
                "audio format " + format->name + " requires the ffmpeg executable",
                "invalid_request_error");
            return;
        }
        if (body.find("stream_format") != nullptr || frontends::bool_field(body, "stream", false)) {
            request.response = error_response(
                400,
                "server frontend supports response_format=" + format->name + " only for non-streaming speech",
                "invalid_request_error");
            return;
        }

        if (task) fields.erase("response_format");
        else fields["response_format"] = Value::make_string("wav");
        request.request = frontends::json_forward_request(request.request, std::move(fields));
    }

    void post_process(ServerFrontendContext & context, ServerFrontendResponse & response) override {
        (void) context;
        const auto & http = response.original_request;
        if (response.response.status != 200 || http.method != "POST" ||
            (!is_speech_request(http) && http.path != "/v1/tasks/run") || !frontends::is_json_request(http)) {
            return;
        }
        const auto body = engine::io::json::parse(http.body);
        if (!body.is_object()) {
            return;
        }
        const auto requested_format =
            frontends::lower_ascii(engine::io::json::optional_string(body, "response_format", "wav"));
        const auto * format = find_audio_encode_format(requested_format);
        if (format == nullptr) {
            return;
        }
        if (http.path == "/v1/tasks/run") {
            auto result = encode_track(engine::io::json::parse(response.response.body), *format);
            if (const auto * tracks = result.find("named_audio_outputs"); tracks && tracks->is_array()) {
                Value::Array encoded;
                for (const auto & track : tracks->as_array()) encoded.push_back(encode_track(track, *format));
                auto fields = result.as_object();
                fields["named_audio_outputs"] = Value::make_array(std::move(encoded));
                result = Value::make_object(std::move(fields));
            }
            response.response.body = engine::io::json::stringify(result);
            return;
        }
        if (frontends::media_type_from_header_value(response.response.content_type) != "audio/wav") {
            throw std::runtime_error("speech " + format->name + " frontend expected core audio/wav response");
        }

        const auto wav = engine::audio::read_wav_f32(
            std::string_view(response.response.body.data(), response.response.body.size()));
        response.response.content_type = format->content_type;
        response.response.body = encode_with_ffmpeg(wav, *format);
    }
};

std::unique_ptr<ServerFrontendModule> make_audio_encode_module() {
    return std::make_unique<AudioEncodeModule>();
}

} // namespace

void register_audio_encode_module(ServerFrontendRegistry & registry) {
    if (frontends::ffmpeg_available()) {
        for (const auto & format : audio_encode_formats()) {
            frontends::register_encoded_audio_format(format.name);
        }
    }
    registry.add(make_audio_encode_module);
}

} // namespace minitts::server
