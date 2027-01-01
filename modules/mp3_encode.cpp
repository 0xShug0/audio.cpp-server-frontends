#include "frontend.h"

#include "common.h"
#include "encoded_audio_common.h"
#include "../common/base64.h"
#include <algorithm>
#include <iterator>
#include <limits>

#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/io/json.h"

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wold-style-cast"
#pragma GCC diagnostic ignored "-Wzero-as-null-pointer-constant"
#endif
#include <lame/lame.h>
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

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

struct Options {
    bool cbr;
    int bitrate;
    int quality;
};

Options options(const Value & body) {
    using namespace engine::io::json;
    if (!body.is_object()) throw std::runtime_error("expected MP3 options object");
    if (const auto * mode = body.find("mp3_mode"); mode && !mode->is_string())
        throw std::runtime_error("mp3_mode must be a string");
    for (const auto * key : {"mp3_bitrate", "mp3_quality"}) {
        const auto * value = body.find(key);
        if (value && (!value->is_number() || value->as_number() < 0 || value->as_number() > 320 ||
                      value->as_number() != static_cast<int>(value->as_number())))
            throw std::runtime_error(std::string(key) + " must be a valid integer");
    }
    const auto mode = optional_string(body, "mp3_mode", body.find("mp3_bitrate") ? "cbr" : "vbr");
    const int rate = optional_i32(body, "mp3_bitrate", 320);
    const int quality = optional_i32(body, "mp3_quality", 4);
    constexpr int rates[] = {64, 96, 128, 160, 192, 224, 256, 320};
    if (mode == "cbr") {
        if (body.find("mp3_quality") || std::find(std::begin(rates), std::end(rates), rate) == std::end(rates))
            throw std::runtime_error("CBR requires a supported mp3_bitrate in kbps and no mp3_quality");
    } else if (mode != "vbr" || body.find("mp3_bitrate") || quality < 0 || quality > 9) {
        throw std::runtime_error("use mp3_mode cbr or vbr; VBR takes mp3_quality 0-9 and no bitrate");
    }
    return {mode == "cbr", rate, quality};
}

class LameEncoder {
public:
    LameEncoder() : handle_(lame_init()) {
        if (handle_ == nullptr) {
            throw std::runtime_error("failed to initialize MP3 encoder");
        }
    }

    LameEncoder(const LameEncoder &) = delete;
    LameEncoder & operator=(const LameEncoder &) = delete;

    ~LameEncoder() {
        if (handle_ != nullptr) {
            lame_close(handle_);
        }
    }

    lame_t get() const { return handle_; }

private:
    lame_t handle_ = nullptr;
};

std::string encode_mp3(const engine::audio::WavData & audio, const Options & opts, int * output_rate = nullptr) {
    if (audio.sample_rate < 8000 || audio.sample_rate > 384000 || audio.samples.empty()) {
        throw std::runtime_error("MP3 requires nonempty audio at 8000-384000 Hz");
    }
    if (audio.channels != 1 && audio.channels != 2) {
        throw std::runtime_error("MP3 output supports mono or stereo audio");
    }
    if (audio.samples.size() % static_cast<size_t>(audio.channels) != 0) {
        throw std::runtime_error("MP3 output sample count must be divisible by channel count");
    }

    const auto frames = audio.samples.size() / static_cast<size_t>(audio.channels);
    if (frames > static_cast<size_t>((std::numeric_limits<int>::max)()))
        throw std::runtime_error("MP3 input too large");
    const auto frame_count = static_cast<int>(frames);
    LameEncoder encoder;
    if (lame_set_in_samplerate(encoder.get(), audio.sample_rate) < 0 ||
        lame_set_num_channels(encoder.get(), audio.channels) < 0 ||
        lame_set_VBR(encoder.get(), opts.cbr ? vbr_off : vbr_default) < 0 ||
        (opts.cbr ? lame_set_brate(encoder.get(), opts.bitrate)
                  : lame_set_VBR_q(encoder.get(), opts.quality)) < 0 ||
        (opts.cbr && opts.bitrate > 160 && audio.sample_rate < 32000 &&
            lame_set_out_samplerate(encoder.get(), 32000) < 0) ||
        lame_set_quality(encoder.get(), 2) < 0 ||
        lame_init_params(encoder.get()) < 0) {
        throw std::runtime_error("failed to configure MP3 encoder");
    }

    const int rate = lame_get_out_samplerate(encoder.get());
    if (output_rate) *output_rate = rate;
    // High CBR settings may upsample speech to MPEG-1 rates.
    const double capacity = 1.25 * frame_count * (std::max)(rate, audio.sample_rate) / audio.sample_rate + 7200;
    if (capacity > (std::numeric_limits<int>::max)()) throw std::runtime_error("MP3 output too large");
    std::vector<unsigned char> encoded(static_cast<size_t>(capacity));
    int written = 0;
    if (audio.channels == 1) {
        written = lame_encode_buffer_ieee_float(
            encoder.get(),
            audio.samples.data(),
            nullptr,
            frame_count,
            encoded.data(),
            static_cast<int>(encoded.size()));
    } else {
        written = lame_encode_buffer_interleaved_ieee_float(
            encoder.get(),
            audio.samples.data(),
            frame_count,
            encoded.data(),
            static_cast<int>(encoded.size()));
    }
    if (written < 0) {
        throw std::runtime_error("failed to encode MP3 output");
    }

    int offset = written;
    const int flushed = lame_encode_flush(
        encoder.get(),
        encoded.data() + offset,
        static_cast<int>(encoded.size()) - offset);
    if (flushed < 0) {
        throw std::runtime_error("failed to flush MP3 output");
    }
    offset += flushed;
    return std::string(reinterpret_cast<const char *>(encoded.data()), static_cast<size_t>(offset));
}

Value encode_track(const Value & track, const Options & opts) {
    const auto * audio = track.find("audio");
    if (!audio || !audio->is_string()) return track;
    const auto bytes = app::base64_decode(audio->as_string());
    const auto wav = engine::audio::read_wav_f32(
        std::string_view(reinterpret_cast<const char *>(bytes.data()), bytes.size()));
    int rate = 0;
    const auto mp3 = encode_mp3(wav, opts, &rate);
    auto fields = track.as_object();
    fields["sample_rate"] = Value::make_number(rate);
    fields["audio"] = Value::make_string(app::base64_encode(
        reinterpret_cast<const uint8_t *>(mp3.data()), mp3.size()));
    fields["format"] = Value::make_string("mp3");
    return Value::make_object(std::move(fields));
}

class Mp3EncodeModule final : public ServerFrontendModule {
public:
    std::string_view name() const override { return "mp3_encode"; }

    std::optional<FrontendPreContract> pre_contract() const override {
        return FrontendPreContract{
            "POST",
            "/v1/audio/speech",
            frontend_contracts::client_mp3_speech_request,
            frontend_contracts::core_wav_speech_request,
        };
    }

    std::optional<FrontendPostContract> post_contract() const override {
        return FrontendPostContract{
            "POST",
            "/v1/audio/speech",
            frontend_contracts::core_wav_speech_response,
            frontend_contracts::client_mp3_speech_response,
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
            if (!requested.empty() && requested != "mp3") {
                request.response = error_response(
                    400,
                    frontends::known_encoded_audio_format(requested)
                        ? "audio format " + requested + " is not enabled in this build"
                        : "audio encode format=" + requested + " requires the audio_encode module",
                    "invalid_request_error");
                return;
            }
            try {
                const auto it = http.headers.find("x-mp3-options");
                const auto opts = options(engine::io::json::parse(it == http.headers.end() ? "{}" : it->second));
                const auto wav = engine::audio::read_wav_f32(std::string_view(http.body));
                HttpResponse result;
                result.content_type = "audio/mpeg";
                result.body = encode_mp3(wav, opts);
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
        if (requested_format != "mp3") {
            if (frontends::known_encoded_audio_format(requested_format)) {
                if (!frontends::encoded_audio_format_registered(requested_format)) {
                    request.response = error_response(
                        400,
                        "audio format " + requested_format + " is not enabled in this build",
                        "invalid_request_error");
                    return;
                }
                return;
            }
            if (task) {
                return;
            }
            request.response = error_response(
                400,
                "server frontend supports speech response_format=mp3; unsupported response_format=" +
                    requested_format,
                "invalid_request_error");
            return;
        }
        if (body.find("stream_format") != nullptr || frontends::bool_field(body, "stream", false)) {
            request.response = error_response(
                400,
                "server frontend supports response_format=mp3 only for non-streaming speech",
                "invalid_request_error");
            return;
        }

        try {
            (void) options(body);
        } catch (const std::exception & e) {
            request.response = error_response(400, e.what(), "invalid_request_error");
            return;
        }
        for (const auto * key : {"mp3_mode", "mp3_bitrate", "mp3_quality"}) fields.erase(key);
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
        if (frontends::lower_ascii(engine::io::json::optional_string(body, "response_format", "wav")) != "mp3") return;
        const auto opts = options(body);
        if (http.path == "/v1/tasks/run") {
            auto result = encode_track(engine::io::json::parse(response.response.body), opts);
            if (const auto * tracks = result.find("named_audio_outputs"); tracks && tracks->is_array()) {
                Value::Array encoded;
                for (const auto & track : tracks->as_array()) encoded.push_back(encode_track(track, opts));
                auto fields = result.as_object();
                fields["named_audio_outputs"] = Value::make_array(std::move(encoded));
                result = Value::make_object(std::move(fields));
            }
            response.response.body = engine::io::json::stringify(result);
            return;
        }
        if (frontends::media_type_from_header_value(response.response.content_type) != "audio/wav") {
            throw std::runtime_error("speech MP3 frontend expected core audio/wav response");
        }

        const auto wav = engine::audio::read_wav_f32(
            std::string_view(response.response.body.data(), response.response.body.size()));
        response.response.content_type = "audio/mpeg";
        response.response.body = encode_mp3(wav, opts);
    }
};

std::unique_ptr<ServerFrontendModule> make_mp3_encode_module() {
    return std::make_unique<Mp3EncodeModule>();
}

} // namespace

void register_mp3_encode_module(ServerFrontendRegistry & registry) {
    frontends::register_encoded_audio_format("mp3");
    registry.add(make_mp3_encode_module);
}

} // namespace minitts::server
