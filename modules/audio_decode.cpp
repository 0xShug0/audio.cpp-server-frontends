#include "frontend.h"
#include "multipart.h"

#include "common.h"
#include "encoded_audio_common.h"

#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/audio/wav_writer.h"
#include "engine/framework/debug/trace.h"
#include "engine/framework/io/json.h"
#include "engine/framework/runtime/errors.h"

#include <nestegg/nestegg.h>
#include <opusfile.h>

#include <algorithm>
#include <cmath>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wdouble-promotion"
#pragma GCC diagnostic ignored "-Wold-style-cast"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wzero-as-null-pointer-constant"
#endif
#define MA_NO_DEVICE_IO
#define MA_NO_ENCODING
#define MA_NO_ENGINE
#define MA_NO_GENERATION
#define MA_NO_NODE_GRAPH
#define MA_NO_RESOURCE_MANAGER
#define MA_NO_THREADING
#define MA_NO_WAV
#define MINIAUDIO_IMPLEMENTATION
#include "miniaudio.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace minitts::server {
namespace {

using engine::io::json::Value;

enum class EncodedAudioFormat {
    Unknown,
    Mp3,
    Flac,
    OggOpus,
    WebmOpus,
#if defined(AUDIOCPP_AUDIO_DECODE_OGG_VORBIS)
    OggVorbis,
#endif
#if defined(AUDIOCPP_AUDIO_DECODE_MP4_AAC)
    Mp4Aac,
#endif
};

std::string lower_extension(const std::filesystem::path & path) {
    return frontends::lower_ascii(path.extension().string());
}

EncodedAudioFormat format_from_extension(std::string_view ext) {
    if (ext == ".mp3" || ext == ".mpa" || ext == ".mpeg") {
        return EncodedAudioFormat::Mp3;
    }
#if defined(AUDIOCPP_AUDIO_DECODE_OGG_VORBIS)
    if (ext == ".opus") return EncodedAudioFormat::OggOpus;
    if (ext == ".ogg" || ext == ".oga") return EncodedAudioFormat::Unknown;
#else
    if (ext == ".ogg" || ext == ".opus" || ext == ".oga") {
        return EncodedAudioFormat::OggOpus;
    }
#endif
    if (ext == ".webm" || ext == ".weba") return EncodedAudioFormat::WebmOpus;
    if (ext == ".flac") {
        return EncodedAudioFormat::Flac;
    }
#if defined(AUDIOCPP_AUDIO_DECODE_MP4_AAC)
    if (ext == ".mp4" || ext == ".m4a" || ext == ".mov") {
        return EncodedAudioFormat::Mp4Aac;
    }
#endif
    return EncodedAudioFormat::Unknown;
}

EncodedAudioFormat sniff_format(std::string_view data) {
    const auto * bytes = reinterpret_cast<const uint8_t *>(data.data());
    if (data.substr(0, 4) == "\x1a\x45\xdf\xa3" && nestegg_sniff_webm(bytes, data.size()) == 1) {
        return EncodedAudioFormat::WebmOpus;
    }
    if (data.substr(0, 4) == "OggS" && op_test(nullptr, bytes, data.size()) == 0) {
        return EncodedAudioFormat::OggOpus;
    }
#if defined(AUDIOCPP_AUDIO_DECODE_OGG_VORBIS)
    if (data.substr(0, 4) == "OggS") {
        const auto head = data.substr(0, (std::min)(data.size(), size_t{4096}));
        if (head.find("\x01vorbis") != std::string_view::npos) {
            return EncodedAudioFormat::OggVorbis;
        }
    }
#endif
    if (data.size() >= 4 && bytes[0] == 'f' && bytes[1] == 'L' && bytes[2] == 'a' && bytes[3] == 'C') {
        return EncodedAudioFormat::Flac;
    }
    if (data.size() >= 3 && bytes[0] == 'I' && bytes[1] == 'D' && bytes[2] == '3') {
        return EncodedAudioFormat::Mp3;
    }
    if (data.size() >= 2 && bytes[0] == 0xff && (bytes[1] & 0xe0u) == 0xe0u) {
        return EncodedAudioFormat::Mp3;
    }
#if defined(AUDIOCPP_AUDIO_DECODE_MP4_AAC)
    if (data.size() >= 8 && data.substr(4, 4) == "ftyp") {
        return EncodedAudioFormat::Mp4Aac;
    }
#endif
    return EncodedAudioFormat::Unknown;
}

EncodedAudioFormat sniff_format(const std::vector<uint8_t> & data) {
    const auto * bytes = reinterpret_cast<const char *>(data.data());
    return sniff_format(std::string_view(bytes, data.size()));
}

ma_encoding_format miniaudio_encoding_format(EncodedAudioFormat format) {
    switch (format) {
        case EncodedAudioFormat::Mp3:
            return ma_encoding_format_mp3;
        case EncodedAudioFormat::Flac:
            return ma_encoding_format_flac;
        case EncodedAudioFormat::WebmOpus:
        case EncodedAudioFormat::OggOpus:
#if defined(AUDIOCPP_AUDIO_DECODE_OGG_VORBIS)
        case EncodedAudioFormat::OggVorbis:
#endif
#if defined(AUDIOCPP_AUDIO_DECODE_MP4_AAC)
        case EncodedAudioFormat::Mp4Aac:
#endif
        case EncodedAudioFormat::Unknown:
            break;
    }
    throw std::runtime_error("unsupported encoded audio input format");
}

std::string format_name(EncodedAudioFormat format) {
    switch (format) {
        case EncodedAudioFormat::Mp3:
            return "MP3";
        case EncodedAudioFormat::Flac:
            return "FLAC";
        case EncodedAudioFormat::OggOpus:
            return "Ogg/Opus";
#if defined(AUDIOCPP_AUDIO_DECODE_OGG_VORBIS)
        case EncodedAudioFormat::OggVorbis:
            return "Ogg/Vorbis";
#endif
        case EncodedAudioFormat::WebmOpus:
            return "WebM/Opus";
#if defined(AUDIOCPP_AUDIO_DECODE_MP4_AAC)
        case EncodedAudioFormat::Mp4Aac:
            return "MP4/AAC";
#endif
        case EncodedAudioFormat::Unknown:
            break;
    }
    return "audio";
}

std::vector<uint8_t> read_file_bytes(const std::filesystem::path & path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("could not open encoded audio input: " + path.string());
    }
    input.seekg(0, std::ios::end);
    const auto size = input.tellg();
    if (size < 0) {
        throw std::runtime_error("failed to size encoded audio input: " + path.string());
    }
    input.seekg(0, std::ios::beg);
    std::vector<uint8_t> data(static_cast<size_t>(size));
    if (!data.empty()) {
        input.read(reinterpret_cast<char *>(data.data()), static_cast<std::streamsize>(data.size()));
        if (!input) {
            throw std::runtime_error("failed to read encoded audio input: " + path.string());
        }
    }
    return data;
}

class MiniaudioDecoder {
public:
    MiniaudioDecoder(std::string_view label, std::string_view data, EncodedAudioFormat format) {
        auto config = ma_decoder_config_init(ma_format_f32, 0, 0);
        config.encodingFormat = miniaudio_encoding_format(format);
        const auto result = ma_decoder_init_memory(data.data(), data.size(), &config, &decoder_);
        if (result != MA_SUCCESS) {
            throw std::runtime_error("failed to decode " + format_name(format) + " input: " + std::string(label));
        }
        initialized_ = true;
    }

    MiniaudioDecoder(const MiniaudioDecoder &) = delete;
    MiniaudioDecoder & operator=(const MiniaudioDecoder &) = delete;

    ~MiniaudioDecoder() {
        if (initialized_) {
            ma_decoder_uninit(&decoder_);
        }
    }

    ma_decoder * get() { return &decoder_; }

private:
    ma_decoder decoder_{};
    bool initialized_ = false;
};

engine::audio::WavData decode_ogg_opus(std::string_view label, std::string_view data) {
    const auto * bytes = reinterpret_cast<const unsigned char *>(data.data());
    std::unique_ptr<OggOpusFile, decltype(&op_free)> file(
        op_open_memory(bytes, data.size(), nullptr), op_free);
    if (!file) {
        throw engine::runtime::InvalidRequestError("Invalid or unsupported Ogg/Opus input: " + std::string(label));
    }

    // Opus always decodes at 48 kHz. A single WAV cannot change channel count between links.
    const int channels = op_channel_count(file.get(), 0);
    for (int i = 1; i < op_link_count(file.get()); ++i) {
        if (op_channel_count(file.get(), i) != channels) {
            throw engine::runtime::InvalidRequestError("Ogg/Opus input changes channel count: " + std::string(label));
        }
    }

    engine::audio::WavData audio{48000, channels, {}};
    std::vector<float> buffer(5760 * channels);  // Maximum 120 ms Opus packet.
    for (;;) {
        const int frames = op_read_float(file.get(), buffer.data(), static_cast<int>(buffer.size()), nullptr);
        if (frames == 0) break;
        if (frames < 0) {
            throw engine::runtime::InvalidRequestError("Failed to decode Ogg/Opus input: " + std::string(label));
        }
        audio.samples.insert(audio.samples.end(), buffer.begin(), buffer.begin() + frames * channels);
    }
    if (audio.samples.empty()) {
        throw engine::runtime::InvalidRequestError("Empty Ogg/Opus input: " + std::string(label));
    }
    return audio;
}

engine::audio::WavData decode_webm_opus(std::string_view label, std::string_view data) {
    using engine::runtime::InvalidRequestError;
    struct Input {
        std::string_view bytes;
        int64_t position = 0;
    } input{data};
    nestegg_io io{
        [](void * dst, size_t length, void * user) -> int64_t {
            auto & in = *static_cast<Input *>(user);
            const auto count = in.bytes.copy(static_cast<char *>(dst), length, static_cast<size_t>(in.position));
            in.position += static_cast<int64_t>(count);
            return static_cast<int64_t>(count);
        },
        [](int64_t offset, int origin, void * user) {
            auto & in = *static_cast<Input *>(user);
            const auto size = static_cast<int64_t>(in.bytes.size());
            const auto base = origin == NESTEGG_SEEK_END ? size : origin == NESTEGG_SEEK_CUR ? in.position : 0;
            if (offset < -base || offset > size - base) return -1;
            in.position = base + offset;
            return 0;
        },
        [](void * user) { return static_cast<Input *>(user)->position; },
        &input,
    };

    nestegg * raw = nullptr;
    if (nestegg_init(&raw, io, nullptr, -1) != 0) {
        throw InvalidRequestError("Invalid WebM input: " + std::string(label));
    }
    std::unique_ptr<nestegg, decltype(&nestegg_destroy)> file(raw, nestegg_destroy);
    unsigned tracks = 0;
    nestegg_track_count(file.get(), &tracks);
    unsigned track = 0;
    while (track < tracks && nestegg_track_codec_id(file.get(), track) != NESTEGG_CODEC_OPUS) ++track;
    if (track == tracks) throw InvalidRequestError("No Opus track in WebM input: " + std::string(label));

    unsigned char * header = nullptr;
    size_t length = 0;
    OpusHead head{};
    if (nestegg_track_codec_data(file.get(), track, 0, &header, &length) != 0 ||
        opus_head_parse(&head, header, length) != 0) {
        throw InvalidRequestError("Invalid WebM Opus header: " + std::string(label));
    }
    const int channels = head.channel_count;
    int error = 0;
    std::unique_ptr<OpusMSDecoder, decltype(&opus_multistream_decoder_destroy)> decoder(
        opus_multistream_decoder_create(48000, channels, head.stream_count, head.coupled_count, head.mapping, &error),
        opus_multistream_decoder_destroy);
    if (!decoder || opus_multistream_decoder_ctl(decoder.get(), OPUS_SET_GAIN(head.output_gain)) != OPUS_OK) {
        throw std::runtime_error("Failed to initialize WebM Opus decoder");
    }

    engine::audio::WavData audio{48000, channels, {}};
    std::vector<float> buffer(5760 * channels);
    // CodecDelay represents the same leading samples as OpusHead pre-skip.
    int skip = head.pre_skip;
    for (;;) {
        nestegg_packet * next = nullptr;
        const int status = nestegg_read_packet(file.get(), &next);
        if (status == 0) break;
        if (status < 0) throw InvalidRequestError("Invalid WebM packet: " + std::string(label));
        std::unique_ptr<nestegg_packet, decltype(&nestegg_free_packet)> packet(next, nestegg_free_packet);
        unsigned index = 0;
        nestegg_packet_track(packet.get(), &index);
        if (index != track) continue;

        const auto start = audio.samples.size();
        unsigned count = 0;
        nestegg_packet_count(packet.get(), &count);
        for (unsigned i = 0; i < count; ++i) {
            unsigned char * bytes = nullptr;
            size_t size = 0;
            if (nestegg_packet_data(packet.get(), i, &bytes, &size) != 0 || size == 0 || size > INT32_MAX) {
                throw InvalidRequestError("Invalid WebM Opus frame: " + std::string(label));
            }
            const int frames = opus_multistream_decode_float(decoder.get(), bytes, static_cast<opus_int32>(size),
                                                             buffer.data(), 5760, 0);
            if (frames < 0) throw InvalidRequestError("Failed to decode WebM Opus frame: " + std::string(label));
            // Parentheses keep windows.h's min() macro from expanding std::min.
            const int drop = (std::min)(skip, frames);
            skip -= drop;
            audio.samples.insert(audio.samples.end(), buffer.begin() + drop * channels, buffer.begin() + frames * channels);
        }
        // DiscardPadding is signed nanoseconds for the entire block, including laced frames.
        int64_t padding = 0;
        if (nestegg_packet_discard_padding(packet.get(), &padding) == 0 && padding != 0) {
            const auto trim = static_cast<size_t>(std::abs(static_cast<double>(padding)) * 48000 / 1e9 + 0.5);
            if (trim > (audio.samples.size() - start) / channels) {
                throw InvalidRequestError("Invalid WebM discard padding: " + std::string(label));
            }
            if (padding > 0) audio.samples.resize(audio.samples.size() - trim * channels);
            else audio.samples.erase(audio.samples.begin() + start, audio.samples.begin() + start + trim * channels);
        }
    }
    if (audio.samples.empty()) throw InvalidRequestError("Empty WebM Opus input: " + std::string(label));
    return audio;
}

#if defined(AUDIOCPP_AUDIO_DECODE_MP4_AAC) || defined(AUDIOCPP_AUDIO_DECODE_OGG_VORBIS)
std::string trim_error_text(std::string text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    const auto last = text.find_last_not_of(" \t\r\n");
    return text.substr(first, last - first + 1);
}

std::optional<int> first_matching_audio_stream_index(
    const std::filesystem::path & path,
    std::string_view expected_codec) {
    const auto result = frontends::run_tool(
        "ffprobe",
        {"-v", "error",
         "-select_streams", "a",
         "-show_entries", "stream=index,codec_name",
         "-of", "csv=p=0",
         path.string()},
        frontends::ToolStream::Stdout);
    if (result.exit_code != 0) {
        return std::nullopt;
    }
    std::istringstream lines(result.output_text);
    std::string line;
    while (std::getline(lines, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        const auto comma = line.find(',');
        if (comma == std::string::npos) {
            continue;
        }
        const auto left = line.substr(0, comma);
        const auto right = line.substr(comma + 1);
        std::string index_text;
        if (right == expected_codec) {
            index_text = left;
        } else if (left == expected_codec) {
            index_text = right;
        } else {
            continue;
        }
        try {
            size_t consumed = 0;
            const int index = std::stoi(index_text, &consumed);
            if (consumed == index_text.size() && index >= 0) {
                return index;
            }
        } catch (const std::exception &) {
        }
    }
    return std::nullopt;
}

engine::audio::WavData decode_with_ffmpeg(
    std::string_view label,
    std::string_view data,
    std::string_view format_name,
    const std::string & extension,
    std::string_view codec_name) {
    using engine::runtime::InvalidRequestError;
    const auto name = std::string(format_name);
    const auto invalid = [&label, &name](const std::string & detail) {
        return InvalidRequestError(
            "Invalid or unsupported " + name + " input: " + std::string(label) +
            (detail.empty() ? std::string() : ": " + detail));
    };
    if (!frontends::ffmpeg_available()) {
        throw InvalidRequestError(name + " input requires the ffmpeg executable: " + std::string(label));
    }

    frontends::TemporaryAudioFile input(extension);
    frontends::TemporaryAudioFile output("wav");
    {
        std::ofstream file(input.path(), std::ios::binary | std::ios::trunc);
        if (!file) {
            throw std::runtime_error("failed to open temporary " + name + " input: " + input.path().string());
        }
        if (!data.empty()) {
            file.write(data.data(), static_cast<std::streamsize>(data.size()));
        }
        if (!file) {
            throw std::runtime_error("failed to write temporary " + name + " input: " + input.path().string());
        }
    }

    std::string audio_stream = "0:a:0";
    if (const auto index = first_matching_audio_stream_index(input.path(), codec_name)) {
        audio_stream = "0:" + std::to_string(*index);
    }
    const auto result = frontends::run_ffmpeg({
        "-i", input.path().string(),
        "-map", audio_stream,
        "-c:a", "pcm_s16le",
        "-f", "wav",
        output.path().string(),
    });
    if (result.exit_code != 0) {
        throw invalid(trim_error_text(result.output_text));
    }
    try {
        return engine::audio::read_wav_f32(output.path());
    } catch (const std::exception & e) {
        throw invalid(e.what());
    }
}
#endif

engine::audio::WavData decode_encoded_audio(
    std::string_view label,
    std::string_view data,
    EncodedAudioFormat format) {
#if defined(AUDIOCPP_AUDIO_DECODE_MP4_AAC)
    if (format == EncodedAudioFormat::Mp4Aac) {
        return decode_with_ffmpeg(label, data, "MP4/AAC", "m4a", "aac");
    }
#endif
#if defined(AUDIOCPP_AUDIO_DECODE_OGG_VORBIS)
    if (format == EncodedAudioFormat::OggVorbis) {
        return decode_with_ffmpeg(label, data, "Ogg/Vorbis", "ogg", "vorbis");
    }
#endif
    if (format == EncodedAudioFormat::WebmOpus) return decode_webm_opus(label, data);
    if (format == EncodedAudioFormat::OggOpus) {
        return decode_ogg_opus(label, data);
    }
    if (data.empty()) {
        throw std::runtime_error("empty " + format_name(format) + " input: " + std::string(label));
    }

    MiniaudioDecoder decoder(label, data, format);

    ma_format sample_format{};
    ma_uint32 channels = 0;
    ma_uint32 sample_rate = 0;
    if (ma_decoder_get_data_format(decoder.get(), &sample_format, &channels, &sample_rate, nullptr, 0) != MA_SUCCESS) {
        throw std::runtime_error("failed to read " + format_name(format) + " input format: " + std::string(label));
    }
    if (sample_format != ma_format_f32 || channels == 0 || sample_rate == 0) {
        throw std::runtime_error("invalid decoded " + format_name(format) + " input format: " + std::string(label));
    }

    std::vector<float> samples;
    std::vector<float> frames(4096u * channels);
    for (;;) {
        ma_uint64 frames_read = 0;
        const auto result = ma_decoder_read_pcm_frames(decoder.get(), frames.data(), 4096, &frames_read);
        if (frames_read > 0) {
            samples.insert(
                samples.end(),
                frames.begin(),
                frames.begin() + static_cast<std::ptrdiff_t>(frames_read * channels));
        }
        if (result == MA_AT_END) {
            break;
        }
        if (result != MA_SUCCESS) {
            throw std::runtime_error("failed while decoding " + format_name(format) + " input: " + std::string(label));
        }
        if (frames_read == 0) {
            break;
        }
    }
    if (samples.empty()) {
        throw std::runtime_error("decoded " + format_name(format) + " input is empty: " + std::string(label));
    }

    engine::audio::WavData audio;
    audio.sample_rate = static_cast<int>(sample_rate);
    audio.channels = static_cast<int>(channels);
    audio.samples = std::move(samples);
    return audio;
}

engine::audio::WavData decode_encoded_audio(
    std::string_view label,
    const std::vector<uint8_t> & data,
    EncodedAudioFormat format) {
    const auto * bytes = reinterpret_cast<const char *>(data.data());
    return decode_encoded_audio(label, std::string_view(bytes, data.size()), format);
}

std::filesystem::path write_temp_wav(
    ServerFrontendContext & context,
    std::string_view filename,
    const engine::audio::WavData & audio) {
    std::string wav_name = std::filesystem::path(std::string(filename)).stem().string();
    if (wav_name.empty()) {
        wav_name = "audio";
    }
    wav_name += ".wav";
    const auto path = context.make_frontend_temp_path(wav_name);
    engine::audio::write_pcm16_wav(path, audio.sample_rate, audio.channels, audio.samples);
    return path;
}

std::optional<std::filesystem::path> convert_path_if_encoded_audio(
    ServerFrontendContext & context,
    const std::filesystem::path & request_path) {
    const auto path = context.resolve_request_path(request_path);
    const auto ext = lower_extension(path);
    if (ext == ".wav") {
        return std::nullopt;
    }
    auto format = format_from_extension(ext);
#if defined(AUDIOCPP_AUDIO_DECODE_OGG_VORBIS)
    const bool sniff_ogg = ext == ".ogg" || ext == ".oga";
#else
    const bool sniff_ogg = false;
#endif
    if (format == EncodedAudioFormat::Unknown && !ext.empty() && !sniff_ogg) {
        return std::nullopt;
    }

    const auto bytes = read_file_bytes(path);
    if (format == EncodedAudioFormat::Unknown) {
        format = sniff_format(bytes);
        if (format == EncodedAudioFormat::Unknown) {
#if defined(AUDIOCPP_AUDIO_DECODE_OGG_VORBIS)
            // Keep the previous Ogg/Opus rejection for unreadable .ogg/.oga files.
            if (!sniff_ogg) return std::nullopt;
            format = EncodedAudioFormat::OggOpus;
#else
            return std::nullopt;
#endif
        }
    }
    const auto decoded = decode_encoded_audio(path.string(), bytes, format);
    return write_temp_wav(context, path.filename().string(), decoded);
}

EncodedAudioFormat upload_format(const MultipartPart & part) {
    // Browser clients may label WebM recordings as recording.wav.
    const auto format = sniff_format(part.data);
    if (format != EncodedAudioFormat::Unknown) {
        return format;
    }
#if defined(AUDIOCPP_AUDIO_DECODE_OGG_VORBIS)
    // Keep the Ogg/Opus rejection for unreadable .ogg/.oga uploads.
    const auto ext = lower_extension(part.filename);
    if (ext == ".ogg" || ext == ".oga") {
        return EncodedAudioFormat::OggOpus;
    }
#endif
    return format_from_extension(lower_extension(part.filename));
}

bool rewrite_json_transcription(ServerFrontendContext & context, ServerFrontendRequest & request) {
    if (!frontends::is_json_request(request.request)) {
        return false;
    }

    const auto body = engine::io::json::parse(request.request.body);
    if (!body.is_object()) {
        return false;
    }

    Value::Object fields = body.as_object();
    const char * audio_key = nullptr;
    for (const char * key : {"audio", "audio_path", "file"}) {
        const auto it = fields.find(key);
        if (it != fields.end()) {
            if (!it->second.is_string()) {
                return false;
            }
            audio_key = key;
            break;
        }
    }
    if (audio_key == nullptr) {
        return false;
    }

    const auto converted = convert_path_if_encoded_audio(context, fields.at(audio_key).as_string());
    if (!converted.has_value()) {
        return false;
    }

    fields[audio_key] = Value::make_string(converted->string());
    request.request = frontends::json_forward_request(request.request, std::move(fields));
    return true;
}

bool rewrite_multipart_transcription(ServerFrontendContext & context, ServerFrontendRequest & request) {
    std::string content_type;
    if (const auto it = request.request.headers.find("content-type"); it != request.request.headers.end()) {
        content_type = it->second;
    }
    if (engine::debug::log_enabled()) {
        engine::debug::log_message(
            "[MP3_FRONTEND_DEBUG] audio_decode.multipart.enter content_type=" + content_type +
            " body_bytes=" + std::to_string(request.request.body.size()));
    }
    const auto boundary = extract_multipart_boundary(content_type);
    if (!boundary.has_value()) {
        if (engine::debug::log_enabled()) {
            engine::debug::log_message("[MP3_FRONTEND_DEBUG] audio_decode.multipart.no_boundary");
        }
        return false;
    }

    const auto parts = parse_multipart_body(request.request.body, *boundary);
    if (engine::debug::log_enabled()) {
        engine::debug::log_message(
            "[MP3_FRONTEND_DEBUG] audio_decode.multipart.parts count=" + std::to_string(parts.size()) +
            " boundary_bytes=" + std::to_string(boundary->size()));
    }
    const MultipartPart * file_part = nullptr;
    Value::Object fields;
    for (const auto & part : parts) {
        if (engine::debug::log_enabled()) {
            engine::debug::log_message(
                "[MP3_FRONTEND_DEBUG] audio_decode.multipart.part name=" + part.name +
                " filename=" + (part.filename.empty() ? std::string("<none>") : part.filename) +
                " bytes=" + std::to_string(part.data.size()));
        }
        if (part.name == "file") {
            file_part = &part;
        } else if (part.name == "model") {
            fields["model"] = Value::make_string(part.data);
        } else if (part.name == "language") {
            fields["language"] = Value::make_string(part.data);
        } else if (part.name == "prompt" || part.name == "text") {
            fields["text"] = Value::make_string(part.data);
        } else if (part.name == "busy_timeout_ms") {
            try {
                fields["busy_timeout_ms"] = Value::make_number(std::stoi(part.data));
            } catch (const std::exception &) {
                throw std::runtime_error("multipart busy_timeout_ms field must be an integer");
            }
        } else if (part.name == "stream") {
            if (part.data == "true" || part.data == "True" || part.data == "1") {
                fields["stream"] = Value::make_bool(true);
            } else if (part.data == "false" || part.data == "False" || part.data == "0") {
                fields["stream"] = Value::make_bool(false);
            } else {
                throw std::runtime_error("multipart transcription stream field must be true or false");
            }
        }
    }
    if (file_part == nullptr) {
        if (engine::debug::log_enabled()) {
            engine::debug::log_message("[MP3_FRONTEND_DEBUG] audio_decode.multipart.no_file_part");
        }
        return false;
    }

    const auto format = upload_format(*file_part);
    if (format == EncodedAudioFormat::Unknown) {
        if (engine::debug::log_enabled()) {
            engine::debug::log_message(
                "[MP3_FRONTEND_DEBUG] audio_decode.multipart.unknown_format filename=" +
                (file_part->filename.empty() ? std::string("<none>") : file_part->filename) +
                " bytes=" + std::to_string(file_part->data.size()));
        }
        return false;
    }
    if (engine::debug::log_enabled()) {
        engine::debug::log_message(
            "[MP3_FRONTEND_DEBUG] audio_decode.multipart.format " + format_name(format));
    }
    const auto model = fields.find("model");
    if (model == fields.end() || !model->second.is_string() || model->second.as_string().empty()) {
        throw std::runtime_error("multipart transcription request requires a 'model' field");
    }
    if (file_part->data.empty()) {
        throw std::runtime_error("multipart transcription request requires a non-empty 'file' field");
    }

    const auto decoded = decode_encoded_audio(
        file_part->filename.empty() ? std::string_view("multipart upload") : std::string_view(file_part->filename),
        file_part->data,
        format);
    if (engine::debug::log_enabled()) {
        engine::debug::log_message(
            "[MP3_FRONTEND_DEBUG] audio_decode.decoded sample_rate=" + std::to_string(decoded.sample_rate) +
            " channels=" + std::to_string(decoded.channels) +
            " samples=" + std::to_string(decoded.samples.size()));
    }
    const auto wav_path = write_temp_wav(context, file_part->filename, decoded);
    if (engine::debug::log_enabled()) {
        engine::debug::log_message("[MP3_FRONTEND_DEBUG] audio_decode.temp_wav " + wav_path.string());
    }
    fields["file"] = Value::make_string(wav_path.string());

    request.request = frontends::json_forward_request(request.request, std::move(fields));
    if (engine::debug::log_enabled()) {
        engine::debug::log_message(
            "[MP3_FRONTEND_DEBUG] audio_decode.forward_json body_bytes=" +
            std::to_string(request.request.body.size()));
    }
    return true;
}

class AudioDecodeModule final : public ServerFrontendModule {
public:
    std::string_view name() const override { return "audio_decode"; }

    std::optional<FrontendPreContract> pre_contract() const override {
        return FrontendPreContract{
            "POST",
            "/v1/audio/transcriptions",
            frontend_contracts::client_encoded_audio_request,
            frontend_contracts::core_wav_audio_request,
        };
    }

    void pre_process(ServerFrontendContext & context, ServerFrontendRequest & request) override {
        if (request.request.method != "POST" || request.request.path != "/v1/audio/transcriptions") {
            return;
        }
        if (rewrite_json_transcription(context, request)) {
            return;
        }
        (void) rewrite_multipart_transcription(context, request);
    }
};

std::unique_ptr<ServerFrontendModule> make_audio_decode_module() {
    return std::make_unique<AudioDecodeModule>();
}

} // namespace

void register_audio_decode_module(ServerFrontendRegistry & registry) {
    registry.add(make_audio_decode_module);
}

} // namespace minitts::server
