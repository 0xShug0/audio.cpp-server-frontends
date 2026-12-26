# audio_decode

`audio_decode` is a pre-processing module for ASR requests:

```text
POST /v1/audio/transcriptions
client_encoded_audio_request -> core_wav_audio_request
```

It accepts MP3, FLAC, Ogg/Opus, WebM/Opus and MP4/M4A/MOV (AAC) through JSON
paths or multipart uploads. The frontend decodes the input to a temporary WAV
and forwards it to the existing ASR handler. WAV input passes through unchanged.

Use `.ogg`, `.oga` or `.opus` for Ogg/Opus, `.webm` or `.weba` for WebM/Opus,
and `.mp4`, `.m4a` or `.mov` for MP4/AAC. Extensionless inputs are detected from
their headers. The decoder uses the first Opus track in WebM and skips video.
Opus decodes at 48 kHz. MP4/AAC decodes the first AAC audio track at its native
sample rate and channel count; video-only and invalid files are rejected with
400 `invalid_request_error`. Vorbis is unsupported.

## Build

```bash
cmake -S . -B build/debug \
  -DCMAKE_BUILD_TYPE=Debug \
  -DAUDIOCPP_BUILD_SERVER_FRONTENDS=ON \
  -DAUDIOCPP_SERVER_FRONTENDS_DIR=/path/to/audio.cpp-server-frontends \
  -DAUDIOCPP_SERVER_FRONTEND_MODULES=audio_decode
```

`audio_decode` uses miniaudio for MP3 and FLAC, libopusfile for Ogg/Opus,
and Mozilla nestegg with libopus for WebM/Opus. Those decoder sources are
vendored. MP4/M4A/MOV input requires the `ffmpeg` executable at runtime (no
FFmpeg libraries are linked); the server Docker images already include it.

Select the decoded input formats with `AUDIOCPP_AUDIO_DECODE_FORMATS`
(semicolon-separated, default `mp4_aac`):

```bash
cmake -S . -B build/debug \
  -DCMAKE_BUILD_TYPE=Debug \
  -DAUDIOCPP_BUILD_SERVER_FRONTENDS=ON \
  -DAUDIOCPP_SERVER_FRONTENDS_DIR=/path/to/audio.cpp-server-frontends \
  '-DAUDIOCPP_SERVER_FRONTEND_MODULES=audio_decode' \
  '-DAUDIOCPP_AUDIO_DECODE_FORMATS=mp4_aac'
```

An empty list disables MP4/AAC decoding (MP4/M4A/MOV inputs are not handled);
a name that is not a known format stops configuration with an error.

## Open WebUI

Open WebUI can forward browser recordings in WebM/Opus directly to the
transcription endpoint when the server includes `audio_decode`. This also
works with slim clients that omit FFmpeg. Send the complete recording in
one request. Individual MediaRecorder chunks may lack the WebM header.

## Request

Multipart upload:

```bash
curl http://127.0.0.1:8080/v1/audio/transcriptions \
  -F model=qwen3-asr \
  -F file=@speech.ogg
```

JSON path:

```json
{
  "model": "qwen3-asr",
  "file": "speech.flac"
}
```
