# audio_decode

`audio_decode` is a pre-processing module for ASR requests:

```text
POST /v1/audio/transcriptions
client_encoded_audio_request -> core_wav_audio_request
```

It accepts MP3, FLAC, Ogg/Opus and WebM/Opus through JSON paths or multipart uploads.
The frontend decodes the input to a temporary WAV and forwards it to the
existing ASR handler. WAV input passes through unchanged.

Use `.ogg`, `.oga` or `.opus` for Ogg/Opus and `.webm` or `.weba` for WebM/Opus.
For multipart uploads, recognized MP3, FLAC, Ogg/Opus and WebM headers take
precedence over the filename. For example, a WebM recording named `recording.wav`
is decoded as WebM. Server-local paths use header detection only when extensionless.
The decoder uses the first
Opus track in WebM and skips video. Opus decodes at 48 kHz. Vorbis is unsupported.

## Build

```bash
cmake -S . -B build/debug \
  -DCMAKE_BUILD_TYPE=Debug \
  -DAUDIOCPP_BUILD_SERVER_FRONTENDS=ON \
  -DAUDIOCPP_SERVER_FRONTENDS_DIR=/path/to/audio.cpp-server-frontends \
  -DAUDIOCPP_SERVER_FRONTEND_MODULES=audio_decode
```

`audio_decode` uses miniaudio for MP3 and FLAC, libopusfile for Ogg/Opus,
and Mozilla nestegg with libopus for WebM/Opus.
All decoder sources are vendored. No system codecs or FFmpeg are required.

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
