# audio_decode

`audio_decode` is a pre-processing module for ASR requests:

```text
POST /v1/audio/transcriptions
client_encoded_audio_request -> core_wav_audio_request
```

It accepts MP3, FLAC and Ogg/Opus through JSON paths or multipart uploads.
The frontend decodes the input to a temporary WAV and forwards it to the
existing ASR handler. WAV input passes through unchanged.

Use `.ogg`, `.oga` or `.opus` for Ogg/Opus. Extensionless inputs are detected
from their headers. Opus decodes at 48 kHz. Ogg/Vorbis and WebM/Opus are
unsupported.

## Build

```bash
cmake -S . -B build/debug \
  -DCMAKE_BUILD_TYPE=Debug \
  -DAUDIOCPP_BUILD_SERVER_FRONTENDS=ON \
  -DAUDIOCPP_SERVER_FRONTENDS_DIR=/path/to/audio.cpp-server-frontends \
  -DAUDIOCPP_SERVER_FRONTEND_MODULES=audio_decode
```

`audio_decode` uses miniaudio for MP3 and FLAC and libopusfile for Ogg/Opus.
All decoder sources are vendored. No system codecs or FFmpeg are required.

## Open WebUI

Use the standard (full) Open WebUI image, such as
`ghcr.io/open-webui/open-webui:main`, for microphone transcription. Its slim
images omit FFmpeg and bypass audio preprocessing, so browser recordings can
reach audio.cpp as WebM and receive HTTP 400. This frontend accepts MP3, FLAC and Ogg/Opus in
addition to the core's WAV input; it does not decode WebM/Opus.

The full Open WebUI image can transcode these recordings to MP3 before sending
them. Leave `BYPASS_PYDUB_PREPROCESSING` unset or `false` in Open WebUI. FFmpeg
in the audio.cpp container does not perform this client-side conversion.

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
