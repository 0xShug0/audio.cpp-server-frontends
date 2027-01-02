# audio_decode

`audio_decode` is a pre-processing module for ASR requests:

```text
POST /v1/audio/transcriptions
client_encoded_audio_request -> core_wav_audio_request
```

It accepts MP3, FLAC, Ogg/Opus, Ogg/Vorbis, WebM/Opus and MP4/M4A/MOV (AAC)
through JSON paths or multipart uploads. The frontend decodes the input to a
temporary WAV and forwards it to the existing ASR handler. WAV input passes
through unchanged.

Use `.opus` for Ogg/Opus, `.ogg` or `.oga` for Ogg/Opus or Ogg/Vorbis
(distinguished by content), `.webm` or `.weba` for WebM/Opus, and `.mp4`, `.m4a`
or `.mov` for MP4/AAC. For multipart uploads, recognized MP3, FLAC, Ogg, WebM
and MP4 headers take precedence over the filename. For example, a WebM recording
named `recording.wav` is decoded as WebM. Server-local paths use header detection
only when extensionless.
The decoder uses the first Opus track in WebM and skips video. Opus decodes at
48 kHz. For MP4/M4A/MOV the decoder selects the first AAC audio track and for
Ogg/Vorbis the first Vorbis audio track, each at its native sample rate and
channel count. Track selection uses `ffprobe`; when it is unavailable or finds
no match, the decoder falls back to the first audio track. Video-only and
invalid files are rejected with 400 `invalid_request_error`.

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
vendored. Ogg/Vorbis and MP4/M4A/MOV input require the `ffmpeg` executable at
runtime (no FFmpeg libraries are linked); `ffprobe` selects the matching audio
track when available and is not required. The server Docker images already
include both.

Select the decoded input formats with `AUDIOCPP_AUDIO_DECODE_FORMATS`
(semicolon-separated, default `ogg_vorbis;mp4_aac`):

```bash
cmake -S . -B build/debug \
  -DCMAKE_BUILD_TYPE=Debug \
  -DAUDIOCPP_BUILD_SERVER_FRONTENDS=ON \
  -DAUDIOCPP_SERVER_FRONTENDS_DIR=/path/to/audio.cpp-server-frontends \
  '-DAUDIOCPP_SERVER_FRONTEND_MODULES=audio_decode' \
  '-DAUDIOCPP_AUDIO_DECODE_FORMATS=ogg_vorbis;mp4_aac'
```

Remove `ogg_vorbis` to map `.ogg`/`.oga` to Ogg/Opus as before, or remove
`mp4_aac` to leave MP4/M4A/MOV inputs unhandled. An empty list disables both;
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
