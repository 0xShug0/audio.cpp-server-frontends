# audio_encode

This optional frontend encodes completed WAV audio with the `ffmpeg` binary.
It shares the `/v1/audio/formats` endpoint with `mp3_encode`; when both modules
are enabled the response lists every encoder format, for example
`{"formats":["wav","m4a","mp3"]}`.

## Formats

| Format | Content type | ffmpeg arguments |
|---|---|---|
| `m4a` | `audio/mp4` | `-c:a aac -b:a 128k -f ipod` |

Each format is compiled in only when it is enabled at build time. Remove a
format from `AUDIOCPP_AUDIO_ENCODE_FORMATS` to leave it out of the build.

## Output options

For non-streaming POST requests to `/v1/audio/speech` or `/v1/tasks/run`, set
`"response_format":"m4a"` at the top level. Speech returns binary `audio/mp4`.
Task responses retain JSON and replace the Base64 WAV in `audio` and each
`named_audio_outputs` entry with Base64 M4A. Converted tracks include
`"format":"m4a"` and the sample rate. Other fields stay intact.

Encoded formats are offline only. Combining `stream` or `stream_format` with an
encoded `response_format` returns 400 `invalid_request_error`. Streaming speech
stays on `response_format=pcm`; `/v1/tasks/stream`, `/v1/tasks/batch` and
`/v1/recipes/run` always return WAV.

## Export an existing WAV

For WAV downloads it sends the completed WAV back to the server, including after
a streamed run. The WAV must fit the server's request body limit. No model is
needed for conversion.

```bash
curl http://127.0.0.1:8080/v1/audio/encode?format=m4a \
  -H 'Content-Type: audio/wav' \
  --data-binary @song.wav -o song.m4a
```

Without `format`, `/v1/audio/encode` keeps using MP3 from `mp3_encode`. If
`mp3_encode` is not enabled, `format=mp3` returns 400 `invalid_request_error`.

## Build

`audio_encode` must be listed before `mp3_encode` so it answers the shared
routes first:

```bash
cmake -S . -B build/debug \
  -DCMAKE_BUILD_TYPE=Debug \
  -DAUDIOCPP_BUILD_SERVER_FRONTENDS=ON \
  -DAUDIOCPP_SERVER_FRONTENDS_DIR=/path/to/audio.cpp-server-frontends \
  '-DAUDIOCPP_SERVER_FRONTEND_MODULES=audio_decode;audio_encode;mp3_encode'
```

Select the formats to compile with `AUDIOCPP_AUDIO_ENCODE_FORMATS`
(semicolon-separated, default `m4a`):

```bash
cmake -S . -B build/debug \
  -DCMAKE_BUILD_TYPE=Debug \
  -DAUDIOCPP_BUILD_SERVER_FRONTENDS=ON \
  -DAUDIOCPP_SERVER_FRONTENDS_DIR=/path/to/audio.cpp-server-frontends \
  '-DAUDIOCPP_SERVER_FRONTEND_MODULES=audio_encode' \
  '-DAUDIOCPP_AUDIO_ENCODE_FORMATS=m4a'
```

An empty list builds the module without any format; a name that is not a known
format stops configuration with an error.

## Dependency

`audio_encode` spawns the `ffmpeg` executable at runtime and links no FFmpeg
libraries. Install the `ffmpeg` package on the system, for example:

```bash
sudo apt install ffmpeg
```

The installed `ffmpeg` must include the native AAC encoder and the MP4/IPod
muxer. If `ffmpeg` is missing at startup, the module still loads but advertises
no formats, and encode requests return 400 `invalid_request_error`.

## Request

```bash
curl http://127.0.0.1:8080/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"tts","voice":"default","input":"hello","response_format":"m4a"}' \
  -o out.m4a
```
