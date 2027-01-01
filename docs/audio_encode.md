# audio_encode

This optional frontend encodes completed WAV audio with the `ffmpeg` binary.
It shares the `/v1/audio/formats` endpoint with `mp3_encode`; when both modules
are enabled the response lists every encoder format, for example
`{"formats":["wav","ogg_opus","webm_opus","ogg_vorbis","m4a","mp3"]}`.

## Formats

| Format | Content type | Defaults | ffmpeg arguments |
|---|---|---|---|
| `ogg_opus` | `audio/ogg` | Opus 96 kbps, 48 kHz | `-c:a libopus -b:a 96k -ar 48000 -f ogg` |
| `webm_opus` | `audio/webm` | Opus 96 kbps, 48 kHz | `-c:a libopus -b:a 96k -ar 48000 -f webm` |
| `ogg_vorbis` | `audio/ogg` | Vorbis quality 5 | `-c:a libvorbis -q:a 5 -f ogg` |
| `m4a` | `audio/mp4` | AAC 128 kbps | `-c:a aac -b:a 128k -f ipod` |

Each format is compiled in only when it is enabled at build time. Remove a
format from `AUDIOCPP_AUDIO_ENCODE_FORMATS` to leave it out of the build.
Explicitly requesting a known format that is not enabled in the build returns
400 `invalid_request_error` naming the format on `/v1/audio/encode`,
`/v1/audio/speech` and `/v1/tasks/run`.

Sample rates:

- Opus formats (`ogg_opus`, `webm_opus`) always encode at 48 kHz.
- `ogg_vorbis` preserves the input sample rate.
- `m4a` (AAC) preserves the input rate only for AAC's supported rates: 7350,
  8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000, 64000, 88200
  and 96000 Hz. Any other input rate returns 400 on `/v1/audio/encode` and an
  error on speech and task requests.

## Output options

For non-streaming POST requests to `/v1/audio/speech` or `/v1/tasks/run`, set
`"response_format"` to one of the compiled formats, for example `"m4a"` or
`"ogg_opus"`. Speech returns binary audio with the format's content type. Task
responses retain JSON and replace the Base64 WAV in `audio` and each
`named_audio_outputs` entry with Base64 encoded audio. Converted tracks include
`"format"` set to the requested name and the encoded sample rate. Other fields
stay intact.

Encoded formats are offline only. Combining `stream` or `stream_format` with an
encoded `response_format` returns 400 `invalid_request_error` naming the format.
Streaming speech stays on `response_format=pcm`; `/v1/tasks/stream`,
`/v1/tasks/batch` and `/v1/recipes/run` always return WAV.

## Export an existing WAV

For WAV downloads it sends the completed WAV back to the server, including after
a streamed run. The WAV must fit the server's request body limit. No model is
needed for conversion.

```bash
curl 'http://127.0.0.1:8080/v1/audio/encode?format=ogg_opus' \
  -H 'Content-Type: audio/wav' \
  --data-binary @song.wav -o song.ogg
```

Without `format`, `/v1/audio/encode` keeps using MP3 from `mp3_encode`. If
`mp3_encode` is not enabled, `format=mp3` returns 400 `invalid_request_error`.
With only `mp3_encode` enabled, another `format` value also returns 400.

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
(semicolon-separated, default `ogg_opus;webm_opus;ogg_vorbis;m4a`):

```bash
cmake -S . -B build/debug \
  -DCMAKE_BUILD_TYPE=Debug \
  -DAUDIOCPP_BUILD_SERVER_FRONTENDS=ON \
  -DAUDIOCPP_SERVER_FRONTENDS_DIR=/path/to/audio.cpp-server-frontends \
  '-DAUDIOCPP_SERVER_FRONTEND_MODULES=audio_encode' \
  '-DAUDIOCPP_AUDIO_ENCODE_FORMATS=ogg_opus;ogg_vorbis;m4a'
```

An empty list builds the module without any format; a name that is not a known
format stops configuration with an error.

## Dependency

`audio_encode` spawns the `ffmpeg` executable at runtime and links no FFmpeg
libraries. Install the `ffmpeg` package on the system, for example:

```bash
sudo apt install ffmpeg
```

The installed `ffmpeg` must include the `libopus` and `libvorbis` encoders, the
native AAC encoder, and the Ogg, WebM and MP4/IPod muxers. If `ffmpeg` is
missing at startup, the module still loads but advertises no formats, and
requests for its formats return 400 `invalid_request_error` naming the missing
`ffmpeg` executable.

## Request

```bash
curl http://127.0.0.1:8080/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"tts","voice":"default","input":"hello","response_format":"ogg_opus"}' \
  -o out.ogg
```
