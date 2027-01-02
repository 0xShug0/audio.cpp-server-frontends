# mp3_encode

This optional frontend encodes completed mono or stereo WAV audio with LAME.
GET `/v1/audio/formats` returns `{"formats":["wav","mp3"]}` when installed, or
the union of every encoder module's formats when other encoders such as
[audio_encode](audio_encode.md) are also enabled.

## Output options

For non-streaming POST requests to `/v1/audio/speech` or `/v1/tasks/run`, set
`"response_format":"mp3"` at the top level. Speech returns binary `audio/mpeg`.
Task responses retain JSON and replace the Base64 WAV in `audio` and each
`named_audio_outputs` entry with Base64 MP3. Converted tracks include
`"format":"mp3"` and the encoded sample rate. Other fields stay intact.

- Constant bitrate uses `"mp3_mode":"cbr","mp3_bitrate":320`. Supported kbps
  values are 64, 96, 128, 160, 192, 224, 256 and 320. A bitrate implies CBR.
- Variable bitrate uses `"mp3_mode":"vbr","mp3_quality":2`. V0 gives the
  highest quality and V9 produces smaller files. The API defaults to V4.
- Omit the format to preserve the normal response. Live streaming stays unchanged.

Requesting another known encoder format, such as `m4a`, that no module enables
returns 400 `invalid_request_error` naming the format on `/v1/audio/speech` and
`/v1/tasks/run`. When [audio_encode](audio_encode.md) enables that format,
requests pass through to it.

## Export an existing WAV

Studio keeps WAV for playback and history. For MP3 downloads and auto-save
it sends the completed WAV back to the server, including after a streamed run.
The WAV must fit the server's request body limit. No model is needed for conversion.

```bash
curl http://127.0.0.1:8080/v1/audio/encode \
  -H 'Content-Type: audio/wav' \
  -H 'X-MP3-Options: {"mp3_mode":"cbr","mp3_bitrate":320}' \
  --data-binary @song.wav -o song.mp3
```

Without `format`, `/v1/audio/encode` returns MP3. A `format` query naming another
encoder format, such as `m4a`, requires the [audio_encode](audio_encode.md)
module; with only `mp3_encode` enabled it returns 400 `invalid_request_error`.

## Build

```bash
cmake -S . -B build/debug \
  -DCMAKE_BUILD_TYPE=Debug \
  -DAUDIOCPP_BUILD_SERVER_FRONTENDS=ON \
  -DAUDIOCPP_SERVER_FRONTENDS_DIR=/path/to/audio.cpp-server-frontends \
  '-DAUDIOCPP_SERVER_FRONTEND_MODULES=mp3_encode'
```

Combine it with input decoding when both non-WAV input and MP3 output are
needed:

```bash
cmake -S . -B build/debug \
  -DCMAKE_BUILD_TYPE=Debug \
  -DAUDIOCPP_BUILD_SERVER_FRONTENDS=ON \
  -DAUDIOCPP_SERVER_FRONTENDS_DIR=/path/to/audio.cpp-server-frontends \
  '-DAUDIOCPP_SERVER_FRONTEND_MODULES=audio_decode;mp3_encode'
```

## Dependency

`mp3_encode` requires libmp3lame headers and library:

```text
lame/lame.h
libmp3lame
```

On Linux, install the development package from your distribution, for example:

```bash
sudo apt install libmp3lame-dev
```

On Windows with vcpkg:

```powershell
vcpkg install lame:x64-windows
cmake -S . -B build/debug `
  -DCMAKE_BUILD_TYPE=Debug `
  -DAUDIOCPP_BUILD_SERVER_FRONTENDS=ON `
  -DAUDIOCPP_SERVER_FRONTENDS_DIR=/path/to/audio.cpp-server-frontends `
  "-DAUDIOCPP_SERVER_FRONTEND_MODULES=mp3_encode" `
  -DAUDIOCPP_LAME_ROOT=C:/path/to/vcpkg/installed/x64-windows
```

On Windows or Linux with conda:

```bash
conda install -c conda-forge lame
cmake -S . -B build/debug \
  -DCMAKE_BUILD_TYPE=Debug \
  -DAUDIOCPP_BUILD_SERVER_FRONTENDS=ON \
  -DAUDIOCPP_SERVER_FRONTENDS_DIR=/path/to/audio.cpp-server-frontends \
  '-DAUDIOCPP_SERVER_FRONTEND_MODULES=mp3_encode'
```

If CMake still cannot find LAME, pass the install prefix explicitly:

```bash
cmake -S . -B build/debug \
  -DCMAKE_BUILD_TYPE=Debug \
  -DAUDIOCPP_BUILD_SERVER_FRONTENDS=ON \
  -DAUDIOCPP_SERVER_FRONTENDS_DIR=/path/to/audio.cpp-server-frontends \
  '-DAUDIOCPP_SERVER_FRONTEND_MODULES=mp3_encode' \
  -DAUDIOCPP_LAME_ROOT=/path/to/lame/prefix
```

## Request

```bash
curl http://127.0.0.1:8080/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"tts","voice":"default","input":"hello","response_format":"mp3"}' \
  -o out.mp3
```
