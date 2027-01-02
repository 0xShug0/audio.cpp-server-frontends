#!/usr/bin/env python3
"""End-to-end tests for the audio_decode/audio_encode/mp3_encode frontends.

Starts a built audiocpp_server with a dummy model whose path does not exist,
so no model weights are needed: model-backed requests must reach the core and
fail there, while frontend encode, format-list and error paths are checked
directly. Uses only the Python standard library; ffmpeg/ffprobe are optional.
"""

import argparse
import glob
import http.client
import json
import math
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import wave

KNOWN_ENCODED_FORMATS = ("mp3", "ogg_opus", "webm_opus", "ogg_vorbis", "m4a")
FFMPEG_FORMATS = ("ogg_opus", "webm_opus", "ogg_vorbis", "m4a")
CONTENT_TYPES = {
    "mp3": "audio/mpeg",
    "ogg_opus": "audio/ogg",
    "webm_opus": "audio/webm",
    "ogg_vorbis": "audio/ogg",
    "m4a": "audio/mp4",
}
CODECS = {
    "mp3": "mp3",
    "ogg_opus": "opus",
    "webm_opus": "opus",
    "ogg_vorbis": "vorbis",
    "m4a": "aac",
}
DEFAULT_FORMATS = "wav,ogg_opus,webm_opus,ogg_vorbis,m4a,mp3"
HAVE_FFPROBE = shutil.which("ffprobe") is not None

results = []


def check(name, condition, detail=""):
    results.append((name, bool(condition), detail))
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}" + (f" :: {detail}" if detail and not condition else ""))
    return bool(condition)


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class Server:
    def __init__(self, exe, workdir, env=None, label="server"):
        self.exe = exe
        self.workdir = workdir
        self.env = env
        self.label = label
        self.port = None
        self.proc = None
        self.log = None

    def __enter__(self):
        self.port = free_port()
        config = {
            "host": "127.0.0.1",
            "port": self.port,
            "backend": "cpu",
            "ui": False,
            "models": [{
                "id": "dummy",
                "family": "qwen3_asr",
                "path": os.path.join(self.workdir, "no-such-model"),
                "task": "asr",
                "mode": "offline",
                "lazy": True,
            }],
        }
        config_path = os.path.join(self.workdir, f"config-{self.label}-{self.port}.json")
        Path(config_path).write_text(json.dumps(config), encoding="utf-8")
        self.log_path = os.path.join(self.workdir, f"server-{self.label}-{self.port}.log")
        self.log = open(self.log_path, "wb")
        try:
            self.proc = subprocess.Popen(
                [
                    self.exe,
                    "--config", config_path,
                    "--no-ui",
                    "--host", "127.0.0.1",
                    "--port", str(self.port),
                    "--backend", "cpu",
                    "--log",
                ],
                stdout=self.log,
                stderr=subprocess.STDOUT,
                env=self.env,
            )
        except BaseException:
            self.log.close()
            raise
        try:
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                if self.proc.poll() is not None:
                    raise RuntimeError(
                        f"server exited early rc={self.proc.returncode}; see {self.log_path}")
                try:
                    status, _, _ = self.request("GET", "/v1/audio/formats", timeout=5)
                    if status in (200, 404):
                        return self
                except (OSError, http.client.HTTPException):
                    pass
                time.sleep(0.05)
            raise RuntimeError(f"server did not start in time; see {self.log_path}")
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *_):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        if self.log is not None:
            self.log.close()

    def request(self, method, path, body=None, headers=None, timeout=60):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        h = dict(headers or {})
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode("utf-8")
            h.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=body, headers=h)
        response = conn.getresponse()
        data = response.read()
        content_type = response.getheader("Content-Type", "")
        conn.close()
        return response.status, content_type, data


def error_info(data):
    try:
        payload = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None, ""
    error = payload.get("error") if isinstance(payload, dict) else None
    if not isinstance(error, dict):
        return None, ""
    return error.get("type"), str(error.get("message", ""))


def make_wav(path, frequency=440.0, amplitude=0.3, seconds=0.4, rate=16000):
    frames = int(seconds * rate)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(rate)
        samples = bytearray()
        for index in range(frames):
            value = int(amplitude * 32767 * math.sin(2 * math.pi * frequency * index / rate))
            samples += struct.pack("<h", value)
        output.writeframes(bytes(samples))


def wav_peak(path):
    with wave.open(str(path), "rb") as input_file:
        width = input_file.getsampwidth()
        frames = input_file.readframes(input_file.getnframes())
    if width != 2 or not frames:
        return 0
    samples = struct.unpack("<" + "h" * (len(frames) // 2), frames)
    return max(abs(sample) for sample in samples)


def ffprobe_codec(path):
    if shutil.which("ffprobe") is None:
        return None
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(path),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return None
    line = result.stdout.strip().splitlines()
    return line[0].split(",")[0].strip() if line else None


def multipart(fields, file_field):
    boundary = "----audioformatsboundary"
    parts = []
    for name, value in fields.items():
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    name, filename, content_type, data = file_field
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; '
        f'filename="{filename}"\r\nContent-Type: {content_type}\r\n\r\n'.encode()
        + data + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def expect_unavailable(srv, fmt, wav_bytes, prefix):
    status, _, data = srv.request(
        "POST", f"/v1/audio/encode?format={fmt}", wav_bytes, {"Content-Type": "audio/wav"})
    kind, message = error_info(data)
    check(
        f"{prefix} /v1/audio/encode?format={fmt} -> 400 naming format",
        status == 400 and kind == "invalid_request_error" and fmt in message
        and "enabled" in message,
        f"status={status} body={data[:300]!r}",
    )
    for path, body in [
        ("/v1/audio/speech",
         {"model": "dummy", "input": "hello", "response_format": fmt}),
        ("/v1/tasks/run",
         {"model": "dummy", "request": {"text": "hello"}, "response_format": fmt}),
    ]:
        status, _, data = srv.request("POST", path, body)
        kind, message = error_info(data)
        check(
            f"{prefix} {path} response_format={fmt} -> 400 naming format",
            status == 400 and kind == "invalid_request_error" and fmt in message
            and "enabled" in message,
            f"status={status} body={data[:300]!r}",
        )


def run_tests(srv, workdir, expected_formats):
    wav_path = os.path.join(workdir, "speech.wav")
    make_wav(wav_path)
    wav_bytes = Path(wav_path).read_bytes()
    enabled = [name for name in expected_formats if name != "wav"]
    enabled_encoded = [name for name in enabled if name in CONTENT_TYPES]

    status, _, data = srv.request("GET", "/v1/audio/formats")
    try:
        actual_formats = json.loads(data.decode("utf-8")).get("formats")
    except (UnicodeDecodeError, json.JSONDecodeError):
        actual_formats = None
    check(
        "GET /v1/audio/formats matches expected formats",
        status == 200 and actual_formats == expected_formats,
        f"status={status} body={data!r} expected={expected_formats!r}",
    )

    for fmt in enabled_encoded:
        status, content_type, data = srv.request(
            "POST", f"/v1/audio/encode?format={fmt}", wav_bytes,
            {"Content-Type": "audio/wav"})
        output_path = os.path.join(workdir, f"encode-{fmt}.bin")
        Path(output_path).write_bytes(data)
        codec = ffprobe_codec(output_path) if status == 200 else None
        codec_ok = codec == CODECS[fmt] if HAVE_FFPROBE else codec is None
        check(
            f"encode?format={fmt} -> 200 {CONTENT_TYPES[fmt]}",
            status == 200 and content_type.startswith(CONTENT_TYPES[fmt]) and codec_ok,
            f"status={status} content_type={content_type} codec={codec} body={data[:200]!r}",
        )

    for fmt in KNOWN_ENCODED_FORMATS:
        if fmt in enabled_encoded:
            continue
        expect_unavailable(srv, fmt, wav_bytes, "disabled")

    for fmt in enabled_encoded:
        for path, body in [
            ("/v1/audio/speech",
             {"model": "dummy", "input": "hello", "response_format": fmt}),
            ("/v1/tasks/run",
             {"model": "dummy", "request": {"text": "hello"}, "response_format": fmt}),
        ]:
            status, _, data = srv.request("POST", path, body)
            check(
                f"{path} response_format={fmt} reaches core",
                status == 500 and b"model path does not exist" in data,
                f"status={status} body={data[:300]!r}",
            )
        for path, body in [
            ("/v1/audio/speech",
             {"model": "dummy", "input": "hello", "response_format": fmt, "stream": True}),
            ("/v1/tasks/run",
             {"model": "dummy", "request": {"text": "hello"}, "response_format": fmt,
              "stream": True}),
        ]:
            status, _, data = srv.request("POST", path, body)
            kind, _ = error_info(data)
            check(
                f"{path} response_format={fmt} stream=true -> 400",
                status == 400 and kind == "invalid_request_error",
                f"status={status} body={data[:300]!r}",
            )

    if "mp3" in enabled_encoded:
        for label, query in [("default", ""), ("format=mp3", "?format=mp3")]:
            status, content_type, data = srv.request(
                "POST", "/v1/audio/encode" + query, wav_bytes,
                {"Content-Type": "audio/wav"})
            output_path = os.path.join(workdir, f"mp3-{label}.bin")
            Path(output_path).write_bytes(data)
            codec = ffprobe_codec(output_path) if status == 200 else None
            check(
                f"MP3 compatibility: encode {label} -> audio/mpeg",
                status == 200 and content_type.startswith("audio/mpeg")
                and (codec == "mp3" if HAVE_FFPROBE else codec is None),
                f"status={status} content_type={content_type} codec={codec}",
            )
        status, content_type, data = srv.request(
            "POST", "/v1/audio/encode", wav_bytes,
            {"Content-Type": "audio/wav", "X-MP3-Options": '{"mp3_mode":"cbr","mp3_bitrate":128}'})
        check(
            "MP3 compatibility: x-mp3-options valid -> 200 audio/mpeg",
            status == 200 and content_type.startswith("audio/mpeg"),
            f"status={status} content_type={content_type} body={data[:200]!r}",
        )
        status, _, data = srv.request(
            "POST", "/v1/audio/encode", wav_bytes,
            {"Content-Type": "audio/wav", "X-MP3-Options": '{"mp3_mode":"cbr","mp3_bitrate":999}'})
        kind, _ = error_info(data)
        check(
            "MP3 compatibility: x-mp3-options invalid -> 400",
            status == 400 and kind == "invalid_request_error",
            f"status={status} body={data[:300]!r}",
        )

    if shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None:
        silence_path = os.path.join(workdir, "silence.wav")
        tone_path = os.path.join(workdir, "tone.wav")
        make_wav(silence_path, amplitude=0.0)
        make_wav(tone_path, frequency=440.0, amplitude=0.3)
        mixed_path = os.path.join(workdir, "mixed.mov")
        created = subprocess.run(
            [
                "ffmpeg", "-y", "-nostdin", "-v", "error",
                "-f", "lavfi", "-i", "color=c=black:s=16x16:r=5:d=0.4",
                "-i", silence_path, "-i", tone_path,
                "-map", "0:v", "-map", "1:a", "-map", "2:a",
                "-c:v", "mpeg4", "-c:a:0", "alac", "-c:a:1", "aac",
                "-shortest", mixed_path,
            ],
            capture_output=True,
            text=True,
        )
        if created.returncode == 0:
            before = set(glob.glob(
                os.path.join(tempfile.gettempdir(), "audiocpp-server-*", "*.wav")))
            body, content_type = multipart(
                {"model": "dummy"},
                ("file", "mixed.mov", "video/quicktime", Path(mixed_path).read_bytes()),
            )
            status, _, data = srv.request(
                "POST", "/v1/audio/transcriptions", body, {"Content-Type": content_type})
            after = set(glob.glob(
                os.path.join(tempfile.gettempdir(), "audiocpp-server-*", "*.wav")))
            new_wavs = sorted(after - before)
            peak = wav_peak(new_wavs[-1]) if new_wavs else 0
            check(
                "MOV with silent ALAC before AAC tone selects the AAC track",
                status == 500 and b"model path does not exist" in data
                and len(new_wavs) == 1 and peak > 1000,
                f"status={status} body={data[:200]!r} new_wavs={new_wavs} peak={peak}",
            )
        else:
            print(f"[SKIP] ffmpeg could not build mixed MOV fixture: {created.stderr.strip()}")

    check_ffprobe_missing(srv.exe, workdir)
    check_ffmpeg_missing(srv.exe, workdir, enabled_encoded)


def check_ffprobe_missing(server_exe, workdir):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        print("[SKIP] ffmpeg missing; cannot test ffprobe fallback")
        return
    tone_path = os.path.join(workdir, "fallback-tone.wav")
    make_wav(tone_path, frequency=440.0, amplitude=0.3)
    aac_path = os.path.join(workdir, "fallback-tone.m4a")
    made = subprocess.run(
        ["ffmpeg", "-y", "-nostdin", "-v", "error", "-i", tone_path,
         "-c:a", "aac", "-f", "ipod", aac_path],
        capture_output=True,
        text=True,
    )
    if made.returncode != 0:
        print(f"[SKIP] ffmpeg could not build AAC fixture: {made.stderr.strip()}")
        return
    bin_dir = os.path.join(workdir, "ffmpeg-only-path")
    os.makedirs(bin_dir, exist_ok=True)
    try:
        os.symlink(ffmpeg, os.path.join(bin_dir, "ffmpeg"))
    except (OSError, NotImplementedError) as exc:
        print(f"[SKIP] cannot create ffmpeg-only PATH: {exc}")
        return
    env = os.environ.copy()
    env["PATH"] = bin_dir
    with Server(server_exe, workdir, env=env, label="no-ffprobe") as srv:
        before = set(glob.glob(
            os.path.join(tempfile.gettempdir(), "audiocpp-server-*", "*.wav")))
        body, content_type = multipart(
            {"model": "dummy"},
            ("file", "fallback-tone.m4a", "audio/mp4", Path(aac_path).read_bytes()),
        )
        status, _, data = srv.request(
            "POST", "/v1/audio/transcriptions", body, {"Content-Type": content_type})
        after = set(glob.glob(
            os.path.join(tempfile.gettempdir(), "audiocpp-server-*", "*.wav")))
        new_wavs = sorted(after - before)
        peak = wav_peak(new_wavs[-1]) if new_wavs else 0
        check(
            "decode falls back to first audio track when ffprobe is missing",
            status == 500 and b"model path does not exist" in data
            and len(new_wavs) == 1 and peak > 1000,
            f"status={status} body={data[:200]!r} new_wavs={new_wavs} peak={peak}",
        )


def check_ffmpeg_missing(server_exe, workdir, enabled_encoded):
    empty_path = os.path.join(workdir, "no-ffmpeg-path")
    os.makedirs(empty_path, exist_ok=True)
    env = os.environ.copy()
    env["PATH"] = empty_path
    with Server(server_exe, workdir, env=env, label="no-ffmpeg") as srv:
        status, _, data = srv.request("GET", "/v1/audio/formats")
        try:
            actual_formats = json.loads(data.decode("utf-8")).get("formats")
        except (UnicodeDecodeError, json.JSONDecodeError):
            actual_formats = None
        expected = [name for name in ["wav"] + enabled_encoded if name not in FFMPEG_FORMATS]
        check(
            "no ffmpeg: GET /v1/audio/formats hides ffmpeg formats",
            status == 200 and actual_formats == expected,
            f"status={status} body={data!r} expected={expected!r}",
        )
        wav_bytes = Path(os.path.join(workdir, "speech.wav")).read_bytes()
        for fmt in enabled_encoded:
            if fmt not in FFMPEG_FORMATS:
                continue
            status, _, data = srv.request(
                "POST", f"/v1/audio/encode?format={fmt}", wav_bytes,
                {"Content-Type": "audio/wav"})
            kind, message = error_info(data)
            check(
                f"no ffmpeg: encode?format={fmt} -> 400 naming ffmpeg",
                status == 400 and kind == "invalid_request_error" and "ffmpeg" in message,
                f"status={status} body={data[:300]!r}",
            )
            for path, body in [
                ("/v1/audio/speech",
                 {"model": "dummy", "input": "hello", "response_format": fmt}),
                ("/v1/tasks/run",
                 {"model": "dummy", "request": {"text": "hello"}, "response_format": fmt}),
            ]:
                status, _, data = srv.request("POST", path, body)
                kind, message = error_info(data)
                check(
                    f"no ffmpeg: {path} response_format={fmt} -> 400 naming ffmpeg",
                    status == 400 and kind == "invalid_request_error" and "ffmpeg" in message,
                    f"status={status} body={data[:300]!r}",
                )
        if "mp3" in enabled_encoded:
            status, content_type, data = srv.request(
                "POST", "/v1/audio/encode", wav_bytes, {"Content-Type": "audio/wav"})
            check(
                "no ffmpeg: MP3 encode still works",
                status == 200 and content_type.startswith("audio/mpeg"),
                f"status={status} content_type={content_type} body={data[:200]!r}",
            )
            status, _, data = srv.request(
                "POST", "/v1/audio/speech",
                {"model": "dummy", "input": "hello", "response_format": "mp3"})
            check(
                "no ffmpeg: speech response_format=mp3 reaches core",
                status == 500 and b"model path does not exist" in data,
                f"status={status} body={data[:200]!r}",
            )
        status, _, data = srv.request(
            "POST", "/v1/audio/speech",
            {"model": "dummy", "input": "hello", "response_format": "wav"})
        check(
            "no ffmpeg: speech response_format=wav reaches core",
            status == 500 and b"model path does not exist" in data,
            f"status={status} body={data[:200]!r}",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--server", default="build/bin/audiocpp_server",
        help="path to a built audiocpp_server binary")
    parser.add_argument(
        "--expect-formats", default=DEFAULT_FORMATS,
        help=f"comma-separated GET /v1/audio/formats list (default: {DEFAULT_FORMATS})")
    args = parser.parse_args()
    server = os.path.abspath(args.server)
    if not os.path.isfile(server):
        parser.error(f"server binary not found: {server}")
    expected_formats = [name.strip() for name in args.expect_formats.split(",") if name.strip()]
    workdir = tempfile.mkdtemp(prefix="audiocpp-formats-test-")
    try:
        with Server(server, workdir, label="default") as srv:
            run_tests(srv, workdir, expected_formats)
    finally:
        failed = [item for item in results if not item[1]]
        if failed:
            print(f"\nArtifacts kept in {workdir}")
        else:
            shutil.rmtree(workdir, ignore_errors=True)
    failed = [item for item in results if not item[1]]
    print(f"\nSUMMARY: {len(results) - len(failed)} passed, {len(failed)} failed")
    for name, _, detail in failed:
        print(f"  FAILED: {name} :: {detail}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
