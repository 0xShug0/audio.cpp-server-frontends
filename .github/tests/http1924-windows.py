"""Collect default listener Windows transport logs."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

root = Path.cwd()
logs = root / 'results'
logs.mkdir(exist_ok=True)
source = root / 'source'
build = source / 'build/debug'
env = os.environ.copy()

def run(args, name, expected=0):
    args = [str(x) for x in args]
    print('+', subprocess.list2cmdline(args), flush=True)
    with (logs / f'{name}.log').open('w', encoding='utf-8') as out:
        result = subprocess.run(args, env=env, stdout=out, stderr=subprocess.STDOUT)
    text = (logs / f'{name}.log').read_text(encoding='utf-8', errors='replace')
    print(text[-12000:], flush=True)
    if expected is not None and result.returncode != expected:
        raise RuntimeError(f'{name} exited {result.returncode}')
    return result.returncode, text

run([sys.executable, '-m', 'pip', 'install', 'ninja', '--index-url', 'https://pypi.org/simple'], 'install-ninja')
run(['cmake', '-S', source, '-B', build, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Debug',
     '-DENGINE_ENABLE_HIP=OFF', '-DENGINE_ENABLE_CUDA=OFF', '-DENGINE_ENABLE_VULKAN=OFF',
     '-DAUDIOCPP_BUILD_NATIVE_MODEL_MANAGER=OFF', '-DAUDIOCPP_BUILD_SERVER_FRONTENDS=OFF',
     '-DAUDIOCPP_MODEL_SET=custom', '-DAUDIOCPP_MODELS=sanotts',
     '-DENGINE_BUILD_EXTENDED_TESTS=ON'], 'configure')
run(['cmake', '--build', build, '--parallel', '8', '--target', 'http_live_body_test'], 'build')
run([build / 'bin/http_live_body_test.exe', '--log'], 'winsock')
