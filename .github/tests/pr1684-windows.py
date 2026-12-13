import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

root = Path.cwd()
source = root / 'source'
results = root / 'results'
results.mkdir(exist_ok=True)
compiler = sys.argv[1]
build = source / 'build/debug'
records = []

def run(args, name, required=True, cwd=None):
    args = [str(x) for x in args]
    print('+', subprocess.list2cmdline(args), flush=True)
    with (results / (name + '.log')).open('w', encoding='utf-8') as log:
        p = subprocess.run(args, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, timeout=900)
    records.append({'name': name, 'command': args, 'returncode': p.returncode,
                    'windows_status': hex(p.returncode & 0xffffffff)})
    (results / 'commands.json').write_text(json.dumps(records, indent=2))
    if required and p.returncode:
        raise RuntimeError(f'{name}: {p.returncode}; see artifact log')

run(['python', '-m', 'pip', 'install', 'ninja'], 'install-ninja')
run(['powershell', '-NoProfile', '-Command', 'Get-CimInstance Win32_Processor | Format-List Name,NumberOfCores,NumberOfLogicalProcessors'], 'hardware')
run(['cl'], 'msvc-version', False)
if compiler == 'clang-cl':
    llvm = Path(r'C:/Program Files/LLVM/bin')
    if llvm.exists():
        os.environ['PATH'] = str(llvm) + os.pathsep + os.environ['PATH']
    run(['clang-cl', '--version'], 'clang-version')
run(['git', 'fetch', 'origin', 'pull/1684/head'], 'fetch-pr', cwd=source)
for label, revision in [('main', 'd6b1e19fcf02f825031b11e610f482010e424bb9'),
                        ('pr', '451e376b865d84b23c6548417f18bd28a859a86a')]:
    run(['git', 'checkout', '--detach', revision], label + '-checkout', cwd=source)
    run(['git', 'show', '-s', '--format=fuller', 'HEAD'], label + '-revision', cwd=source)
    cc = 'clang-cl' if compiler == 'clang-cl' else 'cl'
    run(['cmake', '-S', source / 'external/ggml', '-B', build, '-G', 'Ninja',
         '-DCMAKE_BUILD_TYPE=Debug', '-DBUILD_SHARED_LIBS=OFF', '-DGGML_BUILD_TESTS=ON',
         '-DGGML_BUILD_EXAMPLES=OFF', '-DGGML_CCACHE=OFF', '-DMATH_LIBRARY=', '-DGGML_CUDA=OFF', '-DGGML_HIP=OFF',
         '-DGGML_VULKAN=OFF', '-DGGML_OPENMP=OFF', '-DGGML_NATIVE=OFF',
         f'-DCMAKE_C_COMPILER={cc}', f'-DCMAKE_CXX_COMPILER={cc}'], label + '-configure')
    run(['cmake', '--build', build, '--parallel', '8', '--target', 'test-backend-ops'], label + '-build')
    exe = build / 'bin/test-backend-ops.exe'
    shutil.copy2(build / 'CMakeCache.txt', results / (label + '-CMakeCache.txt'))
    (results / (label + '-binary-sha256.txt')).write_text(hashlib.sha256(exe.read_bytes()).hexdigest())
    run([exe, '--help', '--log'], label + '-help', False)
    run([exe, '-b', 'CPU', '-o', 'ADD', '--threads', '4', '--log'], label + '-add', False)
    run([exe, '--suite', 'optimized_v1', '-b', 'CPU', '--backend-impl', 'optimized_v1', '--threads', '4', '--log'], label + '-optimized', False)
