"""Collect Windows CPU and HIP inference logs and WAVs."""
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
run([sys.executable, '-m', 'pip', 'install', '--index-url', 'https://stable.repo.amd.com/rocm/whl-next/', 'rocm[libraries,devel]==10.0.0'], 'install-rocm')
run(['rocm-sdk', 'init'], 'init-rocm')
rocm = Path(subprocess.check_output(['rocm-sdk', 'path', '--root'], text=True).strip())
rocm_bin = subprocess.check_output(['rocm-sdk', 'path', '--bin'], text=True).strip()
rocm_cmake = subprocess.check_output(['rocm-sdk', 'path', '--cmake'], text=True).strip()
llvm = rocm / 'lib/llvm/bin'
env.update(ROCM_PATH=str(rocm), HIP_PATH=str(rocm), HIP_PLATFORM='amd',
           CMAKE_PREFIX_PATH=rocm_cmake, PATH=rocm_bin + os.pathsep + env['PATH'],
           HIP_DEVICE_LIB_PATH=str(rocm / 'lib/llvm/amdgcn/bitcode'), LLVM_PATH=str(rocm / 'lib/llvm'))
run([llvm / 'clang++.exe', '--version'], 'compiler')
run(['pwsh', '-NoProfile', '-File', source / 'scripts/build_windows_hip.ps1',
     '-RocmPath', rocm, '-GpuTargets', 'gfx1151', '-BuildDir', build,
     '-BuildType', 'Debug', '-NoNativeCpu', '-DeploymentBuild', '-Graphs', '-ConfigureOnly'], 'configure-hip')
args = ['cmake', '-S', source, '-B', build, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Debug',
        '-DCMAKE_CXX_STANDARD=17', '-DENGINE_ENABLE_HIP=ON', '-DENGINE_ENABLE_CUDA=OFF',
        '-DENGINE_ENABLE_VULKAN=OFF', '-DENGINE_ENABLE_NATIVE_CPU=OFF',
        '-DENGINE_ENABLE_CPU_ALL_VARIANTS=ON', '-DENGINE_ENABLE_OPENMP=OFF', '-DGGML_OPENMP=OFF',
        '-DAUDIOCPP_DEPLOYMENT_BUILD=ON', '-DAUDIOCPP_BUILD_NATIVE_MODEL_MANAGER=OFF',
        '-DAUDIOCPP_BUILD_SERVER_FRONTENDS=OFF', '-DAUDIOCPP_MODEL_SET=custom',
        '-DAUDIOCPP_MODELS=pocket_tts_small,supertonic,kitten_tts,piper_tts', '-DENGINE_BUILD_TESTS=OFF',
        '-DENGINE_BUILD_MODEL_TESTS=OFF', '-DENGINE_BUILD_EXTENDED_TESTS=OFF', '-DAUDIOCPP_BUILD_C_API=OFF',
        '-DENGINE_ENABLE_CUDA_GRAPHS=ON', '-DGPU_TARGETS=gfx1151',
        f'-DCMAKE_PREFIX_PATH={rocm_cmake}', f'-DCMAKE_C_COMPILER={llvm / "clang.exe"}',
        f'-DCMAKE_CXX_COMPILER={llvm / "clang++.exe"}',
        '-DCMAKE_C_FLAGS=-Wno-error=incompatible-pointer-types',
        f'-DCMAKE_CXX_FLAGS=-isystem "{(source / "external/cpp-httplib").as_posix()}"',
        '-DGGML_HIP_NO_VMM=ON']
run(args, 'configure')

import json
for label, rev in [('base', 'HEAD^'), ('pr', 'HEAD')]:
    run(['git', '-C', source, 'restore', '--source=' + rev, '--worktree', '--', 'src/framework/modules/conv_modules.cpp'], label + '-checkout')
    run(['cmake', '--build', build, '--parallel', '8', '--target', 'audiocpp_cli'], label + '-build')
    shutil.copy2(build / 'bin/audiocpp_cli.exe', build / 'bin' / (label + '.exe'))
cache = Path(env['LOCALAPPDATA']) / 'audio-cpp-ci/models'
models = {
    'pocket_tts_small': 'PocketTTS-Small-GGUF/english-18m/english-18m-f32.gguf',
    'supertonic': 'Supertonic-3-GGUF/supertonic-3-q8_0.gguf',
    'kitten_tts': 'KittenTTS-GGUF/kitten-tts-mini-0.8-orig.gguf',
    'piper_tts': 'Piper-TTS-GGUF/piper-en-us-lessac-medium-orig.gguf',
}
for path in [*models.values(), 'PocketTTS-Small-GGUF/english-18m/embeddings/alba.safetensors']:
    dest = cache / path
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        run(['curl.exe', '-fL', '--retry', '3', '-o', str(dest)+'.part',
             'https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/'+path], 'download-'+dest.name)
        os.replace(str(dest)+'.part', dest)
texts = ['Hi there.', 'Turn left at the next stop.',
         'The station was unusually quiet when the first train arrived on Tuesday morning.',
         'I checked the schedule twice before I left home. There was plenty of time for a coffee and a short walk through the park.']
for family, model in models.items():
    rows = [dict(id=f'input{i}', text=t, seed=1234) for i,t in enumerate(texts)]
    if family == 'pocket_tts_small':
        for row in rows:
            row['voice_id'] = 'alba'
    requests = logs / (family+'.json')
    requests.write_text(json.dumps(rows))
    for backend, impl in [('cpu', []), ('hip', []), ('cpu', ['--backend-impl', 'optimized_v1'])]:
        for i,label in enumerate(['base','pr','pr','base']):
            tag = f'{family}-{backend}-{impl[-1] if impl else "default"}-{label}-{i}'
            run([build / 'bin' / (label+'.exe'), '--task','tts','--family',family,
                 '--model',cache / model,'--backend',backend,'--threads','8',*impl,
                 '--request-sequence',requests,'--out-dir',logs / tag,'--log','--metrics'],tag,expected=None)
