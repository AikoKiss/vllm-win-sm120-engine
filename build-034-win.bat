@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set "PATH=E:\vLLM-0.33\vllm-windows-build-0.33.0-win-cu130\python\Scripts;%PATH%"
set "CUDA_HOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3"
set "PROTOC=C:\Users\Astemir\.qwen\tmp\protoc\bin\protoc.exe"
set "VLLM_TARGET_DEVICE=cuda"
set "SETUPTOOLS_SCM_PRETEND_VERSION=0.34.0"
set "TORCH_CUDA_ARCH_LIST=8.6"
set "MAX_JOBS=16"
set "VLLM_DISABLE_SCCACHE=1"
set "CMAKE_BUILD_TYPE=Release"
cd /d "C:\Users\Astemir\.qwen\tmp\vllm034"
"E:\vLLM-0.33\vllm-windows-build-0.33.0-win-cu130\python\python.exe" -m pip wheel . --no-build-isolation --no-deps -w dist -v
endlocal
