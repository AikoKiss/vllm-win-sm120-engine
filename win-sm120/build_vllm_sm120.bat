@echo off
setlocal
set "WORK=C:\Users\lenha\.gemini\antigravity\scratch\vllm-win-sm120"
set "SRC=%WORK%\vllm-source"
set "PY=%WORK%\.venv\Scripts\python.exe"

call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat" x64
if errorlevel 1 exit /b 1

set "PATH=%WORK%\.venv\Scripts;%WORK%\tools\bin;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin;%USERPROFILE%\.cargo\bin;%PATH%;C:\Program Files\Git\usr\bin"
set "CUDA_HOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4"
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4"
set "VLLM_CUDA_SHIM_DIR=C:/Users/lenha/.gemini/antigravity/scratch/vllm-win-sm120/cuda-shim"
set "VLLM_DSTORAGE_INCLUDE_DIR=C:/Users/lenha/.gemini/antigravity/scratch/vllm-win-sm120/directstorage/native/include"
set "VLLM_WIN_NATIVE_SM120=1"
set "TORCH_CUDA_ARCH_LIST=12.0a"
set "VLLM_TARGET_DEVICE=cuda"
set "CMAKE_BUILD_TYPE=Release"
set "VLLM_DISABLE_SCCACHE=1"
set "SETUPTOOLS_SCM_PRETEND_VERSION=0.34.0"
set "MAX_JOBS=8"
set "NVCC_THREADS=2"
set "PROTOC=%WORK%\tools\bin\protoc.exe"

copy /Y "%WORK%\directstorage\native\bin\x64\dstorage.dll" "%SRC%\vllm\" >nul
copy /Y "%WORK%\directstorage\native\bin\x64\dstoragecore.dll" "%SRC%\vllm\" >nul

cd /d "%SRC%"

if exist "tools\build_rust.py" (
  echo === [1/3] BUILDING RUST FRONTEND ===
  "%PY%" tools\build_rust.py --release
  if errorlevel 1 (
    echo WARNING: Rust frontend build failed; continuing with CUDA extensions...
  )
)

echo === [2/3] BUILDING CUDA SM120 NVFP4 + DIRECTSTORAGE PLE EXTENSIONS ===
"%PY%" setup.py build_ext --inplace -v
if errorlevel 1 (
  echo ERROR: build_ext failed with %errorlevel%
  exit /b %errorlevel%
)

echo === [3/3] ASSEMBLING WHEEL ===
set "VLLM_USE_LOCAL_PRECOMPILED=1"
set "VLLM_SKIP_PRECOMPILED_VERSION_SUFFIX=1"
set "VLLM_VERSION_OVERRIDE=0.34.0"
if not exist "%WORK%\dist" mkdir "%WORK%\dist"
subst V: /D >nul 2>&1
subst V: "%SRC%"
if errorlevel 1 (
  echo ERROR: subst V: failed
  exit /b 1
)
pushd V:\
uv build --python "%PY%" --wheel --no-build-isolation --out-dir "%WORK%\dist"
set "WHL_ERR=%errorlevel%"
popd
subst V: /D >nul 2>&1
if not "%WHL_ERR%"=="0" (
  echo ERROR: wheel build failed with %WHL_ERR%
  exit /b %WHL_ERR%
)
echo === ALL DONE ===
exit /b 0
