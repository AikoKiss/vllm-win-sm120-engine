@echo off
setlocal
REM Universal portable Windows build script covering NVIDIA RTX 3000 (SM86),
REM Ampere DC (SM80), RTX 4000 (SM89), and RTX 5000 / PRO 6000 Blackwell (SM120a).
REM
REM Override any variable below in your shell before calling this script:
REM   set TORCH_CUDA_ARCH_LIST=8.6           (RTX 3090/3080/A6000 only)
REM   set TORCH_CUDA_ARCH_LIST=8.9           (RTX 4090/4080S 32GB only)
REM   set TORCH_CUDA_ARCH_LIST=8.6;8.9;12.0a (RTX 3000 + 4000 + 5000)

if not defined WORK set "WORK=C:\Users\lenha\.gemini\antigravity\scratch\vllm-win-sm120"
if not defined SRC set "SRC=%WORK%\vllm-source"
if not defined PY set "PY=%WORK%\.venv\Scripts\python.exe"
if not defined CUDA_HOME set "CUDA_HOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4"
if not defined CUDA_PATH set "CUDA_PATH=%CUDA_HOME%"
if not defined VLLM_CUDA_SHIM_DIR set "VLLM_CUDA_SHIM_DIR=%WORK:\=/%/cuda-shim"
if not defined VLLM_DSTORAGE_INCLUDE_DIR set "VLLM_DSTORAGE_INCLUDE_DIR=%WORK:\=/%/directstorage/native/include"
if not defined VLLM_WIN_NATIVE_SM120 set "VLLM_WIN_NATIVE_SM120=1"
if not defined TORCH_CUDA_ARCH_LIST set "TORCH_CUDA_ARCH_LIST=8.0;8.6;8.9;12.0a"
if not defined MAX_JOBS set "MAX_JOBS=8"
if not defined NVCC_THREADS set "NVCC_THREADS=2"
if not defined PROTOC set "PROTOC=%WORK%\tools\bin\protoc.exe"

call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat" x64
if errorlevel 1 exit /b 1

set "PATH=%WORK%\.venv\Scripts;%WORK%\tools\bin;%CUDA_HOME%\bin;%USERPROFILE%\.cargo\bin;%PATH%;C:\Program Files\Git\usr\bin"
set "VLLM_TARGET_DEVICE=cuda"
set "CMAKE_BUILD_TYPE=Release"
set "VLLM_DISABLE_SCCACHE=1"
set "SETUPTOOLS_SCM_PRETEND_VERSION=0.34.0"

echo === Universal Build: TORCH_CUDA_ARCH_LIST=%TORCH_CUDA_ARCH_LIST%  VLLM_WIN_NATIVE_SM120=%VLLM_WIN_NATIVE_SM120% ===

if exist "%WORK%\directstorage\native\bin\x64\dstorage.dll" (
  copy /Y "%WORK%\directstorage\native\bin\x64\dstorage.dll" "%SRC%\vllm\" >nul
  copy /Y "%WORK%\directstorage\native\bin\x64\dstoragecore.dll" "%SRC%\vllm\" >nul
)

cd /d "%SRC%"

if exist "tools\build_rust.py" (
  echo === [1/3] BUILDING RUST FRONTEND ===
  "%PY%" tools\build_rust.py --release
  if errorlevel 1 (
    echo WARNING: Rust frontend build failed; continuing with CUDA extensions...
  )
)

echo === [2/3] BUILDING MULTI-ARCH CUDA (SM80/86/89/120a) + WIN_SHM + DIRECTSTORAGE/IORING EXTENSIONS ===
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
echo === ALL DONE (%TORCH_CUDA_ARCH_LIST%) ===
exit /b 0
