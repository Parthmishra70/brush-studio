@echo off
rem Brush Studio — start the local server (Windows)
rem
rem First run:
rem   - creates a .venv
rem   - installs PyTorch (CPU build) + all other dependencies including SAM2
rem   - downloads LaMa and SAM2 checkpoints (~340 MB total, once only)
rem
rem Every subsequent run starts the server immediately.
rem
rem Usage:
rem   run.bat              starts on http://127.0.0.1:3000
rem   set PORT=8080 & run.bat
setlocal
cd /d "%~dp0"

if "%PORT%"=="" set PORT=3000
if "%HOST%"=="" set HOST=127.0.0.1

set "SAM2_CKPT=checkpoints\sam2.1_hiera_tiny.pt"
set "SAM2_URL=https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt"

rem ── 1. Virtual environment ──────────────────────────────────────────────────
if not exist ".venv\Scripts\python.exe" (
  echo [studio] Creating .venv ...
  where py >nul 2>nul
  if errorlevel 1 ( python -m venv .venv ) else ( py -3 -m venv .venv )
  if errorlevel 1 goto :fail
)
set "VPY=.venv\Scripts\python.exe"

rem ── 2. Python packages ──────────────────────────────────────────────────────
"%VPY%" -c "import torch, cv2, numpy, filelock, imageio_ffmpeg, sam2" >nul 2>&1
if errorlevel 1 (
  echo [studio] Installing Python packages (first run, may take a few minutes^) ...
  "%VPY%" -m pip install --disable-pip-version-check -q -r requirements-torch.txt
  if errorlevel 1 goto :fail
  set SAM2_BUILD_CUDA=0
  "%VPY%" -m pip install --disable-pip-version-check -q -r requirements.txt
  if errorlevel 1 goto :fail
  echo [studio] Packages installed.
)

rem ── 3. SAM2 checkpoint ──────────────────────────────────────────────────────
if not exist "checkpoints" mkdir checkpoints
if not exist "%SAM2_CKPT%" (
  echo [studio] Downloading SAM2 checkpoint (~148 MB^) ...
  curl -L --progress-bar -o "%SAM2_CKPT%" "%SAM2_URL%"
  if errorlevel 1 goto :fail
  echo [studio] SAM2 checkpoint saved.
)

rem ── 4. LaMa checkpoint (downloaded on first inference by model_store.py) ───
rem    Nothing to do here — model_store.py handles it automatically.

rem ── 5. Start ────────────────────────────────────────────────────────────────
echo.
echo [studio] Starting Brush Studio on http://%HOST%:%PORT%
echo [studio] Open that URL in your browser. Press Ctrl+C to stop.
echo.
"%VPY%" server.py %PORT% %HOST%
goto :eof

:fail
echo.
echo [studio] Setup failed. Read the messages above.
pause
exit /b 1
