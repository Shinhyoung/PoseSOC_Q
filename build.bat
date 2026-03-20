@echo off
chcp 65001 >nul 2>&1
setlocal

REM ============================================================
REM  D455_YOLO26_PoseOSC - EXE Build Script (pip venv)
REM ============================================================

set "PROJECT_DIR=%~dp0"
set "VENV_DIR=%PROJECT_DIR%build_venv"
set "PYTHON_SYS=python"

echo ============================================================
echo  PoseOSC EXE Build Script (pip venv)
echo ============================================================

REM -- 1) Check system Python --
echo.
echo [1/5] Checking system Python ...
%PYTHON_SYS% --version 2>nul
if errorlevel 1 (
    echo [ERROR] python not found in PATH
    exit /b 1
)

REM -- 2) Create venv if not exists --
echo.
if exist "%VENV_DIR%\Scripts\python.exe" (
    echo [2/5] Build venv already exists: %VENV_DIR%
) else (
    echo [2/5] Creating build venv: %VENV_DIR% ...
    %PYTHON_SYS% -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo [ERROR] Failed to create venv
        exit /b 1
    )
)

REM -- Activate --
call "%VENV_DIR%\Scripts\activate.bat"

REM -- 3) Install dependencies --
echo.
echo [3/5] Installing dependencies ...
pip install --upgrade pip
pip install pyinstaller
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install ultralytics python-osc pyrealsense2 opencv-python numpy
if errorlevel 1 (
    echo [ERROR] pip install failed
    exit /b 1
)

REM -- 4) PyInstaller build --
echo.
echo [4/5] Building EXE with PyInstaller ...
cd /d "%PROJECT_DIR%"

pyinstaller ^
    --noconfirm ^
    --onedir ^
    --console ^
    --name "D455_YOLO26_PoseOSC" ^
    --add-data "botsort.yaml;." ^
    --add-data "yolo26n-pose.pt;." ^
    --add-data "yolo26m-pose.pt;." ^
    --add-data "yolo26n-cls.pt;." ^
    --add-data "poselib;poselib" ^
    --hidden-import "pythonosc" ^
    --hidden-import "pythonosc.udp_client" ^
    --hidden-import "pythonosc.osc_bundle_builder" ^
    --hidden-import "pythonosc.osc_message_builder" ^
    --hidden-import "pyrealsense2" ^
    --hidden-import "ultralytics" ^
    --hidden-import "torch" ^
    --hidden-import "numpy" ^
    --hidden-import "cv2" ^
    --collect-all "ultralytics" ^
    --copy-metadata "ultralytics" ^
    d455_yolo26_osc.py

if errorlevel 1 (
    echo [ERROR] PyInstaller build failed
    exit /b 1
)

REM -- 5) Done --
echo.
echo ============================================================
echo [5/5] Build complete!
echo   Output: %PROJECT_DIR%dist\D455_YOLO26_PoseOSC\
echo   EXE:    %PROJECT_DIR%dist\D455_YOLO26_PoseOSC\D455_YOLO26_PoseOSC.exe
echo ============================================================

deactivate
endlocal
