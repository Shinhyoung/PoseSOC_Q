@echo off
chcp 65001 >nul 2>&1
setlocal

REM  빌드 산출물 정리 (venv는 유지)
set "PROJECT_DIR=%~dp0"

echo Cleaning build artifacts ...
if exist "%PROJECT_DIR%build" rmdir /s /q "%PROJECT_DIR%build"
if exist "%PROJECT_DIR%dist" rmdir /s /q "%PROJECT_DIR%dist"
if exist "%PROJECT_DIR%D455_YOLO26_PoseOSC.spec" del "%PROJECT_DIR%D455_YOLO26_PoseOSC.spec"
echo Done.

echo.
echo To also remove the build venv, run:
echo   rmdir /s /q "%PROJECT_DIR%build_venv"

endlocal
