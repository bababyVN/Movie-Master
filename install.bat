@echo off
setlocal
cd /d "%~dp0"
where python >nul 2>nul || (echo [ERROR] Python 3.11+ is not installed or not on PATH. & pause & exit /b 1)
where ffmpeg >nul 2>nul || (echo [ERROR] FFmpeg is not on PATH. Install it from https://www.gyan.dev/ffmpeg/builds/ & pause & exit /b 1)
if not exist .venv python -m venv .venv || (echo [ERROR] could not create .venv & pause & exit /b 1)
.venv\Scripts\python -m pip install --upgrade pip
echo Installing PyTorch with CUDA (about 2.5 GB)...
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu126 || goto :fail
.venv\Scripts\python -m pip install -e ".[ai,dev]" || goto :fail
echo Downloading face models...
.venv\Scripts\python -c "from movie_editor.ai.models import download_face_models; download_face_models()" || goto :fail
if not exist .env copy .env.example .env >nul
echo.
echo Installation finished. Use make_video.bat to create a video.
pause
exit /b 0
:fail
echo [ERROR] installation failed, see the messages above.
pause
exit /b 1
