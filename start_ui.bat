@echo off
cd /d "%~dp0"
"%~dp0.venv\Scripts\python" -m movie_editor ui %*
