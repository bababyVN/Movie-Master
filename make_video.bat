@echo off
setlocal
cd /d "%~dp0"
echo === AI Movie Auto Editor ===
set /p SRT=Path to the SRT file: 
set /p MOVIES=Folder with the movies: 
set /p OUT=Output folder (new or existing project): 
echo LLM that reads the script: manual (free, you paste prompts) / openrouter / ollama / none
set /p LLM=LLM [manual]: 
if "%LLM%"=="" set LLM=manual
.venv\Scripts\python -m movie_editor run --srt "%SRT%" --movies "%MOVIES%" --out "%OUT%" --llm %LLM% --tail-ms 2000
echo.
echo Exit code %ERRORLEVEL%  (3 = waiting for your pasted LLM answers; run this again afterwards)
pause
