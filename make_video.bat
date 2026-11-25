@echo off
setlocal
cd /d "%~dp0"
echo === AI Movie Auto Editor ===
set /p SRT=Path to the SRT file: 
set /p VOICE=Voice file (optional, Enter to skip): 
set /p MOVIES=Folder with the movies: 
set /p OUT=Output folder (new or existing project): 
echo LLM that reads the script:
echo   manual = free, you paste prompts into a chat AI yourself
echo   web    = free, sent automatically to ChatGPT / Gemini / Claude in your browser (experimental, account risk)
echo   openrouter / ollama / none
set /p LLM=LLM [manual]: 
if "%LLM%"=="" set LLM=manual
set EXTRA=--tail-ms 2000
if not "%VOICE%"=="" set EXTRA=--voice "%VOICE%"
if /i "%LLM%"=="web" (
  set /p SITE=Website chatgpt / gemini / claude [chatgpt]: 
)
if /i "%LLM%"=="web" if "%SITE%"=="" set SITE=chatgpt
if /i "%LLM%"=="web" set EXTRA=%EXTRA% --web-site %SITE%
.venv\Scripts\python -m movie_editor run --srt "%SRT%" --movies "%MOVIES%" --out "%OUT%" --llm %LLM% %EXTRA%
echo.
echo Exit code %ERRORLEVEL%  (3 = waiting for your pasted LLM answers; run this again afterwards)
pause
