@echo off
setlocal
cd /d "%~dp0"
echo === AI Movie Auto Editor - find missing sources ===
set /p SRT=Script file (.srt or .txt): 
set /p MOVIES=Movies root folder (one sub-folder per chapter): 
set /p OUT=Project folder: 
echo LLM that reads the script: manual / web / openrouter / none
set /p LLM=LLM [manual]: 
if "%LLM%"=="" set LLM=manual
set EXTRA=
if /i "%LLM%"=="web" (
  set /p SITE=Website chatgpt / gemini / claude [chatgpt]: 
)
if /i "%LLM%"=="web" if "%SITE%"=="" set SITE=chatgpt
if /i "%LLM%"=="web" set EXTRA=--web-site %SITE%
set /p FETCH=Download the free sources now? y/n [n]: 
if /i "%FETCH%"=="y" set EXTRA=%EXTRA% --fetch
.venv\Scripts\python -m movie_editor sources --srt "%SRT%" --movies "%MOVIES%" --out "%OUT%" --llm %LLM% %EXTRA%
echo.
echo Exit code %ERRORLEVEL%  (3 = waiting for your pasted LLM answers; run this again afterwards)
echo Open sources_needed.md in the project folder to see the list.
pause
