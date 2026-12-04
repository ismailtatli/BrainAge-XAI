@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv-preview\Scripts\python.exe" (
    echo Run preview-setup first. See INSTALLATION.md.
    pause
    exit /b 2
)
".venv-preview\Scripts\python.exe" "%~dp0scripts\instructor.py" preview %*
set "result=%errorlevel%"
if not "%result%"=="0" pause
exit /b %result%
