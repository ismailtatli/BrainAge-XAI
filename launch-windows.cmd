@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv-instructor\Scripts\python.exe" (
    echo Run setup-windows.cmd first. / Once setup-windows.cmd ile kurun.
    pause
    exit /b 2
)
".venv-instructor\Scripts\python.exe" "%~dp0scripts\instructor.py" launch %*
set "result=%errorlevel%"
if not "%result%"=="0" pause
exit /b %result%
