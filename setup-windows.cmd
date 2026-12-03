@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
    python "%~dp0scripts\instructor.py" setup %*
) else (
    py -3.11 "%~dp0scripts\instructor.py" setup %*
)
set "result=%errorlevel%"
if not "%result%"=="0" (
    echo Setup failed. See INSTALLATION.md. / Kurulum basarisiz.
    pause
)
exit /b %result%
