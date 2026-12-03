@echo off
setlocal EnableExtensions
set "ENGINE=%~dp0.omnimesh"
if not exist "%ENGINE%\scripts\ensure_env.bat" goto missing
cd /d "%ENGINE%"
if errorlevel 1 goto failed
call "%ENGINE%\scripts\ensure_env.bat"
if errorlevel 1 goto failed
"%OMNIMESH_PY%" "%ENGINE%\scripts\ensure_deps.py" requirements.txt
if errorlevel 1 goto failed
powershell -NoProfile -ExecutionPolicy Bypass -File "%ENGINE%\scripts\start_local.ps1" -PythonExe "%OMNIMESH_PY%"
if errorlevel 1 goto failed
exit /b 0
:missing
echo OMNIMESH engine folder is missing. Re-extract the full ZIP package.
goto failed
:failed
echo.
echo Start could not launch. Read the error above, then press any key.
pause
exit /b 1
