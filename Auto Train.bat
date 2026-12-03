@echo off
setlocal EnableExtensions
set "ENGINE=%~dp0.omnimesh"
if not exist "%ENGINE%\scripts\ensure_env.bat" goto missing
cd /d "%ENGINE%"
if errorlevel 1 goto failed
call "%ENGINE%\scripts\ensure_env.bat"
if errorlevel 1 goto failed
"%OMNIMESH_PY%" "%ENGINE%\scripts\ensure_deps.py" training/requirements.txt
if errorlevel 1 goto failed
rem CUDA PyTorch and Blender 4.x are installed once if missing; failures are shown in the dashboard, not fatal here.
"%OMNIMESH_PY%" "%ENGINE%\scripts\ensure_torch.py"
"%OMNIMESH_PY%" "%ENGINE%\scripts\ensure_blender.py"
"%OMNIMESH_PY%" "%ENGINE%\scripts\omnimesh_cli.py" install-shim
"%OMNIMESH_PY%" "%ENGINE%\scripts\launch_auto_train.py"
if errorlevel 1 goto failed
exit /b 0
:missing
echo OMNIMESH engine folder is missing. Re-extract the full ZIP package.
goto failed
:failed
echo.
echo Auto Train could not launch. Read the error above, then press any key.
pause
exit /b 1
