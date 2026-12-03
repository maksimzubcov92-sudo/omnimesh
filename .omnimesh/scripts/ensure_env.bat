@echo off
rem Shared Windows Python environment bootstrap for OMNIMESH.
cd /d "%~dp0.."
if errorlevel 1 exit /b 1
if exist ".venv\Scripts\python.exe" goto use_existing
where py >nul 2>nul
if not errorlevel 1 goto detect_py_launcher
where python >nul 2>nul
if errorlevel 1 goto no_python
python -c "import sys; raise SystemExit(0 if sys.version_info >= (3,11) else 1)" >nul 2>nul
if errorlevel 1 goto no_python
python -m venv .venv
if errorlevel 1 goto venv_failed
goto use_existing
:detect_py_launcher
py -3.11 -c "import sys" >nul 2>nul
if not errorlevel 1 (py -3.11 -m venv .venv) else goto try312
if errorlevel 1 goto venv_failed
goto use_existing
:try312
py -3.12 -c "import sys" >nul 2>nul
if not errorlevel 1 (py -3.12 -m venv .venv) else goto try313
if errorlevel 1 goto venv_failed
goto use_existing
:try313
py -3.13 -c "import sys" >nul 2>nul
if errorlevel 1 goto no_python
py -3.13 -m venv .venv
if errorlevel 1 goto venv_failed
goto use_existing
:use_existing
set "OMNIMESH_PY=%CD%\.venv\Scripts\python.exe"
"%OMNIMESH_PY%" -c "import sys; raise SystemExit(0 if sys.version_info >= (3,11) else 1)" >nul 2>nul
if errorlevel 1 goto bad_venv
exit /b 0
:no_python
echo ERROR: Python 3.11-3.13 was not found. Install Python and enable the Python Launcher.
exit /b 1
:venv_failed
echo ERROR: Could not create .venv. Check Python installation and folder permissions.
exit /b 1
:bad_venv
echo ERROR: .venv uses an unsupported Python version. Remove only .venv and launch again.
exit /b 1
