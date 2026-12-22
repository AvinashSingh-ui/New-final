@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || goto error
if not exist "webcam_demo.py" goto folder_error
if not exist "requirements.txt" goto folder_error
set "CHECK=import sys; sys.exit(0 if sys.version_info[:2] in ((3, 10), (3, 11)) and sys.maxsize > 2**32 else 1)"
set "ENV_DIR=.venv"
if not exist ".venv\Scripts\python.exe" goto search
".venv\Scripts\python.exe" -I -c "%CHECK%" >nul 2>&1
if not errorlevel 1 goto install
rem Leave an existing environment for another Python version untouched.
set "ENV_DIR=.venv-medi"
if not exist ".venv-medi\Scripts\python.exe" goto search
".venv-medi\Scripts\python.exe" -I -c "%CHECK%" >nul 2>&1
if not errorlevel 1 goto install
echo The existing .venv-medi is incompatible. Extract the project in a fresh folder.
goto error

:search
echo Looking for 64-bit Python 3.10 or 3.11...
set "PYTHON_EXE="
set "PYTHON_ARGS="
call :probe "%LocalAppData%\Programs\Python\Python311\python.exe"
call :probe "%ProgramFiles%\Python311\python.exe"
call :probe "%LocalAppData%\Python\pythoncore-3.11-64\python.exe"
call :probe "%LocalAppData%\Programs\Python\Python310\python.exe"
call :probe "%ProgramFiles%\Python310\python.exe"
call :probe "%LocalAppData%\Python\pythoncore-3.10-64\python.exe"
if defined PYTHON_EXE goto create
for /f "delims=" %%P in ('where.exe python.exe python3.11.exe python3.10.exe 2^>nul') do call :probe "%%P"
if defined PYTHON_EXE goto create
for %%V in (3.11 3.10) do call :launcher %%V
if not defined PYTHON_EXE goto missing

:create
echo Creating a Python environment in %ENV_DIR%...
"%PYTHON_EXE%" %PYTHON_ARGS% -m venv "%ENV_DIR%"
if errorlevel 1 goto error

:install
set "ENV_PY=%ENV_DIR%\Scripts\python.exe"
if exist "%ENV_DIR%\installed-requirements.txt" (
    fc /b requirements.txt "%ENV_DIR%\installed-requirements.txt" >nul
    if not errorlevel 1 goto run
)
"%ENV_PY%" -m pip install -r requirements.txt
if errorlevel 1 goto error
copy /y requirements.txt "%ENV_DIR%\installed-requirements.txt" >nul

:run
"%ENV_PY%" webcam_demo.py %*
if errorlevel 1 goto error
exit /b 0

:launcher
if defined PYTHON_EXE exit /b 0
py -%1 -I -c "%CHECK%" >nul 2>&1
if errorlevel 1 exit /b 0
set "PYTHON_EXE=py"
set "PYTHON_ARGS=-%1"
exit /b 0

:probe
if defined PYTHON_EXE exit /b 0
if not exist "%~1" exit /b 0
if /i "%~1"=="%LocalAppData%\Microsoft\WindowsApps\python.exe" exit /b 0
"%~1" -I -c "%CHECK%" >nul 2>&1
if not errorlevel 1 set "PYTHON_EXE=%~1"
exit /b 0

:missing
echo Could not find 64-bit Python 3.10 or 3.11 on this PC.
echo Get the Windows installer ^(64-bit^) at https://www.python.org/downloads/release/python-3119/
echo Select Add python.exe to PATH. Then double-click run_windows.bat again.
goto error

:folder_error
echo Extract the entire ZIP before running this file beside webcam_demo.py.
:error
pause
exit /b 1
