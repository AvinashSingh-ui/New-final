@echo off
cd /d "%~dp0" || exit /b 1
call run_windows.bat --verify %*
