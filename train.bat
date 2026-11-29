@echo off
rem One-command entry: install env (first run only) then train. Extra args go to train_unified.py
rem   train.bat
rem   train.bat --batch 16 --epochs 300
rem   train.bat --resume
setlocal
cd /d "%~dp0"
if not exist ".venv\.setup_ok" (
    echo [train.bat] Moi truong chua cai xong - chay setup.ps1 ...
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1"
    if errorlevel 1 (
        echo [train.bat] setup.ps1 that bai, xem loi o tren.
        exit /b 1
    )
)
".venv\Scripts\python.exe" "%~dp0train_unified.py" %*
exit /b %errorlevel%
