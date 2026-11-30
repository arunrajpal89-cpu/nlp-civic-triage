@echo off
REM ============================================================
REM  PS2 Civic Complaint Triage - one-click launcher
REM  Double-click this file to start the dashboard.
REM ============================================================
title Civic Complaint Triage - Server
cd /d "%~dp0"

echo.
echo [1/4] Checking Python...
python --version >nul 2>&1
if errorlevel 1 (
    echo   ERROR: Python is not installed or not on PATH.
    pause
    exit /b 1
)
python -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 14) else 1)" >nul 2>&1
if errorlevel 1 (
    echo   WARNING: this project was tested on Python 3.14 - other versions may fail to install the pinned libraries.
)

echo [2/4] Checking required libraries...
python -c "import pandas, numpy, scipy, sklearn, yaml, fastapi, uvicorn, matplotlib, huggingface_hub, safetensors, tokenizers" >nul 2>&1
if errorlevel 1 (
    echo   Missing libraries - installing the exact versions from requirements.txt, one time only...
    python -m pip install -r requirements.txt
    if errorlevel 1 (
        echo   ERROR: library install failed. Check your internet connection and Python version.
        pause
        exit /b 1
    )
)

echo [3/4] Checking trained models...
set NEED_SETUP=0
for %%M in (clf_classical clf_transformer lid_coli lid_transformer ner_transformer) do (
    if not exist "models\%%M.pkl" set NEED_SETUP=1
)
if "%NEED_SETUP%"=="1" (
    echo   Building all models - about 30 minutes on a laptop, one time only.
    echo   Please keep this window open; it may look idle while it works.
    python -m src.setup_models
    if errorlevel 1 (
        echo   ERROR: model setup failed - see the message above.
        pause
        exit /b 1
    )
)

echo [4/4] Starting dashboard at http://127.0.0.1:8000
echo   Your browser will open in a few seconds.
echo   To STOP the project: close this window or press Ctrl+C.
echo.
start "" cmd /c "timeout /t 4 /nobreak >nul & start http://127.0.0.1:8000"
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000

echo.
echo Server stopped. If you saw an error above (for example "address already in use"),
echo close any other window running the project and try again.
pause
