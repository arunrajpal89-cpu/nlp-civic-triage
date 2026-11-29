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

echo [2/4] Checking required libraries...
python -c "import pandas, numpy, sklearn, fastapi, uvicorn, matplotlib" >nul 2>&1
if errorlevel 1 (
    echo   Missing libraries - installing the core set, one time only...
    python -m pip install pandas numpy scikit-learn fastapi uvicorn matplotlib seaborn pydantic
    if errorlevel 1 (
        echo   ERROR: library install failed. Check your internet connection.
        pause
        exit /b 1
    )
)

echo [3/4] Checking trained model...
if not exist "models\clf_classical.pkl" (
    echo   No model found - training the classical model, one time only...
    python -c "from src.config import set_seed, SPLITS_DIR, default_train_file; from src.io_utils import read_csv_rows; from src.classify import classical; set_seed(); classical.train_classical_classifiers(read_csv_rows(default_train_file()), read_csv_rows(SPLITS_DIR/'val.csv')); print('  Model trained.')"
    if errorlevel 1 (
        echo   ERROR: training failed - see the message above.
        pause
        exit /b 1
    )
)

if not exist "models\lid_coli.pkl" (
    echo   Building the Kannada-English language-ID model from data\coli_kanglish, one time only...
    python -m src.eval_coli data/coli_kanglish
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
