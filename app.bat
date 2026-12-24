@echo off
title Elevator Maintenance System
echo ========================================================
echo Starting Elevator Predictive Maintenance System...
echo ========================================================
echo.

cd /d "%~dp0"
echo Current directory: %CD%
echo.

if exist ".venv\Scripts\python.exe" (
    echo [1/3] Using virtual environment Python...
    ".venv\Scripts\python.exe" -m streamlit run app.py
    goto end
)

if exist ".venv\Scripts\streamlit.exe" (
    echo [2/3] Using virtual environment Streamlit...
    ".venv\Scripts\streamlit.exe" run app.py
    goto end
)

echo [3/3] Trying system Streamlit / Python...
streamlit run app.py 2>nul || python -m streamlit run app.py 2>nul || py -m streamlit run app.py

:end
echo.
echo ========================================================
echo Process finished. (Press any key to exit this window)
echo ========================================================
pause
