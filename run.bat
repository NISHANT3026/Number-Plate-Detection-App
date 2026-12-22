@echo off
REM ============================================================
REM SmartGate AI v4 — run.bat
REM ============================================================
echo.
echo  ╔═══════════════════════════════════════════╗
echo  ║   SmartGate AI v4 — Starting Server       ║
echo  ╚═══════════════════════════════════════════╝
echo.
cd backend
if not exist "venv\Scripts\activate" (echo Run setup.bat first! && pause && exit /b 1)
call venv\Scripts\activate
echo  ✓ Open: http://localhost:5000
echo Set DEFAULT_ADMIN_PASSWORD in backend/.env before starting.
echo  ✓ Press CTRL+C to stop
echo.
python app.py
pause
