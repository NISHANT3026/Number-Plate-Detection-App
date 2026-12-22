@echo off
REM ============================================================
REM SmartGate AI v4 — setup.bat
REM Run ONCE to set up on Windows
REM ============================================================
echo.
echo  ╔══════════════════════════════════════════╗
echo  ║   SmartGate AI v4 — First-Time Setup     ║
echo  ╚══════════════════════════════════════════╝
echo.

python --version >nul 2>&1
if errorlevel 1 (echo [ERROR] Python not found! Install Python 3.10/3.11 from python.org && pause && exit /b 1)
echo [✓] Python: && python --version

cd backend
echo [1/4] Creating virtual environment...
python -m venv venv
call venv\Scripts\activate
echo [2/4] Upgrading pip...
python -m pip install --upgrade pip --quiet
echo [3/4] Installing packages (5-10 mins)...
pip install -r requirements.txt
echo [4/4] Copying .env example...
if not exist ".env" (copy ".env.example" ".env" && echo [✓] .env created — edit SECRET_KEY!)

echo.
echo  ╔══════════════════════════════════════════╗
echo  ║   Setup complete! Run: run.bat           ║
echo  ║   Open: http://localhost:5000            ║
echo Set DEFAULT_ADMIN_PASSWORD in backend/.env before starting.
echo  ╚══════════════════════════════════════════╝
echo.
pause
