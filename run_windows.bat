@echo off
echo ========================================
echo Face Recognition System Startup
echo ========================================
echo.

REM Check if conda is installed
where conda >nul 2>nul
if %errorlevel% neq 0 (
    echo ERROR: Conda not found! Please install Anaconda/Miniconda first.
    pause
    exit /b 1
)

REM Activate conda environment
echo Activating conda environment...
call conda activate face_recognition
if %errorlevel% neq 0 (
    echo ERROR: Failed to activate conda environment!
    echo Please run: conda env create -f environment.yml
    pause
    exit /b 1
)

REM Check if go2rtc exists
if not exist "go2rtc.exe" (
    echo WARNING: go2rtc.exe not found!
    echo Please download go2rtc for Windows from:
    echo https://github.com/AlexxIT/go2rtc/releases
    echo.
)

REM Start go2rtc in background (if exists)
if exist "go2rtc.exe" (
    echo Starting go2rtc...
    start /B go2rtc.exe -config go2rtc.yaml
    timeout /t 3 >nul
)

REM Start FastAPI server
echo.
echo Starting Face Recognition System...
echo Access the web interface at: http://localhost:8000
echo API documentation at: http://localhost:8000/docs
echo.
echo Press Ctrl+C to stop the server
echo.

python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

pause