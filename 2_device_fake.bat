@echo off
chcp 65001 >nul
title CAPTURE DEVICE (fake) :5001
cd /d "%~dp0"
rem stop any old server still holding this port
for /f "tokens=5" %%p in ('netstat -ano ^| findstr /R /C:":5001 .*LISTENING"') do taskkill /F /PID %%p >nul 2>&1
call .venv\Scripts\activate.bat
cd capture_device
python capture_server.py --fake
pause
