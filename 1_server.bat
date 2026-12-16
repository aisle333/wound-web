@echo off
chcp 65001 >nul
title HOSPITAL SERVER :5000
cd /d "%~dp0"
rem stop any old server still holding this port
for /f "tokens=5" %%p in ('netstat -ano ^| findstr /R /C:":5000 .*LISTENING"') do taskkill /F /PID %%p >nul 2>&1
call .venv\Scripts\activate.bat
cd hospital_server
python app.py --host 0.0.0.0
pause
