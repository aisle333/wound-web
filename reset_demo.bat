@echo off
chcp 65001 >nul
cd /d "%~dp0"
call .venv\Scripts\activate.bat
cd hospital_server
python make_demo_data.py
pause
