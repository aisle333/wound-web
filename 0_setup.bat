@echo off
chcp 65001 >nul
title SETUP (처음 한 번)
cd /d "%~dp0"
echo [1/3] 가상환경 만들기 (.venv)
if not exist .venv\Scripts\python.exe python -m venv .venv
echo [2/3] 패키지 설치
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install pyrealsense2
echo [3/3] 데모 데이터와 계정 만들기
cd hospital_server
..\.venv\Scripts\python.exe make_demo_data.py
echo.
echo 끝났습니다. 1_server.bat 과 2_device_camera.bat (또는 2_device_fake.bat) 을 켜세요.
pause
