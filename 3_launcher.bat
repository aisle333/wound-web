@echo off
chcp 65001 >nul
title LAUNCHER (버튼 길게 누르면 켜기/끄기)
cd /d "%~dp0"
if exist .venv\Scripts\python.exe (set PY=.venv\Scripts\python.exe) else (set PY=python)
%PY% launcher.py %*
pause
