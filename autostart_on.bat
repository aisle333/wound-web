@echo off
chcp 65001 >nul
rem PC 에 로그인하면 3_launcher.bat 이 자동으로 켜지게 (시작프로그램 폴더에 바로가기 만들기)
cd /d "%~dp0"
powershell -NoProfile -Command "$s=(New-Object -ComObject WScript.Shell).CreateShortcut([Environment]::GetFolderPath('Startup')+'\wound_launcher.lnk'); $s.TargetPath='%~dp03_launcher.bat'; $s.WorkingDirectory='%~dp0'; $s.WindowStyle=7; $s.Save()"
echo 자동 실행을 켰습니다. 다음에 PC 에 로그인하면 버튼을 기다리는 창이 최소화된 채로 켜집니다.
echo 끄려면 autostart_off.bat 을 실행하세요.
pause
