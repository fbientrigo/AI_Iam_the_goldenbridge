@echo off
setlocal
cd /d "%~dp0"
set "URL=http://127.0.0.1:8765"

powershell -NoProfile -Command "try { (Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 '%URL%/api/state') | Out-Null; exit 0 } catch { exit 1 }"
if %errorlevel%==0 (
  start "" "%URL%"
  exit /b 0
)

start "Golden Bridge Dia 2" "%~dp0.venv\Scripts\python.exe" "%~dp0app.py"
echo Iniciando Golden Bridge en %URL% ...
powershell -NoProfile -Command "for ($i=0; $i -lt 90; $i++) { try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 '%URL%/' | Out-Null; exit 0 } catch { Start-Sleep -Seconds 1 } }; exit 1"
start "" "%URL%"
