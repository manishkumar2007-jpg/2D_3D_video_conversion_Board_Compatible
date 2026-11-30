@echo off
cd /d "%~dp0\2D-to-3D-Video-Conversion-main"
call .venv\Scripts\python.exe calibration\calibration.py %*
pause

