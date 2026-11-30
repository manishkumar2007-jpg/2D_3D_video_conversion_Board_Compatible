@echo off
cd /d "%~dp0\2D-to-3D-Video-Conversion-main"
call .venv\Scripts\python.exe neuro\neuro_player.py %*
pause

