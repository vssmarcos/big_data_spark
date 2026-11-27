@echo off
cd /d "%~dp0"
set JUPYTER_PREFER_ENV_PATH=1
".venv\Scripts\python.exe" -m jupyterlab spotify_genre_pipeline.ipynb
pause
