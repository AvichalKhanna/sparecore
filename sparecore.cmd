@echo off
rem SpareCore engine's command. The release has its own Python; a source checkout uses the one on PATH.
setlocal
set "PY=%~dp0python\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" "%~dp0app\cli.py" %*
