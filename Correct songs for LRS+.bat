@echo off
rem Drop WAV files, or a folder of them, on this file.
rem A corrected copy of each is written to the "corrected" folder next to this file.
rem The originals are not changed.
rem
rem To use other corrections, change the two file names below. The names are
rem listed in the app under View corrections.
setlocal
set "HERE=%~dp0"
set "LEFT=%HERE%corrections\correction_20261220_200644.npz"
set "RIGHT=%HERE%corrections\correction_20261220_200647.npz"
set "SUFFIX=corrected, LRS+ listening position"

if "%~1"=="" (
  echo Drop one or more WAV files, or a folder of them, on this file.
  echo.
  pause
  exit /b 1
)
cd /d "%HERE%"
".venv\Scripts\python.exe" -m speakercal.cli export --left "%LEFT%" --right "%RIGHT%" --suffix "%SUFFIX%" --song %*
echo.
pause
