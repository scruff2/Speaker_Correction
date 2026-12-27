@echo off
rem Double-click this file to start speakercal.
rem The first time it installs what the program needs, after asking.
setlocal
title speakercal
cd /d "%~dp0"
if not exist "speakercal\scope_ui.py" goto unpack

set "VPY=.venv\Scripts\python.exe"
if not exist "%VPY%" goto first
"%VPY%" "tools\ready.py" 2>nul
if not errorlevel 0 goto first
if errorlevel 4 goto first
if errorlevel 3 goto open
if errorlevel 1 goto first

:start
echo.
echo   speakercal is starting. The first time this can take a minute.
"%VPY%" "tools\ready.py" --start %*
if not errorlevel 1 exit /b 0
echo.
echo   speakercal did not start. The reason is in the lines above, if it gave one.
echo.
pause
exit /b 1

:open
echo.
echo   speakercal is already open. Look for it on the taskbar.
ping -n 6 127.0.0.1 >nul
exit /b 0

:first
echo.
echo   speakercal has to be set up on this computer, once.
echo.
echo   This installs, from the internet:
echo     - Python 3.12, if you do not have it. The program is written in it.
echo     - The packages it uses. They go into this folder and take about 900 MB.
echo   It also puts a speakercal shortcut on your Desktop.
echo.
echo   It takes several minutes. No sound is played.
echo   Keep this folder where it is afterwards. If you want it elsewhere, answer N and move it first.
echo.
choice /c YN /m "  Go ahead"
if errorlevel 2 exit /b 1

call :find
if defined PY goto packages
echo.
echo   Installing Python 3.12. Windows may ask for your permission.
echo.
call winget install --id Python.Python.3.12 --exact --accept-source-agreements --accept-package-agreements
call :find
if not defined PY goto nopython

:packages
echo.
echo   Installing the packages. This is the long part.
echo   It seems to stand still for some minutes at "Installing collected packages".
echo   That is normal. Leave this window open.
echo.
%PY% -m venv .venv
if errorlevel 1 goto failed
"%VPY%" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto failed
"%VPY%" "tools\ready.py"
if not errorlevel 0 goto failed
if errorlevel 4 goto failed
if errorlevel 3 goto shortcut
if errorlevel 1 goto failed

:shortcut
echo.
set "HERE=%CD%"
powershell -NoProfile -Command "$f = Join-Path ([Environment]::GetFolderPath('Desktop')) 'speakercal.lnk'; if (Test-Path $f) { '  There is a speakercal shortcut on the Desktop already. It was left as it is.' } else { $s = (New-Object -ComObject WScript.Shell).CreateShortcut($f); $s.TargetPath = Join-Path $env:HERE '.venv\Scripts\pythonw.exe'; $s.Arguments = '-m speakercal.scope_ui'; $s.WorkingDirectory = $env:HERE; $s.IconLocation = Join-Path $env:HERE 'speakercal\speakercal.ico'; $s.Save(); '  There is now a speakercal shortcut on the Desktop.' }"
echo   Everything is installed.
goto start

:find
rem Sets PY to a Python 3.12, or to nothing.
set "PY="
py -3.12 -c "" >nul 2>nul && set "PY=py -3.12"
if defined PY exit /b 0
if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
exit /b 0

:unpack
echo.
echo   The rest of speakercal is not next to this file.
echo.
echo   If you opened it inside a ZIP file: close this, right-click the ZIP file,
echo   choose Extract All, and start it from the new folder.
echo.
pause
exit /b 1

:nopython
echo.
echo   Python 3.12 could not be installed from here.
echo   Install it yourself from this page, then start this file again:
echo.
echo     https://www.python.org/downloads/release/python-31210/
echo     ("Windows installer (64-bit)", near the bottom)
echo.
pause
exit /b 1

:failed
echo.
echo   The setup did not finish. The reason is in the lines above.
echo   Check the internet connection and the free space on the disk, then start this file again.
echo.
pause
exit /b 1
