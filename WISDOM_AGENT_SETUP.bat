@echo off
setlocal EnableExtensions

:: Portable, per-user Wisdom Agent setup. No administrator rights required.
set "PROJECT=%~dp0"
set "AGENT=%PROJECT%wisdom_agent.py"
set "LAUNCHER=%PROJECT%wisdom_agent_launch.bat"
set "TASK=WisdomAgentAutoStart"

echo.
echo  ===============================================
echo   Wisdom Agent - Windows setup
echo  ===============================================
echo.
if not exist "%AGENT%" (
    echo  ERROR: wisdom_agent.py was not found beside this setup script.
    echo  Expected: "%AGENT%"
    pause
    exit /b 1
)

:: Find a usable Python launcher before changing any user settings.
where py >nul 2>&1
if %errorlevel%==0 (
    set "PYTHON_CMD=py -3"
) else (
    where python >nul 2>&1
    if errorlevel 1 (
        echo  ERROR: Python 3 was not found on PATH.
        echo  Install Python 3 and enable "Add Python to PATH", then retry.
        pause
        exit /b 1
    )
    set "PYTHON_CMD=python"
)

:: Create a launcher that always uses this checkout's actual directory.
echo  [1/4] Creating portable launcher...
(
    echo @echo off
    echo setlocal
    echo cd /d "%%~dp0"
    echo %PYTHON_CMD% "%%~dp0wisdom_agent.py"
) > "%LAUNCHER%"
if errorlevel 1 (
    echo  ERROR: Could not create "%LAUNCHER%".
    pause
    exit /b 1
)

:: Register the URL protocol only for the current Windows user.
echo  [2/4] Registering wisdom-agent:// for this user...
reg add "HKCU\Software\Classes\wisdom-agent" /ve /d "URL:Wisdom Agent Protocol" /f >nul
if errorlevel 1 goto :registry_error
reg add "HKCU\Software\Classes\wisdom-agent" /v "URL Protocol" /d "" /f >nul
if errorlevel 1 goto :registry_error
reg add "HKCU\Software\Classes\wisdom-agent\shell\open\command" /ve /d "\"%ComSpec%\" /c start \"\" /min \"%LAUNCHER%\" " /f >nul
if errorlevel 1 goto :registry_error

:: Register a normal-privilege logon task for this user only.
echo  [3/4] Registering automatic startup...
schtasks /delete /tn "%TASK%" /f >nul 2>&1
schtasks /create /tn "%TASK%" /tr "\"%LAUNCHER%\" " /sc ONLOGON /rl LIMITED /f >nul
if errorlevel 1 (
    echo  WARNING: Task Scheduler registration failed.
    echo  You can still start the agent manually with:
    echo  "%LAUNCHER%"
) else (
    echo  Automatic startup registered for the current user.
)

:: Start now. The launcher stays attached to the agent process for logs.
echo  [4/4] Starting Wisdom Agent...
start "WisdomAgent" /min "%ComSpec%" /c ""%LAUNCHER%""
echo.
echo  Setup finished. Check the agent window or Task Manager.
echo  Agent URL: http://127.0.0.1:8765
echo.
pause
exit /b 0

:registry_error
echo  ERROR: Could not register the per-user URL protocol.
echo  No administrator rights are needed for HKCU registration.
pause
exit /b 1
