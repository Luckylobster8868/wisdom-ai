@echo off
:: ============================================================
::  WISDOM AGENT — One-Time Setup
::  Right-click this file → Run as administrator
:: ============================================================

net session >nul 2>&1
if %errorLevel% NEQ 0 (
    echo.
    echo  ERROR: Right-click this file and choose "Run as administrator"
    echo.
    pause
    exit /b 1
)

set PROJECT=C:\proi\WISDOM_AI\wisdom_ai
set AGENT=%PROJECT%\wisdom_agent.py
set LAUNCHER=%PROJECT%\wisdom_agent_launch.bat

echo.
echo  ===================================================
echo   Wisdom Agent Setup
echo  ===================================================
echo.

:: ── Step 1: Create silent launcher bat ──────────────────
echo  [1/3] Creating silent launcher...
(
echo @echo off
echo cd /d "%PROJECT%"
echo start "WisdomAgent" /min python "%AGENT%"
) > "%LAUNCHER%"
echo  Done: %LAUNCHER%
echo.

:: ── Step 2: Register wisdom-agent:// URL protocol ───────
echo  [2/3] Registering wisdom-agent:// protocol in registry...
reg add "HKEY_CLASSES_ROOT\wisdom-agent"                        /ve /d "URL:Wisdom Agent Protocol" /f >nul
reg add "HKEY_CLASSES_ROOT\wisdom-agent"                        /v "URL Protocol" /d "" /f >nul
reg add "HKEY_CLASSES_ROOT\wisdom-agent\shell\open\command"     /ve /d "cmd /c start \"WisdomAgent\" /min python \"%AGENT%\"" /f >nul
if %errorlevel% neq 0 (
    echo  ERROR: Registry write failed. Make sure you ran as Administrator.
    pause
    exit /b 1
)
echo  Done: wisdom-agent:// registered.
echo.

:: ── Step 3: Add to Windows startup (Task Scheduler) ─────
echo  [3/3] Adding to Task Scheduler for auto-start on login...
schtasks /delete /tn "WisdomAgentAutoStart" /f >nul 2>&1
schtasks /create /tn "WisdomAgentAutoStart" /tr "cmd /c start \"WisdomAgent\" /min python \"%AGENT%\"" /sc ONLOGON /rl HIGHEST /f /it /ru "%USERNAME%" >nul 2>&1
if %errorlevel% neq 0 (
    echo  WARNING: Task Scheduler setup failed. Agent won't auto-start on login.
    echo  But the wisdom-agent:// protocol IS registered - the Orb will start it.
) else (
    echo  Done: Agent will auto-start on every Windows login.
)
echo.

:: ── Step 4: Start agent right now ───────────────────────
echo  Starting Wisdom Agent for this session...
cd /d "%PROJECT%"
start "WisdomAgent" /min python "%AGENT%"

echo.
echo  ===================================================
echo   Setup complete!
echo.
echo   The agent now starts automatically in two ways:
echo   1. Every Windows login (Task Scheduler)
echo   2. Every time you open Wisdom AI (Orb auto-launch)
echo.
echo   Wait 15 seconds for the agent to come online.
echo  ===================================================
echo.
timeout /t 5 >nul
