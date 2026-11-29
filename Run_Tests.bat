@echo off
title KRISHI-DRISHTI :: Automated Verification Suite
cd /d "%~dp0"
echo ============================================================================
echo   KRISHI-DRISHTI :: Running Master Test Suite
echo ============================================================================
python tests\run_all_tests.py
echo.
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Verification suite exited with code %ERRORLEVEL%.
) else (
    echo [SUCCESS] All verification checks passed!
)
pause
