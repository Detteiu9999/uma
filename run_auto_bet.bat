@echo off
setlocal
pushd "%~dp0"
if errorlevel 1 exit /b 1
python -X utf8 sync_balanced_results.py
if errorlevel 1 (
    popd
    endlocal
    exit /b 1
)
python -X utf8 schedule_bets.py --model diverse_rank --auto-bet
set "RESULT=%ERRORLEVEL%"
popd
endlocal & exit /b %RESULT%
