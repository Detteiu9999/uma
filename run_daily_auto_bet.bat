@echo off
setlocal
pushd "%~dp0"
if errorlevel 1 exit /b 1
python -X utf8 sync_balanced_results.py
if errorlevel 1 goto ERROR
call run_daily_predictions.bat
if errorlevel 1 goto ERROR
call run_auto_bet.bat
set "RESULT=%ERRORLEVEL%"
popd
endlocal & exit /b %RESULT%
:ERROR
popd
endlocal
exit /b 1
