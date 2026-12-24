@echo off
setlocal
pushd "%~dp0"
if errorlevel 1 exit /b 1
python -X utf8 update_training_data.py --year 2026 --repair-existing
if errorlevel 1 goto ERROR
python -X utf8 predict_model.py --model diverse_rank --train --min-year 2010 --train-through 2026
if errorlevel 1 goto ERROR
python -X utf8 -m verification.validate_diverse_rank
if errorlevel 1 goto ERROR
popd
endlocal
exit /b 0
:ERROR
popd
endlocal
exit /b 1
