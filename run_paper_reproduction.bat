@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
if not exist logs mkdir logs
set "LOG=logs\reproduction.log"
echo ==== %date% %time% BASELINE START >> "%LOG%"
echo Log: %CD%\%LOG%

echo [1/5] Check Python packages and CUDA...
call run_python.bat -c "import torch,numpy,pandas,sklearn,mediapipe,cv2; print('torch',torch.__version__,'CUDA',torch.cuda.is_available()); raise SystemExit(0 if torch.cuda.is_available() else 1)" >> "%LOG%" 2>&1
if errorlevel 1 goto fail

echo [2/5] Test baseline...
call run_python.bat -m pytest reproduction\tests -q >> "%LOG%" 2>&1
if errorlevel 1 goto fail

echo [3/5] Check/extract landmark cache...
call run_python.bat -m reproduction.extract --workers 4 >> "%LOG%" 2>&1
if errorlevel 1 goto fail

echo [4/5] Run 3 paper presets x 5 seeds; completed runs are skipped...
call run_python.bat -m reproduction.run_grid --stage paper-best --seeds 42 100 2026 7 1234 >> "%LOG%" 2>&1
if errorlevel 1 goto fail

echo [5/5] Summarize baseline...
call run_python.bat -m reproduction.summarize > logs\summary_paper_best.txt 2>&1
if errorlevel 1 goto fail
type logs\summary_paper_best.txt
echo ==== %date% %time% BASELINE DONE >> "%LOG%"
echo DONE. Full grid experiments require an explicit separate command; see reproduction\README.md.
exit /b 0

:fail
echo ==== %date% %time% BASELINE FAILED >> "%LOG%"
echo FAILED. See %LOG%.
exit /b 1
