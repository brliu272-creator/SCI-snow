@echo off
cd /d "%~dp0"
echo ============================================
echo  Step 1/4: Q1 clear enhancement
echo ============================================
python main.py --step q1 --device cuda
if %errorlevel% neq 0 (
    echo Q1 FAILED!
    pause
    exit /b 1
)
echo.
echo ============================================
echo  Step 2/4: Q2 progressive snow enhancement
echo ============================================
python main.py --step q2 --device cuda
if %errorlevel% neq 0 (
    echo Q2 FAILED!
    pause
    exit /b 1
)
echo.
echo ============================================
echo  Step 3/4: Evaluation
echo ============================================
python main.py --step eval --device cuda
echo.
echo ============================================
echo  Step 4/4: Demo image
echo ============================================
python main.py --step demo --device cuda
echo.
echo ============================================
echo  ALL DONE!
echo  Result: output\results\demo_comparison.png
echo ============================================
pause