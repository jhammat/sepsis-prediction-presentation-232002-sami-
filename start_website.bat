@echo off
echo ============================================================================
echo   SepsisLab - PhysioNet/CinC 2019 Clinical Model Calculator & Benchmark UI
echo   Starting Backend API & Frontend Web Server on http://127.0.0.1:5000 ...
echo ============================================================================
start "" "http://127.0.0.1:5000"
"C:\Users\MR.Laptops\anaconda3\python.exe" "%~dp0app.py"
pause

