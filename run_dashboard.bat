@echo off
cd /d C:\Users\user\demand_forecast
echo 대시보드를 시작합니다...
echo 브라우저에서 http://localhost:8501 접속하세요
echo 종료하려면 이 창에서 Ctrl+C 를 누르세요
echo.
C:\Users\user\anaconda3\envs\demand_forecast\python.exe -m streamlit run dashboard.py
pause
