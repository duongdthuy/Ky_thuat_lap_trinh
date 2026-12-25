@echo off
REM ==============================================================
REM  Chay ung dung web phan tich cam xuc binh luan tieng Viet
REM  Lan dau: tao moi truong ao .venv va cai thu vien (vai phut).
REM ==============================================================
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Dang tao moi truong ao .venv ...
    py -3 -m venv .venv 2>nul || python -m venv .venv
)
set PY=.venv\Scripts\python.exe
if not exist "%PY%" (
    echo Khong tim thay Python. Hay cai Python 3.10 tro len tu python.org
    pause
    exit /b 1
)
echo [2/3] Dang kiem tra / cai dat thu vien ...
"%PY%" -m pip install --disable-pip-version-check -q -r requirements.txt
REM Kiem tra mo hinh nap duoc voi phien ban thu vien hien tai;
REM neu chua co hoac khong tuong thich thi huan luyen lai.
"%PY%" -c "from vnsa.classical import SentimentModel as M; M.load(r'models/mo_hinh_tot_nhat.joblib')" 1>nul 2>nul
if errorlevel 1 (
    echo Chua co mo hinh hoac mo hinh khong tuong thich, dang huan luyen lai - mat khoang 30 phut ...
    "%PY%" ct2_phan_tich_cam_xuc.py thuc-nghiem
    "%PY%" ct5_cau_kho.py huan-luyen
    "%PY%" ct6_ngu_canh.py chon
)
echo [3/3] Mo ung dung tai http://localhost:8501 - nhan Ctrl+C de dung
"%PY%" -m streamlit run app.py
pause
