@echo off
REM ==============================================================
REM  Chay lai toan bo thuc nghiem cua bao cao (Chuong 3)
REM  Ket qua (JSON, CSV, bieu do PNG) ghi vao thu muc results\
REM ==============================================================
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist ".venv\Scripts\python.exe" (
    py -3 -m venv .venv 2>nul || python -m venv .venv
)
set PY=.venv\Scripts\python.exe
"%PY%" -m pip install --disable-pip-version-check -q -r requirements.txt
echo === Kiem thu don vi ===
"%PY%" -m pytest -q
echo === Hai chuong trinh minh hoa trong phu luc A, B ===
"%PY%" minh_hoa_1_tach_tu.py
"%PY%" minh_hoa_2_cam_xuc.py
echo === Chuong trinh 1: tach tu, gan nhan, mo hinh ngon ngu ===
"%PY%" ct1_xu_ly_ngon_ngu.py tat-ca
echo === Chuong trinh 2: phan tich cam xuc (UIT-ViSFD) ===
"%PY%" ct2_phan_tich_cam_xuc.py thuc-nghiem
echo === Chuong trinh 4: da linh vuc, tu khoa, tach y (khoang 30 phut) ===
"%PY%" ct4_da_linh_vuc.py thuc-nghiem
echo === Chuong trinh 5: bon loai cau kho (khoang 5 phut) ===
"%PY%" ct5_cau_kho.py danh-gia
echo === Chuong trinh 6: mang doc ca cau, cau la (khoang 20 phut) ===
"%PY%" ct6_ngu_canh.py danh-gia
echo Xong. Xem ket qua trong thu muc results\
pause
