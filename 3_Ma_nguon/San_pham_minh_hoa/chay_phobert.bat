@echo off
REM ==============================================================
REM  Tinh chinh PhoBERT tren CPU (gioi han 3000 mau, 2 epoch).
REM  Can Internet o lan dau (tai torch ~200 MB, PhoBERT ~540 MB).
REM  Thoi gian du kien tren laptop CPU: 30-60 phut.
REM  Co GPU / Google Colab: bo tham so --max-train de dung toan bo.
REM ==============================================================
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist ".venv\Scripts\python.exe" (
    py -3 -m venv .venv 2>nul || python -m venv .venv
)
set PY=.venv\Scripts\python.exe
"%PY%" -m pip install --disable-pip-version-check -q -r requirements-phobert.txt
"%PY%" ct3_phobert.py huan-luyen --epochs 2 --max-train 3000
echo Ket qua: results\ct3_phobert.json ; mo hinh: models\phobert_sentiment\
pause
