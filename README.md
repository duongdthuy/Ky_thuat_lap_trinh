# Chuyên đề 30 – Xử lý ngôn ngữ tự nhiên tiếng Việt

Bài tập lớn học phần **Kỹ thuật lập trình** – Cao học K36, Trường Đại học Sư
phạm Hà Nội. Sản phẩm minh họa: **hệ thống phân tích cảm xúc bình luận tiếng
Việt** (chuẩn hóa, khôi phục dấu, tách từ, tách ý, từ khóa cảm xúc, phân loại tiêu
cực / trung tính / tích cực, mạng Transformer đọc cả câu để nhận ra mỉa mai và
khen chê ngầm, ứng dụng web Streamlit).

| | |
|---|---|
| Thành viên | Đinh Thùy Dương, Đoàn Văn Thịnh, Phan Thế Đạt *(mã học viên: điền sau)* |
| Giảng viên hướng dẫn | *[điền họ tên]* |

## Nội dung kho

| Thư mục | Nội dung |
|---|---|
| [`1_Bao_cao`](1_Bao_cao) | Tiểu luận (.docx và .pdf): 30 trang nội dung chính (Mở đầu → Tài liệu tham khảo, không tính bìa, mục lục, danh mục, phụ lục); 3 chương; phụ lục A–D |
| [`2_Slide`](2_Slide) | Slide trình bày 30 trang (.pptx để sửa, .pdf để xem nhanh), có ghi chú người nói ở từng slide |
| [`3_Ma_nguon/San_pham_minh_hoa`](3_Ma_nguon/San_pham_minh_hoa) | Mã nguồn: `README.md`, `requirements.txt`, dữ liệu mẫu, mô hình đã huấn luyện, kết quả thực nghiệm, 200 kiểm thử đơn vị |
| [`4_Phan_cong_danh_gia`](4_Phan_cong_danh_gia) | Bảng phân công, kế hoạch và phiếu đánh giá chéo của 3 thành viên (cột % đóng góp để nhóm điền) |

```
Tài liệu nộp lên GitHub/
├── README.md                          ← tệp này
├── 1_Bao_cao/
│   ├── Báo cáo chuyên đề 30 - Xử lý ngôn ngữ tự nhiên tiếng Việt.docx
│   └── Báo cáo chuyên đề 30 - Xử lý ngôn ngữ tự nhiên tiếng Việt.pdf
├── 2_Slide/
│   ├── Slide trình bày - Chuyên đề 30.pptx
│   └── Slide trình bày - Chuyên đề 30.pdf
├── 3_Ma_nguon/
│   └── San_pham_minh_hoa/
│       ├── README.md                  ← mô tả, cài đặt, cách chạy chi tiết
│       ├── requirements.txt           ← phiên bản Python và thư viện
│       ├── app.py                     ← ứng dụng web
│       ├── minh_hoa_1_tach_tu.py      ← chương trình minh họa 1 (Phụ lục A)
│       ├── minh_hoa_2_cam_xuc.py      ← chương trình minh họa 2 (Phụ lục B)
│       ├── ct1_xu_ly_ngon_ngu.py, ct2_phan_tich_cam_xuc.py, ct3_phobert.py
│       ├── ct4_da_linh_vuc.py, ct5_cau_kho.py, ct6_ngu_canh.py   ← các chương trình thực nghiệm
│       ├── chay_ung_dung.bat, chay_thuc_nghiem.bat, chay_phobert.bat
│       ├── vnsa/                      ← gói mã nguồn xử lý (35 module)
│       ├── giao_dien/                 ← giao diện thêm dữ liệu, xem trước câu sinh, huấn luyện
│       ├── data/                      ← dữ liệu mẫu, từ điển, khuôn CSV, 11 bộ dữ liệu gốc
│       ├── models/                    ← mô hình đã huấn luyện
│       ├── results/                   ← kết quả thực nghiệm (JSON, CSV, hình)
│       ├── docs/                      ← ảnh chụp giao diện
│       └── tests/                     ← kiểm thử đơn vị (pytest)
└── 4_Phan_cong_danh_gia/
    ├── Bảng phân công và phiếu đánh giá chéo.docx
    └── Bảng phân công và phiếu đánh giá chéo.pdf
```

## Chạy nhanh sản phẩm minh họa

Cần Python 3.10 trở lên (đã kiểm thử với Python 3.13).

* **Windows:** mở thư mục `3_Ma_nguon/San_pham_minh_hoa`, nháy đúp
  `chay_ung_dung.bat`. Lần đầu tệp này tự tạo môi trường ảo `.venv` và cài
  thư viện (vài phút), sau đó mở ứng dụng tại http://localhost:8501.
* **Dòng lệnh** (Windows, macOS, Linux):

```bash
cd 3_Ma_nguon/San_pham_minh_hoa
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py               # ứng dụng web
python minh_hoa_1_tach_tu.py                 # chương trình minh họa 1 (Phụ lục A)
python minh_hoa_2_cam_xuc.py                 # chương trình minh họa 2 (Phụ lục B)
python ct5_cau_kho.py danh-gia               # đo bốn loại câu khó
python ct6_ngu_canh.py du-doan "Giao nhanh thật, đặt từ hè tới Tết mới có"
pytest -q                          # 200 kiểm thử đơn vị
```

Các lệnh khác (thực nghiệm tách từ, đa lĩnh vực, rà soát nhãn, sinh câu, thêm
dữ liệu và tinh chỉnh, PhoBERT) và cách xử lý sự cố: xem
[`3_Ma_nguon/San_pham_minh_hoa/README.md`](3_Ma_nguon/San_pham_minh_hoa/README.md).

## Đối chiếu yêu cầu nộp bài

| Yêu cầu của đề | Đáp ứng trong kho |
|---|---|
| Tiểu luận 15–30 trang (không tính bìa, mục lục, danh mục, phụ lục), nộp .docx và .pdf | `1_Bao_cao`: 30 trang – Mở đầu 2 tr, Chương 1 7 tr (25,0%), Chương 2 10 tr (35,7%), Chương 3 8 tr (28,6%; tỉ lệ tính trên phần Mở đầu → Kết luận), Kết luận 1 tr, Tài liệu tham khảo 2 tr |
| Tối thiểu 3 chương; Mở đầu, Kết luận, Tài liệu tham khảo (≥ 8, IEEE/APA), Phụ lục | 3 chương; 28 tài liệu tham khảo kiểu IEEE, đều được trích dẫn; Phụ lục A, B (mã nguồn 2 chương trình), C (cài đặt, chạy), D (khai báo dùng AI) |
| Tên chuyên đề, các thành viên, kế hoạch thực hiện; lời cam đoan; mục lục, danh mục | Trang bìa và phần đầu tiểu luận (3 thành viên, bảng phân công, kế hoạch 8 tuần) |
| Slide tối thiểu 20 trang theo cấu trúc gợi ý | `2_Slide`: 30 slide – bìa 1, phân công 1, mục tiêu/nội dung 2, cơ sở lý thuyết 5, kỹ thuật chính 10, demo/thực nghiệm 7, kết luận 2, tài liệu tham khảo 1, hỏi đáp 1 |
| Tối thiểu 2 chương trình minh họa (trong phụ lục) | `minh_hoa_1_tach_tu.py`, `minh_hoa_2_cam_xuc.py` (mã đầy đủ ở Phụ lục A, B); thêm sáu chương trình thực nghiệm `ct1`–`ct6` và ứng dụng web `app.py` |
| Thư mục mã nguồn hoặc kho GitHub có README.md, requirements.txt (phiên bản Python, thư viện), dữ liệu mẫu | `3_Ma_nguon/San_pham_minh_hoa`: `README.md`, `requirements.txt`, `pyproject.toml`; dữ liệu mẫu `data/binh_luan_mau.csv`, `data/vi_du_tach_y.csv`, `data/vi_du_du_lieu_huan_luyen.csv`, `data/vi_du_mot_cau.csv` |
| Bảng phân công và phiếu đánh giá chéo mức đóng góp (Phụ lục 2) | `4_Phan_cong_danh_gia`: bảng phân công, kế hoạch, 3 phiếu đánh giá chéo, bảng tổng hợp % đóng góp, chỗ ký |

## Kết quả chính

| Nội dung | Kết quả |
|---|---|
| Tách từ, UD Vietnamese-VTB (800 câu test) | Thuật toán quy hoạch động cải tiến F1 96,03% (Maximum Matching nghịch 91,35%, underthesea 95,71%, pyvi 97,43%) |
| Phân loại cảm xúc UIT-ViSFD (2.224 bình luận test) | Tách từ cải tiến + hồi quy logistic: accuracy 82,51%, macro-F1 73,07% |
| Đa lĩnh vực (11 nguồn, 220.398 câu) | Macro-F1 trung bình trên test 74,84% (8 nguồn do người gán nhãn: 75,84%); mô hình chỉ học một lĩnh vực: 56,54% |
| Bốn loại câu khó (bộ kiểm tra 285 câu tự soạn, không dùng để học) | Tổng 156 → 275 câu đúng: kể sự việc 42 → 58/60, mỉa mai 15 → 58/60, chê ngầm 28 → 37/40, khen ngầm 10 → 33/35, viết không dấu 36 → 59/60 |
| Câu lạ (bộ 208 câu giữ kín, nhiều cặp cùng lời khen: một câu mỉa mai, một câu khen thật) | Chỉ TF-IDF đúng 145, thêm mạng đọc cả câu đúng 185; đúng cả hai câu của cặp: 13 → 29/37 |
| Soát nhãn kho huấn luyện | Học tự tin (dự đoán chéo 5 phần) gắn cờ 16.640 câu train đáng ngờ; đọc lại 3.613 câu nghi nhất (có AI hỗ trợ); sửa 3.902 nhãn train (1.763 thủ công, 2.139 tự động), danh sách ở `data/sua_nhan.csv` |
| Tinh chỉnh bằng câu người dùng (tệp ví dụ 45 câu, 3 mức × 100 epoch, 62 giây trên CPU) | Câu giữ lại 96,7% → 96,7%; câu tương đương chưa học 91,7% → 96,7%; test 11 nguồn 74,84% → 74,45% |
| Tốc độ | Khoảng 171 ms mỗi bình luận trên CPU 2 nhân (riêng TF-IDF 18 ms) |

## Dữ liệu

Mười một bộ dữ liệu gốc nằm trong `3_Ma_nguon/San_pham_minh_hoa/data/raw`,
mỗi bộ kèm tệp `NGUON_DU_LIEU.txt` ghi nguồn tải, trích dẫn và điều khoản.
Các nhãn sai đã soát được sửa trong tập train khi đọc kho (tệp
`data/sua_nhan.csv`, nhật ký đọc từng câu `data/nhat_ky_soat_nhan.csv`).
Phần lớn chỉ được dùng cho học tập, nghiên cứu (UIT, VLSP, AIVIVN, đánh giá
Tiki, Điện Máy Xanh); NTC-SCV theo giấy phép Apache 2.0, UD Vietnamese-VTB
theo CC BY-SA 4.0. Nếu đặt kho ở chế độ công khai, nên cân nhắc chọn chế độ
riêng tư (Private) và mời giảng viên xem, hoặc chỉ giữ dữ liệu mẫu.

Mạng đọc cả câu (`models/ngu_canh/`) dạy tiếp từ ViSoBERT, giấy phép AGPL v3
trở lên: khi chia sẻ phải giữ nguyên giấy phép và ghi nguồn (N. Nguyen và cộng
sự, EMNLP 2023).

## Đưa thư mục này lên GitHub

Tệp lớn nhất 17,5 MB, cả mã nguồn khoảng 250 MB (dưới giới hạn
100 MB mỗi tệp của GitHub). Giao diện web của GitHub chỉ nhận tối đa 100 tệp
mỗi lần tải lên, nên dùng GitHub Desktop hoặc git:

* **GitHub Desktop:** File → Add local repository → chọn thư mục
  `Tài liệu nộp lên GitHub` → *create a repository* → Commit → Publish
  repository.
* **git:**

```bash
cd "Tài liệu nộp lên GitHub"
git init
git add .
git commit -m "Nộp bài chuyên đề 30"
git branch -M main
git remote add origin https://github.com/<tai-khoan>/<ten-kho>.git
git push -u origin main
```

Tệp `.gitignore` đã loại môi trường ảo `.venv`, bộ nhớ đệm và dữ liệu sinh ra
khi dùng ứng dụng.
