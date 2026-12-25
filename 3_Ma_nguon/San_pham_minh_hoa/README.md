# Xử lý ngôn ngữ tự nhiên tiếng Việt – Phân tích cảm xúc bình luận

Sản phẩm minh họa của **Chuyên đề 30 – Xử lý ngôn ngữ tự nhiên tiếng
Việt**, học phần Kỹ thuật lập trình, lớp Cao học K36, Trường Đại học Sư
phạm Hà Nội. Nhóm thực hiện: **Đinh Thùy Dương, Đoàn Văn Thịnh, Phan Thế
Đạt**.

Ứng dụng web đọc một bình luận tiếng Việt, tách thành từng ý, chỉ ra từ
khóa và kết luận tích cực / trung tính / tiêu cực cho mỗi ý và cho cả
câu. Người dùng có thể **dạy thêm** cho mô hình: gán nhãn từng ý, để
chương trình sinh hàng chục nghìn câu tương đương, xem lại và sửa các câu
đó, rồi **tinh chỉnh (fine-tune) theo epoch 1/100, 2/100, …**.

Mô hình được dạy riêng cho **bốn loại câu khó**: câu kể sự việc, mỉa mai
(“Giao nhanh thật đấy, đặt từ hè tới Tết mới nhận”), khen chê ngầm (“Gọi
món gì cũng bảo hết”) và câu viết không dấu (“giao hang cham qua”). Với
câu lạ chưa từng gặp, một **mạng Transformer đọc cả câu** (dạy tiếp từ
ViSoBERT) nối lời khen với sự việc đi kèm; mạng chạy bằng NumPy nên không
cần PyTorch hay card đồ họa.

| Tệp chạy | Nội dung |
|---|---|
| `ct1_xu_ly_ngon_ngu.py` | Chương trình 1: chuẩn hóa văn bản, tách từ (Maximum Matching, **quy hoạch động do nhóm cải tiến**, underthesea, pyvi), gán nhãn từ loại, nhận dạng thực thể, mô hình ngôn ngữ n-gram |
| `ct2_phan_tich_cam_xuc.py` | Chương trình 2: phân loại cảm xúc bằng TF-IDF + Naive Bayes / hồi quy logistic / SVM trên UIT-ViSFD |
| `ct3_phobert.py` | (Tùy chọn) tinh chỉnh PhoBERT bằng `transformers` |
| `ct4_da_linh_vuc.py` | Chương trình 4: kho 11 nguồn, 8 lĩnh vực; soát nhãn; từ điển từ khóa; so sánh các cấu hình mô hình; tinh chỉnh từ dòng lệnh |
| `ct5_cau_kho.py` | Chương trình 5: khôi phục dấu, véc-tơ từ, sinh câu khó, **học mô hình đang dùng trong ứng dụng**, đo bốn loại câu khó |
| `ct6_ngu_canh.py` | Chương trình 6: mạng đọc cả câu cho lời mỉa mai, khen chê ngầm; xem hai cách đọc một câu, chọn tỉ lệ trộn, đo trên câu lạ, dạy lại mạng |
| `minh_hoa_1_tach_tu.py`, `minh_hoa_2_cam_xuc.py` | Hai chương trình ngắn, đầy đủ, in trong Phụ lục A, B của báo cáo |
| `app.py` | Ứng dụng web Streamlit |

## 1. Cài đặt

Cần **Python ≥ 3.10** (đã kiểm thử với Python 3.13.18). Trên
Windows chỉ cần nháy đúp `chay_ung_dung.bat`: tệp này tự tạo môi trường
ảo `.venv`, cài thư viện trong `requirements.txt` và mở ứng dụng.

Cài thủ công (Windows PowerShell; macOS/Linux thay dòng 2 bằng
`source .venv/bin/activate`):

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Cách chạy

```bash
# Ứng dụng web, mở http://localhost:8501
streamlit run app.py

# Hai chương trình của Phụ lục A, B
python minh_hoa_1_tach_tu.py
python minh_hoa_2_cam_xuc.py

# Chương trình 1
python ct1_xu_ly_ngon_ngu.py demo --text "Sp dùng ok lắm, pin trâuuu 😍"
python ct1_xu_ly_ngon_ngu.py tat-ca

# Chương trình 2
python ct2_phan_tich_cam_xuc.py du-doan "Máy mượt, pin trâu" "Giao hàng quá chậm"
python ct2_phan_tich_cam_xuc.py du-doan-tep data/binh_luan_mau.csv --cot binh_luan
python ct2_phan_tich_cam_xuc.py thuc-nghiem          # 3-5 phút

# Chương trình 4
python ct4_da_linh_vuc.py thong-ke                   # thống kê kho dữ liệu
python ct4_da_linh_vuc.py them-du-lieu data/vi_du_tach_y.csv   # tinh chỉnh, in từng epoch
python ct4_da_linh_vuc.py them-du-lieu data/vi_du_tach_y.csv --sinh-them 100000 --epoch 100 --dung-som 15
python ct4_da_linh_vuc.py thuc-nghiem                # so các cấu hình đa lĩnh vực, 15-30 phút
python ct4_da_linh_vuc.py soat-nhan                  # soát nhãn kho huấn luyện, khoảng 10 phút
python ct4_da_linh_vuc.py so-sanh                    # so mô hình trước và sau khi soát nhãn
python ct4_da_linh_vuc.py ra-soat                    # rà soát nhãn từng ý trên bộ tự soạn
python ct4_da_linh_vuc.py ra-soat-cau-sinh           # rà soát nhãn các câu sinh tự động
python ct4_da_linh_vuc.py mo-rong-mot-cau            # sinh nhiều câu từ một câu rồi đo
python ct4_da_linh_vuc.py tu-khoa                    # gợi ý từ khóa mới cho từ điển

# Chương trình 5: bốn loại câu khó
python ct5_cau_kho.py sinh-cau                       # sinh câu khó từ data/cau_kho_goc.csv
python ct5_cau_kho.py huan-luyen                     # học lại mô hình của ứng dụng, khoảng 15 phút
python ct5_cau_kho.py danh-gia                       # so bản trước và bản sau, khoảng 5 phút
python ct5_cau_kho.py duong-hoc                      # thêm câu gốc thì mô hình khôn lên bao nhiêu

# Chương trình 6: mạng đọc cả câu
python ct6_ngu_canh.py du-doan "Giao nhanh thật, đặt từ hè tới Tết mới có"
python ct6_ngu_canh.py danh-gia                      # đo trên câu lạ, câu khó, 11 nguồn; khoảng 20 phút
python ct6_ngu_canh.py chon                          # chọn lại tỉ lệ trộn trên các tập phát triển
python ct6_ngu_canh.py sinh                          # ghi các câu sinh theo kiểu còn sai ra data/ để xem

# Kiểm thử và kiểm tra PEP 8
pytest -q
pip install ruff
ruff check .
```

Kết quả (JSON, CSV, biểu đồ) ghi vào thư mục `results/`. Muốn dùng
PhoBERT: `pip install -r requirements-phobert.txt` rồi
`python ct3_phobert.py huan-luyen` (nên có GPU, hoặc mở
`phobert_colab.ipynb` trên Google Colab). Muốn dạy lại mạng đọc cả câu:
`pip install -r requirements-visobert.txt` rồi
`python ct6_ngu_canh.py day` (vài giờ trên CPU), sau đó chạy `chon`.

## 3. Dữ liệu mẫu

| Tệp | Nội dung |
|---|---|
| `data/binh_luan_mau.csv` | 20 bình luận để thử phân tích hàng loạt |
| `data/khuon_tach_y.csv` | **Khuôn tách ý** (khuyên dùng): mỗi dòng một ý, các cột `ma_cau`, `cau`, `y_so`, `y`, `nhan_y`, `tu_khoa`, `nhan_cau`, `linh_vuc`; thêm được hai cột `kieu_cau`, `giai_thich` |
| `data/vi_du_tach_y.csv` | Ví dụ theo khuôn tách ý: 45 câu, 111 ý, 25 lĩnh vực |
| `data/khuon_du_lieu_huan_luyen.csv` | Khuôn đơn giản: cột `text`, `label`, `domain` (một nhãn cho cả câu) |
| `data/vi_du_du_lieu_huan_luyen.csv` | Ví dụ theo khuôn đơn giản: 78 câu, 20 lĩnh vực |
| `data/cau_kho_goc.csv` | 9.690 câu, vế câu gốc cho bốn loại câu khó, soạn theo 16 lĩnh vực đời sống |
| `data/cau_kho_sinh.csv` | 160.129 câu khó sinh từ các câu gốc, kèm nhãn, loại câu, lĩnh vực |
| `data/bo_kiem_tra_cau_kho.csv` | Bộ kiểm tra 285 câu khó, soạn trước khi cải tiến, không dùng để học hay chọn tham số |
| `data/bo_phat_trien_cau_kho.csv` | 280 câu khó để chọn ngưỡng trong lúc phát triển |
| `data/cau_goc_ngu_canh.csv` | 9.042 câu gốc, khung câu viết thêm để dạy mạng đọc cả câu, nhiều cặp chỉ khác nhau ở kết cục |
| `data/cau_sinh_kieu_sai.csv` | 39.688 câu sinh thêm theo đúng các kiểu mà các vòng dạy trước còn sai (so số, khen người, “nhờ quán mà…”, “tặng thêm…”, khen quá lời, “nhớ đời”, câu hai vế trái nhau, câu liệt kê), khen và chê gần bằng nhau |
| `data/bo_cau_la_moi.csv` | 208 câu lạ giữ kín, soạn trước vòng dạy cuối, chỉ để đo |
| `data/bo_cau_la_phat_trien.csv`, `data/bo_cau_la_kiem_tra.csv` | 413 câu lạ đã xem lỗi để soạn thêm dữ liệu và chọn tham số, không đem học |

## 4. Dùng ứng dụng

1. **Phân tích một bình luận.** Mỗi nhãn có tỉ lệ = số ý mang nhãn đó /
   tổng số ý; nút **Xem** liệt kê các ý, từ khóa và lý do. Ví dụ “Máy dùng mượt, pin trâu, chụp ảnh đẹp nhưng giao hàng hơi chậm. Nhân viên tư vấn nhiệt tình 👍” có 5 ý, ý “nhưng giao hàng hơi chậm.” là tiêu cực nên
   tiêu cực chiếm 20%, tích cực
   80%. Mỗi ý có ghi kiểu diễn đạt
   (mỉa mai, khen ngầm, chê ngầm, kể sự việc) và phần “Vì sao”; câu viết
   thiếu dấu được khôi phục dấu trước, ứng dụng hiện câu sau khôi phục.
   Bật **Xem chi tiết từng bước xử lý** để thấy chuẩn hóa, tách từ, tách
   ý, từ khóa, xác suất; mỗi ý có bảng so “chỉ xét chữ trong ý” với “đọc
   ý trong cả câu”. Nút **Mạng đọc cả câu** ở thanh bên bật, tắt mạng để
   so hai mô hình.
2. **Phân tích hàng loạt** từ tệp CSV, tải kết quả về.
3. **Thêm dữ liệu huấn luyện** (chi tiết ở mục 5).
4. **Công cụ tiếng Việt**: tách từ, gán nhãn từ loại, tra từ điển từ khóa.
5. **Kết quả thực nghiệm**: bảng và biểu đồ của mục 6.

![Nút Xem ở nhãn Tiêu cực](docs/giao_dien_xem_tieu_cuc.png)

## 5. Thêm dữ liệu và tinh chỉnh mô hình

**① Gán nhãn từng ý cho một câu** – nhập câu, bấm **Tách ý**; chương
trình gợi ý nhãn và từ khóa của từng ý để bạn sửa rồi thêm vào dữ liệu.

**② Hoặc tải tệp CSV theo khuôn** – chương trình tự nhận ra khuôn và báo
dòng sai (nhãn sai, từ khóa không nằm trong ý, câu trùng…).

**③ Dữ liệu đã thêm** – mỗi câu một dòng: **Kiểu câu, Số ý, Ý 1, Nhãn ý
1, Từ khóa 1, Ý 2, …**

* **➕ Thêm câu mới** ngay trên bảng: gõ hoặc dán nhiều câu, mỗi dòng một
  câu, dùng dấu `|` nếu muốn tự tách ý (`Bạn này học rất giỏi | thi lúc nào
  cũng đều được điểm 10 cả`); nhãn, từ khóa do chương trình gợi ý sẵn;
* **Kiểu câu**: khen thật, khen ngầm, mỉa mai, chê thật, chê ngầm, kể sự
  việc, vừa khen vừa chê. Chọn kiểu nào thì câu và các ý mang nhãn của kiểu
  đó; nút ✨ gợi ý kiểu cho mọi câu chưa chọn;
* **ô Từ khóa gõ được cả lời giải thích** (“giỏi vì ý sau được điểm 10 nên
  là khen thật”): chương trình tự nhận từ khóa có trong ý, phần còn lại được
  giữ nguyên;
* bấm đúp vào ô để sửa nội dung, nhãn, kiểu câu, từ khóa (tự lưu ngay), gõ
  `|` trong ô ý để tách thành hai ý;
* 🗑 đầu dòng xóa cả câu, 🗑 sau mỗi ý xóa riêng ý đó, câu và nhãn câu
  được cập nhật theo;
* gõ vào cột ý còn trống để thêm ý (nhãn, từ khóa được gợi ý sẵn); có nút
  hoàn tác, tìm kiếm, lọc theo nhãn.

![Dữ liệu đã thêm](docs/giao_dien_du_lieu_da_them.png)

**👀 Xem trước các câu sẽ sinh** – hiện đúng các câu sẽ đem học với các
cột **Câu, Ý số, Ý, Nhãn ý, Từ khóa, Nhãn câu, Lĩnh vực**. Sửa hoặc xóa
từng câu, từng ý; lọc *Cần xem lại / Đã sửa / Đã xóa* hoặc xem riêng các
câu sinh từ một câu của bạn; câu đã xóa không được học, câu đã sửa được học
theo bản sửa.

![Xem trước câu sinh](docs/giao_dien_xem_truoc_cau_sinh.png)

**④ Bắt đầu huấn luyện** – chọn số câu sinh thêm (tới 200.000) và số
epoch (tới **100**). Màn hình hiện *Mức 1/3 – Epoch 1/100, 2/100, …* cùng
loss, val loss, độ chính xác, biểu đồ và nhật ký từng epoch.

![Màn hình huấn luyện](docs/giao_dien_dang_huan_luyen.png)

Cách học (`vnsa/augment.py`, `vnsa/finetune.py`):

* **Chia theo câu**: 80% để học, 20% giữ lại kiểm tra (ít hơn 5 câu thì
  học hết).
* **Sinh câu tương đương**: thay từ khóa bằng từ cùng họ, cùng chủ đề
  hoặc đổi mức độ (giữ nhãn); từ trái nghĩa, thêm/bỏ phủ định (đổi nhãn);
  bỏ từ khóa (trung tính); đổi cách nói theo 58 nhóm trong
  `data/tu_dong_nghia.csv`; thêm câu mở đầu, kết thúc; viết không dấu;
  ghép ý. Một câu “Thật là một ngày với đầy ác mộng” cho tới
  766.511 câu khác nhau.
* **Câu mỉa mai**: ý chỉ có từ khen mà bạn gán tiêu cực thì không sinh
  riêng (đứng một mình nó vẫn là lời khen); cả lời khen lẫn sự việc đi kèm
  được đặt vào hơn 60 khung câu khác.
* **Câu đã chọn kiểu** (`vnsa/generated.py`): vế trước luôn đi cùng vế sau,
  mỗi vế đổi cách nói rồi ghép vào hàng chục khung câu; câu khen ngầm, chê
  ngầm được giữ cả câu và đặt cạnh nhiều lời khen, lời than khác nhau. Mạng
  học kỹ các câu này nhưng điều học được chỉ áp dụng cho câu gần giống chúng,
  câu khác giữ nguyên.
* **Dạy mạng đọc cả câu** (`vnsa/teach.py`): mạng đọc câu của bạn và một
  phần câu tương đương rồi học lại hai tầng kết luận trong vài giây; câu
  cùng ý mà dùng từ khác cũng đúng theo. Kết quả kiểm tra kém đi thì giữ
  mạng cũ.
* **Giữ đúng nhãn**: chỉ đổi nhãn khi bạn đã ghi từ khóa và phần còn lại
  của ý không còn lời khen/chê (theo từ điển và theo mô hình). Câu theo
  khuôn đơn giản chỉ có nhãn chung nên chỉ sinh câu giữ nguyên nhãn. Từ
  nhiều nghĩa thay theo chủ đề: “giá mềm” → “giá rẻ”, còn “da mềm” thì
  giữ nguyên.
* **Mỗi epoch** duyệt câu của bạn, một lượt câu sinh (tối đa
  20.000) và 20.000 câu ôn lại của kho
  gốc cùng khoảng 6.000 câu khó theo lô 512; tối ưu Adam, tốc độ học
  0,01 giảm dần theo cosin.
* **Chống quên**: câu ôn lại lấy nhãn mềm là xác suất của mô hình đang
  dùng (chưng cất tri thức) và số hạng L2-SP kéo trọng số về mô hình cũ.
* **Học có phản hồi** (ý tưởng học tăng cường): câu còn đoán sai được
  nhân trọng số 1,5 ở epoch sau (tối đa 4 lần).
* **Chống học thuộc (overfitting)**: sau mỗi epoch đo trên câu giữ lại,
  câu tương đương chưa học và dev kho gốc, rồi lấy **epoch tốt nhất** chứ
  không lấy epoch cuối.
* **Ba mức học** được thử lần lượt, chọn mức tốt nhất:

| Mức | Trọng số câu của bạn | Trọng số câu sinh | λ (L2-SP) | Epoch tốt nhất* | Điểm kiểm tra* |
|---|---|---|---|---|---|
| Thận trọng | 3 | 0,05 | 3e-05 | 2 | 85,6% |
| Cân bằng | 5 | 0,15 | 1e-05 | 10 | 85,7% |
| Mạnh | 5 | 0,20 | 3e-06 | 16 | 85,8% |

  (*) trên tệp `data/vi_du_tach_y.csv`. Điểm kiểm tra = ½ × (câu giữ lại
  và câu tương đương chưa học) + ½ × dev kho gốc.
* **Chỉ thay mô hình khi mô hình mới tốt hơn** và cả dev kho gốc lẫn 693
  câu khó, câu lạ do nhóm soạn không giảm quá 0,5 điểm, câu giữ lại không
  giảm quá 2 điểm (ít câu thì quá một nhãn). Mô hình cũ được sao lưu và khôi
  phục được ở mục ⑤. Câu đã học vào kho “đã học” để lần sau ôn lại.

Kết quả với tệp ví dụ (45 câu, sinh thêm
15.172 câu, 62 giây trên máy 2 nhân
CPU), mức “Mạnh”, epoch 16/100:

| Đo trên | Trước | Sau |
|---|---|---|
| Câu của bạn giữ lại, không học | 96,7% | 96,7% |
| Câu tương đương chưa học | 91,7% | 96,7% |
| Dev kho gốc (kiến thức cũ) | 74,97% | 74,86% |
| Test kho gốc, 11 nguồn | 74,84% | 74,45% |
| Vế câu kiểm tra tự soạn | 70/70 | 70/70 |

Chỉ từ **một câu** (`mo-rong-mot-cau`), câu tương đương chưa học đúng
96,3% → 98,0% / 95,7% → 97,3% / 95,7% → 98,3%
khi sinh 20.000 / 100.000 / 200.000 câu.

![Kết quả tinh chỉnh](docs/giao_dien_huan_luyen_xong.png)

## 6. Kết quả thực nghiệm

Môi trường: Ubuntu 24.04, 2 nhân CPU 2,1 GHz, RAM 7,8 GB, Python
3.13.18, không GPU; `random_state = 42`.

**Tách từ** trên tập test UD Vietnamese-VTB (800 câu, 11.692 từ), %:

| Phương pháp | P | R | F1 |
|---|---|---|---|
| Âm tiết (không tách) | 69,37 | 82,22 | 75,25 |
| Maximum Matching (thuận) | 92,78 | 88,77 | 90,73 |
| Maximum Matching (nghịch) | 93,42 | 89,38 | 91,35 |
| **Quy hoạch động (nhóm cải tiến)** | 96,72 | 95,36 | 96,03 |
| underthesea (CRF) | 95,94 | 95,48 | 95,71 |
| pyvi (CRF) | 97,08 | 97,78 | 97,43 |

**Cảm xúc, một lĩnh vực** (UIT-ViSFD, 2.224 bình luận test): cấu hình tốt
nhất *QHĐ (cải tiến) + hồi quy logistic*
đạt accuracy 82,51%, macro-F1
73,07%.

**Cảm xúc, đa lĩnh vực** (220.398 câu; train
165.920, dev 25.186, test
29.292), macro-F1 trung bình các nguồn, %:

| Cấu hình | Dev | Test | Test 8 nguồn người gán | Câu kiểm tra | Vế kiểm tra | Câu khó |
|---|---|---|---|---|---|---|
| Chỉ học UIT-ViSFD (một lĩnh vực) | 57,05 | 56,54 | 55,96 | 32/58 | 32/70 | 151/285 |
| Đa lĩnh vực, một cấp | 70,33 | 70,80 | 70,18 | 50/58 | 46/70 | 163/285 |
| Hai cấp (thêm mô hình vế câu) | 70,36 | 70,74 | 70,20 | 53/58 | 51/70 | 165/285 |
| Hai cấp + ngưỡng trung tính | 70,83 | 70,96 | 70,79 | 54/58 | 57/70 | 172/285 |
| Chỉ dùng từ khóa (không học máy) | 55,36 | 53,65 | 54,10 | – | – | – |
| + đặc trưng từ khóa | 71,46 | 71,17 | 70,94 | 55/58 | 63/70 | 183/285 |
| + luật từ khóa cho từng ý | 71,50 | 71,20 | 70,89 | 55/58 | 63/70 | 183/285 |
| + kết hợp tỉ lệ các ý | 71,60 | 71,16 | 71,25 | 55/58 | 63/70 | 185/285 |
| **+ véc-tơ từ, câu khó (bản cuối, `ct5`)** | **71,12** | **71,42** | **71,09** | 54/58 | 68/70 | **244/285** |

Tham số của mô hình TF-IDF, chọn trên dev: C = 64, ngưỡng trung tính
60%, hệ số kết hợp các ý 0,3. Bảng
từng nguồn: `results/ct4_da_linh_vuc.json`, `results/ct4_bang_ket_qua.csv`.

**Bốn loại câu khó** – bộ kiểm tra 285 câu
(`data/bo_kiem_tra_cau_kho.csv`), số câu đoán đúng:

| Loại câu | Trước cải tiến | Sau cải tiến |
|---|---|---|
| Kể sự việc | 42/60 | 51/60 |
| Mỉa mai | 15/60 | 43/60 |
| Chê ngầm | 28/40 | 33/40 |
| Khen ngầm | 10/35 | 29/35 |
| Viết không dấu | 36/60 | 58/60 |
| Đối chứng (khen thật, viết giống mỉa mai) | 25/30 | 30/30 |
| **Tổng** | 156/285 | 244/285 |

* **Khôi phục dấu** (`vnsa/accents.py`): mô hình ba âm tiết + Viterbi,
  đúng 94,0% âm tiết trên bình luận đã bỏ dấu. Phân loại 3.000 bình
  luận bỏ dấu đúng 65,1% nếu để nguyên, 85,1% khi có khôi phục.
* **Câu khó sinh theo cặp tương phản** (`vnsa/hard_cases.py`): cùng lời
  khen, cùng khung câu, ghép với sự việc xấu → tiêu cực, với sự việc tốt
  → tích cực, để mô hình không học vẹt theo khung câu. Câu trùng cụm năm
  âm tiết với bộ kiểm tra bị loại.
* **Véc-tơ từ** (`vnsa/embeddings.py`, `vnsa/smoothed.py`): trọng số của
  mỗi từ gồm phần riêng và phần dùng chung tính từ véc-tơ word2vec.
* **Luật nhận ra mỉa mai** (`vnsa/irony.py`): ý khen đứng cạnh ý chê, không
  nối bằng “nhưng”, và mô hình đọc cả câu nghiêng về chê.
* **Khung câu kể chờ lâu** (`vnsa/timing.py`): “từ … tới … mới nhận”, “đặt …
  mà … vẫn chưa có” được tính như một lời chê dù không có chữ “chậm”.
* Trên bình luận thật của tập test: câu khen không có từ khóa đúng
  42,2% → 55,6%, câu chê không có từ khóa
  70,5% → 72,5%.

**Câu lạ và mạng đọc cả câu** (`vnsa/context.py`) – 208 câu lạ giữ
kín, chỉ để đo, hơn một nửa là cặp cùng một lời khen nhưng một câu mỉa
mai, một câu khen thật; số câu đúng:

| Loại câu | Chỉ TF-IDF | Chỉ mạng đọc cả câu | Trộn (đang dùng) |
|---|---|---|---|
| Mỉa mai | 31/49 | 39/49 | 42/49 |
| Khen thật | 28/47 | 40/47 | 41/47 |
| Khen ngầm | 23/36 | 33/36 | 32/36 |
| Chê ngầm | 33/36 | 30/36 | 32/36 |
| Kể sự việc | 22/24 | 23/24 | 23/24 |
| Hai vế trái nhau | 8/16 | 16/16 | 15/16 |
| **Tổng** | 145/208 | 181/208 | 185/208 |
| Cặp cùng lời khen, đúng cả hai câu | 13/37 | 27/37 | 29/37 |

Các phép đo khác:

| Đo trên | Chỉ TF-IDF | Chỉ mạng đọc cả câu | Trộn (đang dùng) |
|---|---|---|---|
| Bộ câu khó (đúng trên 285) | 244 | 275 | 275 |
| Macro-F1 trung bình 11 nguồn, % | 71,42 | 72,94 | 74,84 |
| Macro-F1, 8 nguồn người gán nhãn, % | 71,09 | 73,81 | 75,84 |
| Tỉ lệ đúng trên 11 nguồn, % | 85,35 | 87,31 | 88,88 |
| Nhãn từng ý, 5.700 ý của UIT-ViSD4SA, % | 84,54 | 91,11 | 90,93 |
| Từng ý, riêng bình luận vừa khen vừa chê, % | 82,50 | 87,63 | 88,59 |

* Mạng gồm 12 lớp Transformer lấy từ ViSoBERT, thêm hai tầng kết luận:
  nhãn cả câu và nhãn từng ý **khi đọc trong cả câu**. Dạy tiếp bằng
  khoảng 475.000 lượt câu: câu khó, đoạn nhiều câu, lời khen ghép với sự
  việc thật cắt từ bình luận có nhãn, bình luận thật.
* **Tránh học thuộc (overfitting)**: cứ 250 bước lại đo trên câu chưa học
  và lấy mốc tốt nhất, không lấy bước cuối. Sau mỗi vòng dạy, các câu sai
  trên bộ phát triển được gom theo kiểu để soạn dữ liệu cho vòng sau; bộ
  giữ kín thì soạn trước vòng cuối, chốt mô hình xong mới đo. Trên bộ này, bản
  của vòng dạy hai đúng 183, bản cuối đúng 185 trên 208 câu; kết quả
  trên bình luận thật cũng tăng so với chỉ dùng TF-IDF. Vòng cuối chỉ nhích
  thêm vài câu: muốn hơn nữa cần mạng lớn hơn chứ không chỉ thêm dữ liệu.
* Xác suất cuối = 0,4 × TF-IDF + 0,6 × mạng; ngưỡng trung tính
  45%, hệ số tỉ lệ ý 0,15, chọn trên các tập phát triển.
* Trọng số lưu 8 bit trong `models/ngu_canh/` (khoảng 90 MB, chia tệp nhỏ
  hơn 25 MB để tải lên GitHub bằng trình duyệt). Thiếu thư mục này thì
  chương trình tự chạy bằng TF-IDF như cũ.
* Thời gian mỗi bình luận trên máy 2 nhân CPU: 171 mili giây (riêng
  TF-IDF 18 mili giây); phân tích cả tệp 72 mili giây mỗi câu.

![Thẻ Câu lạ](docs/giao_dien_cau_la.png)

Thẻ *Kết quả thực nghiệm → Câu khó* của ứng dụng cho xem, lọc, tìm toàn bộ
câu khó đã sinh:

![Thẻ Câu khó](docs/giao_dien_cau_kho.png)

Câu gốc, bộ phát triển và bộ kiểm tra câu khó đều do nhóm soạn với sự hỗ
trợ của công cụ AI nên dễ hơn bình luận thật; mỉa mai vẫn là loại khó nhất.

## 7. Soát nhãn dữ liệu

Kho gốc có nhiều nhãn sai, nhất là nhãn suy từ số sao (khen mà chấm 1
sao, chê mà chấm 5 sao). Kho được soát nhãn bằng *học tự tin*
(confident learning) rồi đọc lại từng câu bị nghi nhất (có hỗ trợ của công
cụ AI):

* 16.640 / 165.920 câu train bị nghi;
  đọc lại **3.613 câu** (`data/nhat_ky_soat_nhan.csv`);
* sửa **3.902 nhãn**: 1.763 thủ công,
  2.139 tự động ở ba nguồn nhãn yếu với loại lỗi mà
  mẫu đã đọc cho thấy gần như luôn sai (kiểm tra lại 85
  câu sửa tự động: 79 câu đúng). Danh sách kèm lý
  do: `data/sua_nhan.csv`. Dev và test giữ nguyên nhãn gốc;
* đọc lại 103 câu test mà mô hình trước và sau khi soát nhãn kết
  luận khác nhau: mô hình sau đúng **50**, mô hình trước đúng
  31 (`data/kiem_tra_cau_bat_dong.csv`); trên nhãn gốc của
  test hai mô hình gần ngang nhau (71,04% và
  71,39%).

Rà soát khác: bộ tự soạn 168 câu, 273 ý
(`data/bo_ra_soat_nhan.csv`) mô hình đúng 255 ý
(93,4%); câu sinh tự động có từ
khóa khớp nhãn 99,85% trở lên
(`results/ct4_ra_soat_cau_sinh.json`).

## 8. Cấu trúc thư mục

```
San_pham_minh_hoa/
├── app.py                    # ứng dụng web
├── ct1_ … ct6_*.py           # sáu chương trình dòng lệnh
├── minh_hoa_1_*.py, minh_hoa_2_*.py   # hai chương trình của Phụ lục A, B
├── giao_dien/                # giao diện thẻ “Thêm dữ liệu huấn luyện”
│   ├── du_lieu.py            #   gán nhãn, tải CSV, bảng Ý 1, Ý 2… sửa/xóa
│   ├── cau_sinh.py           #   xem trước, sửa, xóa câu sinh
│   ├── huan_luyen.py         #   huấn luyện nền, màn hình 1/100, 2/100…
│   └── chung.py              #   hàm dùng chung
├── vnsa/                     # gói xử lý
│   ├── preprocessing.py      #   chuẩn hóa Unicode, dấu thanh, emoji, teencode
│   ├── segmentation.py       #   tách từ (có thuật toán quy hoạch động)
│   ├── lm.py, accents.py     #   mô hình n-gram; khôi phục dấu (Viterbi)
│   ├── tagging.py            #   gán nhãn từ loại, thực thể
│   ├── data.py, corpus.py    #   đọc dữ liệu, kho 11 nguồn
│   ├── label_audit.py        #   soát nhãn
│   ├── classical.py          #   TF-IDF + học máy, mô hình hai cấp
│   ├── embeddings.py, smoothed.py  # véc-tơ từ, làm trơn trọng số
│   ├── keywords.py, clauses.py   # từ khóa, tách ý, luật kết luận
│   ├── irony.py, timing.py   #   nhận ra mỉa mai; khung câu kể chờ lâu
│   ├── hard_cases.py         #   sinh câu khó theo cặp tương phản
│   ├── pieces.py, context.py #   mạng Transformer đọc cả câu, chạy bằng NumPy
│   ├── patterns.py           #   sinh câu theo kiểu còn sai (so số, nhờ mà, tặng thêm…)
│   ├── context_data.py, context_train.py  # dữ liệu và mã dạy mạng (PyTorch)
│   ├── teach.py              #   dạy tầng kết luận của mạng bằng câu người dùng
│   ├── training.py           #   huấn luyện, dữ liệu người dùng
│   ├── annotations.py        #   khuôn tách ý, sửa/xóa từng ý
│   ├── augment.py, generated.py  # sinh câu; câu sinh đã sửa, đã xóa
│   ├── finetune.py           #   tinh chỉnh theo epoch
│   ├── linear.py, features.py, evalset.py, replay.py  # tối ưu, đặc trưng, đo, ôn lại
│   └── phobert.py, evaluation.py, viz.py, config.py
├── data/                     # dữ liệu, từ điển, khuôn, nhật ký soát nhãn
│   ├── raw/<nguồn>/          #   11 bộ dữ liệu + UD-VTB, kèm NGUON_DU_LIEU.txt
│   ├── tu_dien_cam_xuc.csv   #   từ điển 2.321 mục (884 tích cực, 1.239 tiêu cực)
│   └── nguoi_dung/           #   (tạo khi dùng) dữ liệu bạn thêm
├── models/                   # mô hình đang dùng, mô hình so sánh, bản sao lưu,
│                             #   khoi_phuc_dau.joblib, vec_to_tu.npz
│   └── ngu_canh/             #   trọng số 8 bit của mạng đọc cả câu
├── results/, docs/           # kết quả thực nghiệm, ảnh giao diện
├── tests/                    # 200 kiểm thử (pytest)
├── requirements.txt, requirements-phobert.txt, requirements-visobert.txt
└── chay_ung_dung.bat, chay_thuc_nghiem.bat, chay_phobert.bat
```

## 9. Nguồn dữ liệu và giấy phép

Các bộ dữ liệu chỉ dùng cho học tập, nghiên cứu; nguồn tải, trích dẫn, cách
quy đổi nhãn nằm trong `data/raw/<nguồn>/NGUON_DU_LIEU.txt`.

* **UIT-ViSFD** (L. L. Phan và cộng sự, KSEM 2021), **UIT-ViSD4SA** (K. N.
  T. Thanh và cộng sự, PACLIC 2021): bình luận điện thoại.
* **SA-VLSP2016**, **VLSP 2018 ABSA** khách sạn, nhà hàng (N. T. M. Huyen
  và cộng sự, JCC 2018); **UIT-VSFC** (K. V. Nguyen và cộng sự, KSE 2018);
  **UIT-VSMEC** (V. A. Ho và cộng sự, PACLING 2019); **AIVIVN 2019**.
* **NTC-SCV** (Foody), **Tiki**, **Điện Máy Xanh**: nhãn yếu suy từ điểm
  hoặc số sao, được giảm trọng số khi huấn luyện.
* **UD Vietnamese-VTB** (CC BY-SA 4.0); từ điển Viet74K nạp từ
  underthesea.
* Mô hình khôi phục dấu và véc-tơ từ học trên tin tức **VNTC** (V. C. D.
  Hoang và cộng sự, RIVF 2007), phụ đề bài nói tiếng Việt của **IWSLT 2015**
  (TED) và phần train của kho bình luận; hai kho văn bản này không kèm theo
  vì chỉ dùng để học, mô hình học được nằm trong `models/`.
* Mạng trong `models/ngu_canh/` dạy tiếp từ **ViSoBERT** (N. Nguyen và cộng
  sự, EMNLP 2023; giấy phép AGPL v3 trở lên) qua bản đọc thêm 14 GB bình
  luận `5CD-AI/visobert-14gb-corpus`. Trọng số này theo giấy phép của
  ViSoBERT: dùng cho học tập, nghiên cứu, ghi nguồn khi dùng lại.

## 10. Giới hạn và xử lý sự cố

* Lời mỉa kín đáo, nghe như khen thật, còn hay sai; hãy gán nhãn thêm các
  câu như vậy trong thẻ *Thêm dữ liệu huấn luyện*.
* Mạng đọc cả câu không chỉ ra được vì sao nó kết luận; phần “Vì sao” dựa
  vào từ khóa và vào chỗ khác nhau giữa hai cách đọc.
* Câu sinh tự động đôi khi chưa tự nhiên; hãy xem trước và xóa câu không
  ưng.
* Không nạp được mô hình do khác phiên bản scikit-learn: chạy lại
  `ct2_phan_tich_cam_xuc.py thuc-nghiem`, `ct5_cau_kho.py huan-luyen` rồi
  `ct6_ngu_canh.py chon` (`chay_ung_dung.bat` tự làm việc này).
* Muốn quay lại mô hình cũ: thẻ *Thêm dữ liệu huấn luyện*, mục ⑤.
* Lỗi hiển thị tiếng Việt trong cửa sổ lệnh Windows: chạy `chcp 65001`
  hoặc đặt `PYTHONUTF8=1` (các tệp `.bat` đã đặt sẵn).
