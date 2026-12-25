"""Sinh thêm dữ liệu huấn luyện từ các câu người dùng gán nhãn theo ý.

Mỗi ý người dùng gán có nhãn và các từ khóa quan trọng. Từ một ý, mô
đun dựng các "chỗ thay được" rồi tổ hợp chúng để sinh rất nhiều câu
tương đương (hàng nghìn đến hàng trăm nghìn câu từ vài câu), nhãn của
câu mới biết chắc nên không cần gán lại:

* chỗ từ khóa (kể cả từ nhấn mạnh/giảm nhẹ và từ phủ định đứng trước):
  - ``dong_nghia``  từ cùng sắc thái, cùng họ nghĩa: "pin trâu" ->
    "pin bền" (giữ nhãn);
  - ``muc_do``      đổi mức: "pin rất trâu", "giao hàng hơi chậm lắm"
    (giữ nhãn);
  - ``trai_nghia``  từ trái nghĩa (dữ liệu phản thực tế, Kaushik và
    cộng sự, 2020): "pin trâu" -> "pin yếu" (đổi nhãn) - mô hình học
    rằng chính từ khóa, không phải khung câu, quyết định sắc thái;
  - ``phu_dinh``    thêm hoặc bỏ phủ định: "pin trâu" -> "pin không
    trâu", "không ngon" -> "ngon" (đổi nhãn);
* chỗ diễn đạt (``dien_dat``): cụm không mang sắc thái thay bằng cách
  nói tương đương trong ``data/tu_dong_nghia.csv``: "thật là" ->
  "đúng là", "điện thoại" -> "máy" (giữ nhãn);
* khung câu (``ngu_canh``): thêm câu mở đầu/kết thúc ("Nói chung là
  ... nha");
* ``khong_dau``: viết không dấu như nhiều bình luận thật (giữ nhãn);
* ``bo_tu_khoa``: bỏ hẳn từ khóa (và từ hư đi kèm) -> trung tính;
* ``ghep_y``: ghép các ý cùng nhãn của nhiều câu (mẫu cấp cả câu);
* ``mia_mai``: lời khen mỉa mai cùng sự việc đi kèm, đặt vào khung câu
  khác (``generated.irony_samples``); không bao giờ sinh riêng lời khen.

Mỗi câu sinh ra là một tổ hợp ngẫu nhiên (lấy mẫu không lặp) của các
chỗ trên; tỉ lệ giữ nhãn / đổi nhãn / trung tính cố định để khung câu
không mang tín hiệu nhãn. Câu được bỏ trùng và không lấy từ phần dữ liệu
giữ lại để kiểm tra (tránh rò rỉ khi đo).

Thay trọn từ, không cắt đôi từ ghép: từ khóa "xấu" nằm trong "xấu tính"
thì cả từ ghép là một chỗ thay (ranh giới từ lấy từ bộ tách từ quy hoạch
động); mọi từ cùng sắc thái khác trong ý (theo từ điển) cũng là chỗ thay
nên khi đổi nhãn thì đổi hết. Chỉ sinh câu trung tính khi bỏ từ khóa mà
câu còn trọn vẹn (từ khóa đứng cuối ý).

Giữ đúng nhãn (rà soát bằng ``audit_labels``): chỉ thay từ cùng họ /
trái nghĩa khi chắc về nghĩa - lõi từ khóa có trong danh sách họ, sắc
thái của lõi khớp nhãn ý, không có phủ định đứng xa ("chưa thấy lỗi
gì"), từ thay không trái với từ điển ("hút lâu"); từ có sắc thái do ngữ
cảnh ("trà sữa hơi ngọt" là chê) giữ nguyên; không đổi nhãn khi ngoài
từ khóa còn từ khen/chê cùng phía ("chỉ tiếc là ... bị", theo từ điển
hoặc theo mô hình đang dùng) hay sau "hay, thường, bị"; emoji khen/chê
bị bỏ khi đổi nhãn. Từ nhiều nghĩa chỉ được thay theo họ có chủ đề đi
kèm ("giá mềm" -> "giá rẻ", còn "da mềm" thì giữ). Câu chỉ có nhãn chung
(khuôn đơn giản, không ghi từ khóa) không biết chắc từ nào quyết định
nhãn nên chỉ sinh câu giữ nguyên nhãn.
"""

from __future__ import annotations

import csv
import io
import math
import random
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable, Iterator, Sequence

import numpy as np

from .clauses import strip_marker
from .config import DATA_DIR
from .data import load_vtb
from .keywords import (
    BOOSTERS,
    DAMPENERS,
    EMOJI_NAMES,
    NEGATORS,
    Lexicon,
    load_lexicon,
    locate,
    locate_hit,
    phrase_words,
)
from .preprocessing import NEG_TOKEN, POS_TOKEN, emoji_pattern
from .segmentation import get_segmenter, load_viet74k

THESAURUS_PATH = DATA_DIR / "tu_dong_nghia.csv"
FLIP = {"positive": "negative", "negative": "positive"}
METHOD_NAMES = {
    "goc": "Câu gốc của bạn",
    "dong_nghia": "Thay từ khóa cùng sắc thái",
    "trai_nghia": "Thay từ khóa trái nghĩa (đổi nhãn)",
    "phu_dinh": "Thêm/bỏ phủ định (đổi nhãn)",
    "muc_do": "Thêm từ tăng/giảm mức",
    "bo_tu_khoa": "Bỏ từ khóa (thành trung tính)",
    "dien_dat": "Diễn đạt lại bằng từ đồng nghĩa",
    "ngu_canh": "Đặt vào ngữ cảnh khác",
    "khong_dau": "Viết không dấu",
    "ghep_y": "Ghép các ý cùng nhãn",
    "mia_mai": "Đặt lại lời mỉa mai vào khung câu khác",
    "hai_ve": "Giữ trọn ngữ cảnh cả câu, đổi cách nói",
    "da_sua": "Câu sinh bạn đã sửa",
}
# Trọng số tương đối: mẫu đổi nhãn, bỏ từ khóa, không dấu ít tự nhiên
# hơn câu người dùng viết.
METHOD_WEIGHT = {
    "dong_nghia": 1.0,
    "trai_nghia": 0.8,
    "phu_dinh": 0.8,
    "muc_do": 1.0,
    "bo_tu_khoa": 0.5,
    "dien_dat": 1.0,
    "ngu_canh": 1.0,
    "khong_dau": 0.5,
    "ghep_y": 1.0,
    "mia_mai": 1.0,
    "hai_ve": 1.0,
}
# Tỉ lệ ba kiểu câu sinh: giữ nhãn, đổi nhãn (trái nghĩa / phủ định),
# trung tính (bỏ từ khóa).
MODE_SHARE = {"keep": 0.55, "flip": 0.35, "neutral": 0.10}
ACCENT_SHARE = 0.1  # tỉ lệ câu viết không dấu
# Xác suất giữ bản gốc ở chỗ từ khóa, chỗ diễn đạt, đầu câu, cuối câu
KEEP_KEYWORD, KEEP_TEXT, NO_PREFIX, NO_SUFFIX = 0.3, 0.5, 0.4, 0.5
NO_PREFIX_NEUTRAL = 0.15  # câu trung tính hầu như luôn có khung
# Bỏ từ khóa mà mô hình vẫn chắc chắn tới mức này rằng phần còn lại mang
# nhãn cũ thì không sinh câu đổi nhãn (còn từ khen/chê chưa được ghi)
STILL_POLAR = 0.85
MAX_ORDERED = 2_000_000  # tới chừng này tổ hợp thì xếp thứ tự cả
PREFIXES = (
    "Nói chung là ",
    "Mình thấy ",
    "Theo mình thì ",
    "Công nhận ",
    "Phải nói là ",
    "Nhìn chung ",
    "Thật lòng mà nói ",
    "Cá nhân mình thấy ",
    "Nói thật là ",
    "Thú thật là ",
    "Phải công nhận là ",
    "Tóm lại là ",
    "Thật sự thì ",
    "Nói thẳng ra là ",
    "Thật ra ",
    "Kể ra thì ",
    "Đánh giá chung là ",
    "Mình phải nói là ",
    "Theo cảm nhận của mình thì ",
    "Nói chung thì ",
    "Thì ",
    "Mà ",
    "Còn ",
    "Riêng mình thì thấy ",
)
SUFFIXES = (
    " nha",
    " nhé",
    " luôn",
    " á",
    " mọi người ạ",
    " đó",
    " thật",
    " thật sự",
    " đấy",
    " ấy",
    " vậy đó",
    " nha mọi người",
    " các bạn ạ",
    " thật đấy",
    " nữa",
    " ạ",
)
# Khung của câu trung tính sinh ra bằng cách bỏ từ khóa: phần còn lại
# chỉ là một chủ đề ("món nướng") nên dùng khung hỏi, nhắc tới chủ đề.
NEUTRAL_PREFIXES = (
    "Cho mình hỏi về ",
    "Mình muốn hỏi về ",
    "Mình đang nói về ",
    "Mình đang tìm hiểu về ",
    "Bài này nói về ",
    "Có ai biết về ",
    "Mọi người cho mình hỏi về ",
    "Mình nhắc tới ",
)
NEUTRAL_SUFFIXES = (
    " ạ",
    " nhé",
    " nha",
    " với ạ",
    " mọi người ạ",
    " các bạn ạ",
)
JOINERS = (", ", " và ", ", lại còn ", ". ", ", ngoài ra ")
# Họ từ khóa để thay thế cho tự nhiên: (tích cực, tiêu cực). Từ khóa
# thuộc họ nào thì thay bằng từ cùng họ; không thuộc họ nào thì dùng họ
# theo nhóm nghĩa trong từ điển, cuối cùng là họ "chung".
FAMILIES = {
    "chung": (
        "tốt, ổn, tuyệt vời, tuyệt, xuất sắc, hay",
        "tệ, kém, dở, chán, tồi, nhạt",
    ),
    "tốc độ": (
        "nhanh, nhanh chóng, nhanh gọn, mau, kịp thời",
        "chậm, lâu, chậm chạp, trễ, ì ạch",
    ),
    "phục vụ": (
        "nhiệt tình, chu đáo, tận tình, thân thiện, lịch sự, ân cần, "
        "tận tâm, niềm nở, vui vẻ",
        "thờ ơ, cáu gắt, thô lỗ, hời hợt, khó chịu, chảnh, lơ là, cọc "
        "cằn",
    ),
    "chất lượng": (
        "bền, chắc chắn, xịn, chất lượng, chắc tay, cứng cáp",
        "kém, dỏm, mau hỏng, kém chất lượng, ọp ẹp, lỗi",
    ),
    "hiệu năng": (
        "mượt, mượt mà, nhạy, trơn tru, ổn định, nhanh",
        "lag, giật, đơ, chậm, treo, giật lag",
    ),
    "ngoại hình": (
        "đẹp, xinh, sang trọng, tinh tế, bắt mắt, dễ thương",
        "xấu, thô, kém sang, xấu xí, rẻ tiền",
    ),
    "ẩm thực": (
        "ngon, đậm đà, vừa miệng, thơm ngon, hấp dẫn, tươi",
        "dở, nhạt, mặn chát, nguội, khó ăn, ôi thiu",
    ),
    "giá cả": (
        "rẻ, hợp lý, phải chăng, hời, mềm, đáng tiền",
        "đắt, chát, mắc, cắt cổ, đắt đỏ",
    ),
    "mùi": (
        "thơm, thơm tho, dễ chịu",
        "hôi, hôi hám, khó chịu, ẩm mốc, nồng nặc",
    ),
    "không gian": (
        "sạch sẽ, rộng rãi, thoáng mát, yên tĩnh, ấm cúng, sạch",
        "bẩn, chật chội, ồn ào, ẩm mốc, hôi, bừa bộn",
    ),
    "học tập": (
        "dễ hiểu, hay, thú vị, bổ ích, sinh động, dễ tiếp thu",
        "khó hiểu, nhàm chán, lan man, dài dòng, khô khan",
    ),
    "sức mạnh": (
        "khỏe, mạnh, mạnh mẽ, bền",
        "yếu, kém, yếu ớt",
    ),
    "pin": (
        "trâu, bền, khỏe, lâu, dai",
        "yếu, nhanh hết, tụt nhanh, hao, kém",
    ),
    "hình ảnh": (
        "sắc nét, rõ nét, sáng rõ, rõ, rõ ràng, trong trẻo",
        "mờ, nhòe, mờ nhòe, nhiễu, tối, kém nét",
    ),
    "âm thanh": (
        "to rõ, rõ, trong, ấm, to",
        "rè, nhỏ, đục, ồn, rè rè",
    ),
    "cảm xúc": (
        "vui, hạnh phúc, thích, sướng, hào hứng, phấn khởi",
        "buồn, chán, bực, khó chịu, thất vọng, bực mình",
    ),
    "tâm trạng": (
        "vui vẻ, hạnh phúc, phấn khởi, thư thái, nhẹ nhõm, hào hứng, "
        "sung sướng",
        "chán nản, mệt mỏi, căng thẳng, bực bội, lo lắng, buồn bã, "
        "kiệt sức",
    ),
    # danh từ chỉ trải nghiệm: "một ngày đầy ác mộng / đầy niềm vui"
    "trải nghiệm": (
        "niềm vui, điều tuyệt vời, may mắn, hạnh phúc, bất ngờ thú vị, "
        "kỷ niệm đẹp, tiếng cười",
        "ác mộng, thảm họa, rắc rối, xui xẻo, cực hình, bi kịch, nỗi "
        "buồn, chuyện tồi tệ",
    ),
    "nóng bức": (
        "mát mẻ, dễ chịu, thoáng mát",
        "nóng nực, oi bức, ngột ngạt, nóng bức, bí bách",
    ),
    "thời tiết": (
        "trong lành, dễ chịu, mát mẻ, đẹp trời, thoáng đãng",
        "u ám, ảm đạm, lạnh lẽo, âm u",
    ),
    "phong cảnh": (
        "đẹp, tuyệt đẹp, thơ mộng, nên thơ, hùng vĩ",
        "xấu, ảm đạm, tẻ nhạt, chán",
    ),
    "vẻ người": (
        "đẹp, xinh, dễ thương, đáng yêu, xinh xắn",
        "xấu, xấu xí, khó ưa",
    ),
    # nói về con người: "cô ấy rất xấu tính / tốt tính"
    "tính cách": (
        "tốt tính, hiền lành, tử tế, tốt bụng, dễ mến, hòa đồng, chân "
        "thành, đáng mến, lương thiện",
        "xấu tính, xấu nết, bẩn tính, ích kỷ, khó ưa, giả tạo, độc ác, "
        "xấu xa, đáng ghét",
    ),
    # sắc thái của tâm trạng, bầu không khí: "sự đen tối / tươi sáng"
    "không khí": (
        "tươi sáng, trong sáng, ấm áp, bình yên, tốt đẹp",
        "đen tối, tăm tối, u tối, tối tăm, tồi tệ",
    ),
    "phim ảnh": (
        "hay, cuốn, hấp dẫn, lôi cuốn, cảm động, gay cấn, ý nghĩa",
        "dở, nhàm chán, lê thê, nhạt nhẽo, sượng, khó hiểu, dài dòng",
    ),
    "đẹp xấu": ("đẹp", "xấu"),
}
# Chủ đề của mỗi họ: từ khóa nằm trong nhiều họ ("yếu": pin, sức mạnh)
# thì chọn họ có chủ đề xuất hiện cạnh từ khóa.
TOPICS = {
    "phục vụ": "nhân viên|nv|phục vụ|thái độ|tư vấn|chăm sóc|shop|"
    "shipper|tài xế|bác tài|cô|thầy|giáo viên|giảng viên|bác sĩ|"
    "bác sỹ|y tá|điều dưỡng|hướng dẫn|chủ|lễ tân|tiếp viên|cán bộ|"
    "người|bạn|anh|chị|em|sếp|đồng nghiệp|môi trường|cộng đồng|"
    "hàng xóm|nói chuyện|cư xử|tổng đài|hỗ trợ|bảo vệ",
    "chất lượng": "máy|hàng|sản phẩm|chất|vải|áo|quần|giày|dép|túi|"
    "balo|đồ|hộp|khung|vỏ|nút|phím|bàn|ghế|tủ|xe|dây|sạc|ốp|nhựa|"
    "đường may|thiết kế|cầm",
    "hiệu năng": "máy|app|ứng dụng|game|chơi|chạy|lướt|mạng|wifi|web|"
    "phần mềm|hệ thống|cảm ứng|thao tác|giao diện|trang|phím|chuột",
    "ngoại hình": "màu|mẫu|mã|thiết kế|kiểu|dáng|áo|quần|váy|giày|"
    "túi|form|bìa|trang trí|nội thất|máy|xe|đồ họa|kỹ xảo|giao diện|"
    "vỏ|hộp|in|chữ|ốp|màn|son|sách|phòng|quán|đồng hồ|hình thức",
    "ẩm thực": "món|ăn|uống|nước|trà|cà phê|cafe|lẩu|phở|bún|cơm|bánh|"
    "hải sản|thịt|cá|gà|rau|canh|vị|buffet|bếp|nướng|sữa|kem|chè|xôi|"
    "cháo|hoa quả|trái cây|kẹo|pate|menu|thực đơn|nhà hàng|quán ăn",
    "giá cả": "giá|tiền|phí|vé|cước|chi phí|học phí|đồng|nghìn|triệu",
    "mùi": "mùi|mùi hương",
    "không gian": "phòng|quán|khách sạn|không gian|nhà|căn hộ|"
    "homestay|chỗ|nơi|khu|sân|toilet|vệ sinh|lớp|trường|rạp|chung cư|"
    "hồ bơi|bể bơi|spa|cửa hàng|bãi|bãi biển|phòng khám|bệnh viện",
    "học tập": "học|giảng|bài giảng|bài|sách|cuốn sách|môn|môn học|"
    "khóa|khóa học|giải thích|tài liệu|giáo trình|kiến thức|nội dung|"
    "viết|đọc|tư vấn|hướng dẫn",
    "sức mạnh": "máy|hút|động cơ|xe|quạt|điều hòa|sạc|sóng|đội|"
    "cấu hình|chip|ga|phanh|bơm|gió|công suất",
    "pin": "pin",
    "hình ảnh": "ảnh|hình|hình ảnh|màn|màn hình|video|camera|cam|chụp|"
    "quay|nét|phim|tivi|kính|máy chiếu|clip",
    "âm thanh": "loa|âm|âm thanh|nghe|mic|tiếng|giọng|nhạc|bass|chuông",
    "cảm xúc": "mình|tôi|tớ|cảm thấy|cảm giác|trong lòng|cả nhà|"
    "hôm nay|ngày|chuyến đi|chuyến du lịch|nghe|đọc|chờ|đợi",
    "nóng bức": "trời|nắng|thời tiết|xe|phòng|nhà|lớp|quán|không khí",
    "thời tiết": "trời|nắng|mưa|thời tiết|không khí|gió|công viên",
    "phong cảnh": "trời|nắng|cảnh|biển|hoàng hôn|bình minh|núi|hồ|"
    "view|vườn|đường phố|thành phố",
    "vẻ người": "em bé|bé|cô ấy|anh ấy|bạn ấy|người|mèo|chó|cún|con",
    "phim ảnh": "phim|bộ phim|truyện|cốt truyện|kịch|kịch bản|nhạc|"
    "diễn|diễn viên|game|tập|chương trình|show|đoạn|cảnh|kết|trận|"
    "trận đấu|tác phẩm|tiểu thuyết|bài hát|ca sĩ",
}
# Từ nhiều nghĩa: chỉ thuộc họ này khi có chủ đề của họ ("giá mềm" là
# rẻ, "da mềm" thì không). Không họ nào hợp thì giữ nguyên từ khóa, chỉ
# thêm mức độ hoặc phủ định.
NEED_TOPIC = {
    "phục vụ": "khó chịu, vui vẻ, lơ là",
    "chất lượng": "lỗi, kém, chất lượng, bền",
    "hiệu năng": "nhanh, chậm, ổn định, nhạy, treo, giật",
    "ngoại hình": "đẹp, xinh, dễ thương, xấu, xấu xí, thô, rẻ tiền",
    "ẩm thực": "hấp dẫn, tươi, nhạt, nguội, dở",
    "giá cả": "mềm, mắc, chát, hời, hợp lý",
    "mùi": "thơm, thơm tho, dễ chịu, hôi, hôi hám, khó chịu, ẩm mốc",
    "không gian": "sạch, bẩn, hôi, sạch sẽ, rộng rãi, thoáng mát, "
    "yên tĩnh, ấm cúng, chật chội, ồn ào, ẩm mốc, bừa bộn",
    "học tập": "hay, thú vị, nhàm chán, dài dòng, lan man, khó hiểu, "
    "dễ hiểu, sinh động",
    "sức mạnh": "yếu, kém, khỏe, bền, mạnh",
    "pin": "bền, khỏe, lâu, dai, yếu, kém, hao",
    "hình ảnh": "rõ, rõ ràng, trong trẻo, tối, mờ, nhiễu",
    "âm thanh": "rõ, trong, ấm, to, nhỏ, đục, ồn, to rõ",
    "cảm xúc": "chán, khó chịu, thích",
    "nóng bức": "dễ chịu, mát mẻ, thoáng mát",
    "thời tiết": "dễ chịu, mát mẻ, u ám, ảm đạm, lạnh lẽo",
    "phong cảnh": "đẹp, xấu, ảm đạm, tẻ nhạt, chán",
    "vẻ người": "đẹp, xinh, dễ thương, xấu, xấu xí, khó ưa",
    "phim ảnh": "hay, hấp dẫn, ý nghĩa, dở, dài dòng, khó hiểu, "
    "nhàm chán",
}
# Họ là danh từ: không thêm "rất", "không" trước từ thay.
NOUN_FAMILIES = frozenset({"trải nghiệm"})
# Từ đứng trước biến từ khóa thành danh từ ("sự đen tối", "nỗi buồn"):
# không thêm "rất", "không" vào từ thay.
NOMINALIZERS = frozenset(
    "sự nỗi niềm vẻ nét điều đầy những các mọi cơn".split()
)
GROUP_FAMILY = {
    "tính cách con người": "tính cách",
    "dịch vụ, giao hàng": "phục vụ",
    "ẩm thực": "ẩm thực",
    "giá cả": "giá cả",
    "lưu trú, không gian": "không gian",
    "giáo dục": "học tập",
    "cảm xúc": "cảm xúc",
    "sản phẩm, công nghệ": "chất lượng",
    "đời sống": "tâm trạng",
    "phim ảnh, sách": "phim ảnh",
}
PRE_MODS = ("rất", "khá", "cực kỳ", "siêu", "thật sự")
POST_MODS = ("lắm", "quá", "ghê")
DAMP_NEG = ("hơi", "có hơi")
NEGATE = ("không", "chẳng", "không hề")
# Từ chỉ tần suất / bị động đứng ngay trước từ khóa
FREQUENT = frozenset({"hay", "thường", "luôn", "cứ", "bị", "toàn"})
# Từ đơn được phép làm chỗ diễn đạt (từ đơn khác dễ thay nhầm: "đường"
# là phố hay đường ăn, "sáng" là buổi sáng hay sáng sủa...).
SAFE_SINGLE = frozenset(
    {
        "mình",
        "tôi",
        "tớ",
        "tui",
        "shop",
        "tiệm",
        "sp",
        "nv",
        "ks",
        "app",
        "dùng",
        "xài",
        "laptop",
        "camera",
        "phim",
        "shipper",
    }
)
# Từ hư không đứng cuối câu được khi đã bỏ từ khóa: "một ngày với đầy
# ác mộng" -> "một ngày" (không phải "một ngày với đầy").
TRAILING = frozenset(
    (
        "với đầy là của thì bị được rất quá hơi khá cực siêu những "
        "các toàn và mà nhưng cũng đã đang sẽ thật thực sự có không "
        "chẳng chưa còn vừa đều hay khi nên để do vì tại cứ càng như"
    ).split()
)


# Từ được phép còn lại sau chỗ từ khóa đã bỏ (câu trung tính): từ hư,
# từ đệm cuối câu; còn từ khác thì câu bị khuyết giữa chừng, không dùng.
TAIL_OK = TRAILING | frozenset(
    (
        "lắm ghê nha nhé luôn á ạ đó đấy ấy nữa vậy rồi này kia nhỉ "
        "hết sức cả mọi người các bạn ơi thôi chút tí xíu"
    ).split()
)
_MODIFIER_RE = re.compile(
    r"(?i)(?<!\w)(rất|khá|cực kỳ|siêu|thật sự|có hơi|hơi|lắm|quá|ghê)"
    r"(?!\w)"
)


def bare_keyword(text: str) -> str:
    """Từ khóa đã bỏ từ chỉ mức: "giao hàng rất chậm" -> "giao hàng
    chậm" (giữ từ phủ định: "không ngon lắm" -> "không ngon")."""
    return " ".join(_MODIFIER_RE.sub(" ", text).split())


def _family_words(text: str) -> tuple[str, ...]:
    return tuple(w.strip() for w in text.split(",") if w.strip())


_TOPIC_RE = {
    name: re.compile(rf"(?i)(?<!\w)(?:{words})(?!\w)")
    for name, words in TOPICS.items()
}
_NEED_TOPIC = {
    name: frozenset(_family_words(words))
    for name, words in NEED_TOPIC.items()
}
FAMILY_WORDS = {
    name: {
        "positive": _family_words(pos),
        "negative": _family_words(neg),
    }
    for name, (pos, neg) in FAMILIES.items()
}
GENERIC = FAMILY_WORDS["chung"]


def _norm(text: str) -> str:
    return " ".join(phrase_words(text))


NOUN_TAGS = frozenset({"N", "Nc", "Nu", "Ny", "Nb", "NNP"})


@lru_cache(maxsize=1)
def vtb_tags() -> dict[str, str]:
    """Nhãn từ loại hay gặp nhất của mỗi từ trong UD-VTB (train + dev):
    biết "giấy" là danh từ, "dày" là tính từ thì phủ định "giấy dày" là
    "giấy không dày", không phải "không giấy dày"."""
    votes: dict[str, Counter] = {}
    for split in ("train", "dev"):
        for sentence in load_vtb(split):
            for word, tag in zip(sentence.words, sentence.xpos):
                key = _norm(word)
                name = "N" if tag in NOUN_TAGS else tag
                votes.setdefault(key, Counter())[name] += 1
    return {w: c.most_common(1)[0][0] for w, c in votes.items() if w}


# cụm (đã chuẩn hóa) -> các họ chứa nó ("chung" xét sau cùng)
FAMILIES_OF: dict[str, list[str]] = {}
for _name in [n for n in FAMILY_WORDS if n != "chung"] + ["chung"]:
    for _side in FAMILY_WORDS[_name].values():
        for _word in _side:
            FAMILIES_OF.setdefault(_norm(_word), []).append(_name)
FAMILY_INDEX = {word: names[0] for word, names in FAMILIES_OF.items()}


# "lưới rách mà chưa ai sửa": vế sau "mà" là lời chê, đổi từ khóa ở vế
# trước không đổi được nhãn cả ý.
_COMPLAINT_RE = re.compile(
    r"(?i)(?<!\w)mà\s+(?:vẫn\s+|cũng\s+)?(?:chưa|không|chẳng|chả)(?!\w)"
)
# Từ phủ định thay được cho nhau ("hết", "ít", "chưa" thì giữ nguyên)
_PLAIN_NEGATORS = frozenset(
    ("không", "chẳng", "chả", "không hề", "chẳng hề", "chả hề")
)


def family_in_context(core: str, *contexts: str) -> str | None:
    """Họ của ``core`` trong ngữ cảnh (vế câu, rồi lĩnh vực): họ có chủ
    đề xuất hiện được ưu tiên; từ nhiều nghĩa mà không có chủ đề nào thì
    None (không thay bằng từ khác)."""
    names = FAMILIES_OF.get(core, [])
    for context in contexts:
        for name in names:
            topic = _TOPIC_RE.get(name)
            if topic is not None and topic.search(context):
                return name
    for name in names:
        if core not in _NEED_TOPIC.get(name, ()):
            return name
    return None


def _clause_around(text: str, a: int, b: int) -> str:
    """Vế câu (giữa hai dấu câu) chứa đoạn ``text[a:b]``."""
    left = max(text.rfind(ch, 0, a) for ch in ",.;:!?") + 1
    ends = [text.find(ch, b) for ch in ",.;:!?"]
    right = min((e for e in ends if e >= 0), default=len(text))
    return text[left:right]


@dataclass(frozen=True)
class Idea:
    """Một ý người dùng gán nhãn."""

    text: str
    label: str
    keywords: tuple[str, ...]
    origin: str  # mã câu gốc (để chia học/kiểm tra theo câu)
    domain: str = ""
    # người dùng gán nhãn riêng ý này (và ghi từ khóa); False: câu chỉ
    # có nhãn chung, không chắc từ nào quyết định nhãn
    sure: bool = True


@dataclass
class Sample:
    """Một câu sinh ra."""

    text: str
    label: str
    level: str  # "y" (một ý) hoặc "cau" (cả câu nhiều ý)
    method: str
    origin: str
    weight: float = 1.0
    source_text: str = ""
    source_label: str = ""  # nhãn của ý gốc (trước khi đổi nhãn)
    keywords: tuple[str, ...] = ()  # từ khóa của câu sinh ra
    domain: str = ""
    # câu ghép nhiều ý: (nội dung, từ khóa) của từng ý
    parts: tuple[tuple[str, tuple[str, ...]], ...] = ()


@dataclass
class _Slot:
    """Một chỗ thay được trong câu: phần tử đầu của ``keep`` là bản
    gốc; ``flip`` là các cách thay làm đổi nhãn (chỉ chỗ từ khóa)."""

    start: int
    end: int
    keep: list[tuple[str, str]]
    flip: list[tuple[str, str]] = field(default_factory=list)
    keyword: bool = False


@dataclass
class _Spec:
    """Một kiểu sinh của một ý: giữ nhãn, đổi nhãn hoặc trung tính."""

    mode: str
    text: str
    slots: list[_Slot]
    label: str
    rest: str = ""  # phần còn lại khi bỏ từ khóa (kiểu đổi nhãn)

    def choices(self, slot: _Slot) -> list[tuple[str, str]]:
        if self.mode == "flip" and slot.keyword:
            return slot.flip
        return slot.keep

    @property
    def prefixes(self) -> tuple[str, ...]:
        return NEUTRAL_PREFIXES if self.mode == "neutral" else PREFIXES

    @property
    def suffixes(self) -> tuple[str, ...]:
        return NEUTRAL_SUFFIXES if self.mode == "neutral" else SUFFIXES

    @property
    def space(self) -> int:
        size = (1 + len(self.prefixes)) * (1 + len(self.suffixes)) * 2
        for slot in self.slots:
            size *= max(1, len(self.choices(slot)))
        return size - (1 if self.mode == "keep" else 0)


def load_thesaurus(
    path: Path = THESAURUS_PATH,
) -> list[tuple[str, ...]]:
    """Các nhóm cách nói tương đương (cột ``cach_noi``, cách nhau
    bởi "|")."""
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8-sig")
    groups = []
    for row in csv.DictReader(io.StringIO(text)):
        words = tuple(
            dict.fromkeys(
                unicodedata.normalize("NFC", w).strip()
                for w in str(row.get("cach_noi", "")).split("|")
                if w.strip()
            )
        )
        if len(words) >= 2:
            groups.append(words)
    return groups


def strip_accents(text: str) -> str:
    """Bỏ dấu tiếng Việt: "Thật là đẹp" -> "That la dep"."""
    decomposed = unicodedata.normalize("NFD", text)
    plain = "".join(
        ch for ch in decomposed if unicodedata.category(ch) != "Mn"
    )
    plain = plain.replace("đ", "d").replace("Đ", "D")
    return unicodedata.normalize("NFC", plain)


def text_key(text: str) -> str:
    """Khóa bỏ trùng: chữ thường, bỏ dấu câu và khoảng trắng thừa."""
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def _fold(text: str) -> str:
    return unicodedata.normalize("NFC", text).strip()


_WORD_BEFORE = re.compile(r"(\w+)\s*$")
# Từ nối đứng đầu một ý (đã tách khỏi câu): bỏ khi sinh câu mới
_LEAD_RE = re.compile(
    r"(?i)^\s*(và|còn|mà|vừa|với lại|lại còn|thêm nữa là|thêm nữa|"
    r"ngoài ra|đồng thời)\s+(?=\w)"
)


def strip_lead(text: str) -> str:
    """Bỏ từ nối tương phản và từ nối đầu ý: "nhưng giao chậm", "và
    thang máy hay hỏng" -> "giao chậm", "thang máy hay hỏng"."""
    text = strip_marker(text)
    rest = _LEAD_RE.sub("", text, count=1)
    return rest if len(rest.split()) >= 2 else text


def _previous_word(text: str, position: int) -> tuple[str, int]:
    """Từ đứng ngay trước vị trí (chữ thường) và vị trí bắt đầu của
    nó; ("", position) nếu không có."""
    match = _WORD_BEFORE.search(text[:position])
    if match is None:
        return "", position
    return match.group(1).lower(), match.start(1)


_WORD_AFTER = re.compile(r"^\s*(\w+)")
EMOJI_RE = re.compile(
    "|".join(
        f"(?:{emoji_pattern(token).pattern})"
        for token in (POS_TOKEN, NEG_TOKEN)
    ),
    re.IGNORECASE,
)


def _next_word(text: str, position: int) -> tuple[str, int]:
    """Từ đứng ngay sau vị trí (chữ thường) và vị trí kết thúc của nó;
    ("", position) nếu không có."""
    match = _WORD_AFTER.match(text[position:])
    if match is None:
        return "", position
    return match.group(1).lower(), position + match.end(1)


def _capital(text: str) -> str:
    return text[:1].upper() + text[1:] if text else text


def _clean(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip(" ,")
    return re.sub(r"\s+([,.!?])", r"\1", text)


def _lower_first(text: str) -> str:
    """Viết thường chữ đầu khi thêm câu mở đầu, trừ tên riêng (hai từ
    đầu cùng viết hoa: "Đà Lạt")."""
    words = text.split()
    if (
        len(words) >= 2
        and words[0][:1].isupper()
        and words[1][:1].isupper()
    ):
        return text
    return text[:1].lower() + text[1:]


def _decorate(
    form: str, kind: str, noun: bool
) -> list[tuple[str, str]]:
    """Các mức của một từ khóa: nguyên dạng và có từ nhấn mạnh/giảm."""
    out = [(form, "")]
    if noun:
        return out
    out += [(f"{m} {form}", m) for m in PRE_MODS]
    out += [(f"{form} {m}", m) for m in POST_MODS]
    if kind == "negative":
        out += [(f"{m} {form}", m) for m in DAMP_NEG]
    return out


class Augmenter:
    """Sinh câu từ các ý có nhãn và từ khóa (xem đầu mô đun)."""

    def __init__(
        self,
        lexicon: Lexicon | None = None,
        seed: int = 42,
        detect: Callable[[str], Sequence] | None = None,
        thesaurus: Sequence[tuple[str, ...]] | None = None,
        segment: Callable[[str], list[str]] | None = None,
        judge: Callable[[list[str], list[str]], Sequence[float]]
        | None = None,
        frozen: re.Pattern | None = None,
    ) -> None:
        """``detect``: tìm từ khóa trong một câu (theo từ điển);
        ``judge(các câu, các nhãn)``: xác suất mỗi câu mang nhãn đó theo
        mô hình đang dùng; ``frozen``: cụm phải giữ nguyên văn."""
        self.lexicon = (
            lexicon if lexicon is not None else load_lexicon()
        )
        self.seed = seed
        self._plans: dict[Idea, list[_Spec]] = {}
        self.detect = detect
        self.judge = judge
        self.frozen = frozen
        self.segment = segment or get_segmenter("qhd").segment
        self.vocab = load_viet74k()
        groups = load_thesaurus() if thesaurus is None else thesaurus
        self.group_of: dict[str, tuple[str, ...]] = {}
        sources = []
        for group in groups:
            for word in group:
                key = word.lower()
                self.group_of.setdefault(key, group)
                if len(key.split()) >= 2 or key in SAFE_SINGLE:
                    sources.append(key)
        sources = sorted(set(sources), key=len, reverse=True)
        self.thesaurus_re = (
            re.compile(
                r"(?<!\w)("
                + "|".join(re.escape(s) for s in sources)
                + r")(?!\w)"
            )
            if sources
            else None
        )

    def _rng(self, *names: str) -> random.Random:
        """Bộ sinh số ngẫu nhiên riêng cho một việc (một kiểu sinh của
        một ý): kết quả của ý này không phụ thuộc các ý khác, và sinh ít
        câu thì được phần đầu của lần sinh nhiều câu."""
        return random.Random("|".join((str(self.seed), *names)))

    # ------------------------------------------------------------
    def _family(self, words: tuple[str, ...]) -> str:
        """Họ của một cụm: theo danh sách họ, rồi theo nhóm nghĩa."""
        name = FAMILY_INDEX.get(" ".join(words))
        if name is not None:
            return name
        entry = self.lexicon.get(words)
        if entry is not None:
            return GROUP_FAMILY.get(entry.group, "chung")
        return "chung"

    def _core(
        self, words: tuple[str, ...]
    ) -> tuple[str, str, str] | None:
        """Tách cụm từ khóa thành (phần đầu, lõi thay được, họ): "giao
        hàng chậm" -> ("giao hàng", "chậm", "tốc độ")."""
        for k in range(len(words)):
            core = " ".join(words[k:])
            if core in FAMILY_INDEX:
                return " ".join(words[:k]), core, FAMILY_INDEX[core]
        parts = [phrase_words(w) for w in self.segment(" ".join(words))]
        parts = [p for p in parts if p]
        tags = [vtb_tags().get(" ".join(p)) for p in parts]
        if tags == ["N", "Adj"]:
            # danh từ + tính từ: "giấy dày" -> ("giấy", "dày")
            head, core = parts
            return " ".join(head), " ".join(core), self._family(core)
        if len(parts) >= 2 and tags[0] == "N":
            return None  # "phí ẩn": không rõ chỗ đặt từ phủ định
        if len(words) <= 2:
            return "", " ".join(words), self._family(words)
        return None

    def _polarity(
        self, core: str, family: str, label: str, negated: bool
    ) -> str:
        """Sắc thái của chính lõi từ khóa (trước khi xét phủ định)."""
        for kind in FLIP:
            if core in {_norm(w) for w in FAMILY_WORDS[family][kind]}:
                return kind
        entry = self.lexicon.get(tuple(core.split()))
        if entry is not None and entry.kind in FLIP:
            return entry.kind
        return FLIP[label] if negated else label

    def _fits(self, head: str, word: str, kind: str) -> bool:
        """Từ thay thế không trái với từ điển: "pin lâu" (khen) được
        nhưng "hút lâu" thì không vì "lâu" là chê."""
        for phrase in (f"{head} {word}".strip(), word):
            entry = self.lexicon.get(tuple(_norm(phrase).split()))
            if entry is not None and entry.kind in FLIP:
                return entry.kind == kind
        return True

    def _kinds(self, text: str) -> set[str]:
        """Các sắc thái (khen/chê) có trong ``text`` theo từ điển."""
        if self.detect is None or not text.strip():
            return set()
        return {h.kind for h in self.detect(text) if h.kind in FLIP}

    def _known(self, phrase: str) -> bool:
        """Cụm là một từ đã biết: trong các họ, từ điển từ khóa hoặc từ
        điển tiếng Việt Viet74K."""
        key = _norm(phrase)
        return (
            key in FAMILY_INDEX
            or self.lexicon.get(tuple(key.split())) is not None
            or key in self.vocab
        )

    def _widen(self, text: str, a: int, b: int) -> tuple[int, int]:
        """Mở rộng từ khóa ra trọn từ ghép chứa nó: "xấu" trong "xấu
        tính" -> "xấu tính", "nhanh" trong "nhanh chóng" -> "nhanh
        chóng" (nếu không, thay từ sẽ ra "rẻ tiền tính")."""
        if len(text[a:b].split()) >= 2 and self._known(text[a:b]):
            return a, b
        position = 0
        for word in self.segment(text):
            spans = []
            for syllable in word.split():
                at = text.find(syllable, position)
                if at < 0:
                    return a, b
                position = at + len(syllable)
                spans.append((at, position))
            if not spans or spans[-1][1] <= a:
                continue
            if spans[0][0] >= b:
                break
            if spans[0][0] >= a and spans[-1][1] <= b:
                continue  # từ nằm trọn trong từ khóa
            inside = [
                k for k, (x, y) in enumerate(spans) if x < b and a < y
            ]
            first, last = inside[0], inside[-1]
            for size in range(last - first + 1, len(spans) + 1):
                low = max(0, last - size + 1)
                for i in range(low, min(first, len(spans) - size) + 1):
                    x = min(a, spans[i][0])
                    y = max(b, spans[i + size - 1][1])
                    if (x, y) != (a, b) and self._known(text[x:y]):
                        return x, y
            return min(a, spans[0][0]), max(b, spans[-1][1])
        return a, b

    def _spans(
        self, idea: Idea, text: str
    ) -> list[tuple[str, tuple[int, int]]]:
        """Vị trí các từ khóa của ý trong ``text``, không chồng nhau:
        từ khóa người dùng ghi (cụm dài trước, mở rộng ra trọn từ
        ghép), rồi các từ cùng sắc thái khác tìm được theo từ điển."""
        spans: list[tuple[str, tuple[int, int]]] = []

        def add(a: int, b: int, keyword: str) -> None:
            x, y = self._widen(text, a, b)
            if not any(x < q and p < y for _, (p, q) in spans):
                name = keyword if (x, y) == (a, b) else text[x:y]
                spans.append((name, (x, y)))

        for keyword in sorted(idea.keywords, key=len, reverse=True):
            start, end = locate(text, " ".join(phrase_words(keyword)))
            if start < 0:
                start, end = locate(text, keyword.lower())
            if start >= 0:
                add(start, end, keyword)
        if self.detect is not None:
            position = 0
            for hit in self.detect(text):
                if hit.text in EMOJI_NAMES:
                    continue  # emoji: xử lý riêng trong ``plan``
                start, end = locate_hit(text, hit, position)
                if start < 0:
                    continue
                position = end
                plain = not (hit.negator or hit.gap or hit.excess)
                if hit.kind != idea.label or not plain:
                    continue
                # chỉ nhận từ có trong các họ (thay được chắc nghĩa);
                # "chạy nặng", "bị" thì để nguyên
                x, y = self._widen(text, start, end)
                split = self._core(phrase_words(text[x:y]))
                if split is not None and split[1] in FAMILY_INDEX:
                    add(start, end, hit.text)
        return sorted(spans, key=lambda item: item[1][0])

    def _negator_before(
        self, text: str, position: int
    ) -> tuple[str, int, bool]:
        """Từ phủ định ngay trước ``position``: (từ phủ định, vị trí
        đầu, sát nhau?). Xét cụm hai từ ("không hề", "chẳng có") và từ
        phủ định cách một-hai từ ("không ai nghe máy", "chưa thấy
        lỗi")."""
        prev, prev_start = _previous_word(text, position)
        if not prev:
            return "", position, True
        prev2, prev2_start = _previous_word(text, prev_start)
        if prev2 and (prev2.lower(), prev.lower()) in NEGATORS:
            return f"{prev2} {prev}", prev2_start, True
        if (prev.lower(),) in NEGATORS:
            return prev, prev_start, True
        word, start = prev2, prev2_start
        for _ in range(2):  # cách một hoặc hai từ
            if not word:
                break
            if (word.lower(),) in NEGATORS:
                return word, start, False
            word, start = _previous_word(text, start)
        return "", position, True

    def _keyword_slot(
        self,
        text: str,
        keyword: str,
        span: tuple[int, int],
        label: str,
        domain: str = "",
    ) -> _Slot:
        """Chỗ từ khóa và các cách thay: giữ nhãn và đổi nhãn.

        Chỉ thay bằng từ cùng họ / trái nghĩa khi chắc chắn về nghĩa:
        lõi từ khóa có trong danh sách họ, sắc thái của lõi khớp với
        nhãn ý và không có từ phủ định đứng xa. Ngược lại ("không ai
        nghe máy", "trà sữa hơi ngọt" là chê dù "ngọt" thường là khen)
        thì giữ nguyên từ khóa - chỉ thay khung câu, cách diễn đạt."""
        a, b = span
        if not any(ch.isalpha() for ch in text[a:b]):
            # emoji / biểu tượng cảm xúc: giữ nguyên, đổi nhãn thì bỏ đi
            return _Slot(
                a, b, [(text[a:b], "goc")], [("", "trai_nghia")], True
            )
        # từ khóa ghi kèm từ chỉ mức ("hơi vội"): lõi là "vội"
        bare = bare_keyword(keyword)
        words = phrase_words(bare or keyword)
        prev, prev_start = _previous_word(text, a)
        modifier = ""
        if prev and ((prev,) in BOOSTERS or (prev,) in DAMPENERS):
            modifier, a = prev, prev_start
        after, after_end = _next_word(text, b)
        if not modifier and after in POST_MODS:
            # "nhỏ quá": từ nhấn mạnh đứng sau thuộc về chỗ từ khóa
            modifier, b = after, after_end
            after, after_end = _next_word(text, b)
        negator, neg_start, adjacent = self._negator_before(text, a)
        if negator and not adjacent:
            return _Slot(a, b, [(text[a:b], "goc")], [], True)
        negated = bool(negator)
        if negated:
            a = neg_start
            if after in ("gì", "cả", "nào", "đâu"):
                # "không hỗ trợ gì": bỏ phủ định thì câu hỏng nghĩa
                return _Slot(a, b, [(text[a:b], "goc")], [], True)
        prev, prev_start = _previous_word(text, a)
        if prev == "vừa" and len(re.findall(r"\bvừa\b", text)) == 1:
            # ý cắt từ "vừa đắt vừa lâu": thay từ khóa thì bỏ "vừa"
            a = prev_start
            prev, _ = _previous_word(text, a)
        # "hay hỏng", "bị móp": thêm phủ định / đổi từ trái nghĩa dễ ra
        # câu sai ngữ pháp ("hay không hỏng") nên không đổi nhãn
        frequent = (prev or "").lower() in FREQUENT
        original = text[a:b]
        keep = [(original, "goc")]
        split = self._core(words)
        if split is None or label not in FLIP:
            return _Slot(a, b, keep, [], True)
        head, core, family = split
        clause = _clause_around(text, a, b)
        found = family_in_context(core, clause, domain)
        listed = found is not None
        family = found or family
        if (core.split()[0],) in NEGATORS:
            # lõi đã chứa phủ định ("chưa được"): không phủ định thêm
            return _Slot(a, b, keep, [], True)
        head_words = head.split()
        if head_words and (head_words[0],) in NEGATORS:
            # người dùng ghi cả từ phủ định: từ khóa "không ngon"
            negated, negator = True, head_words[0]
            head = " ".join(head_words[1:])
        expected = FLIP[label] if negated else label
        own = self._polarity(core, family, label, negated)
        if own != expected:
            # sắc thái do ngữ cảnh / từ bổ nghĩa quyết định: giữ nguyên
            return _Slot(a, b, keep, [], True)
        # "sự đen tối", "hay bị giật": không chen thêm "rất", "hơi"
        noun = (
            family in NOUN_FAMILIES
            or frequent
            or (prev in NOMINALIZERS and not modifier and not negated)
        )
        same = [core] + [
            w
            for w in FAMILY_WORDS[family][own]
            if listed and _norm(w) != core and self._fits(head, w, own)
        ][:8]
        other = (
            [
                w
                for w in FAMILY_WORDS[family][FLIP[own]]
                if _norm(w) != core and self._fits(head, w, FLIP[own])
            ][:8]
            or [
                w
                for w in GENERIC[FLIP[own]]
                if self._fits(head, w, FLIP[own])
            ]
            if listed
            else []
        )

        def join(*parts: str) -> str:
            return " ".join(p for p in parts if p)

        def fits(form: str, kind: str) -> bool:
            return self._fits(head, form, kind)

        flip: list[tuple[str, str]] = []
        if negated:
            # "không ngon": giữ phủ định thì giữ nhãn, bỏ phủ định thì
            # đổi nhãn ("ngon", "rất ngon")
            swaps = (
                ("không", "chẳng", "chả")
                if negator.lower() in _PLAIN_NEGATORS and prev != "mất"
                else (negator,)
            )
            for k, form in enumerate(same):
                method = "muc_do" if k == 0 else "dong_nghia"
                for neg in swaps:
                    keep.append((join(neg, head, form), method))
                keep.append((join(negator, head, form, "lắm"), method))
                for text_form, _ in _decorate(form, own, noun):
                    if listed or text_form == form:
                        flip.append((join(head, text_form), "phu_dinh"))
        else:
            for k, form in enumerate(same):
                for text_form, mod in _decorate(form, own, noun):
                    if not listed and text_form != form:
                        continue  # cụm lạ: không thêm "rất/quá"
                    if mod and not fits(text_form, own):
                        continue  # "to quá" là chê
                    method = (
                        "dong_nghia"
                        if k
                        else ("muc_do" if mod != modifier else "goc")
                    )
                    keep.append((join(head, text_form), method))
            for form in other:
                for text_form, mod in _decorate(form, FLIP[own], noun):
                    if mod in DAMP_NEG:  # "hơi nhanh" dễ thành chê nhẹ
                        continue
                    if mod and not fits(text_form, FLIP[own]):
                        continue
                    flip.append((join(head, text_form), "trai_nghia"))
            if not noun:
                negations = [
                    join(head, f"{neg} {form}")
                    for form in same[:3]
                    for neg in NEGATE
                ]
                if own == "positive" and modifier:
                    # "rất đẹp" -> "không đẹp lắm" trước tiên
                    negations = [
                        join(head, f"{neg} {form} lắm")
                        for form in same[:2]
                        for neg in ("không", "chẳng")
                    ] + negations
                flip += [(t, "phu_dinh") for t in negations]
        keep = list(dict.fromkeys(keep))
        keep = [keep[0]] + [k for k in keep[1:] if k[0] != original]
        flip = [f for f in dict.fromkeys(flip) if f[0] != original]
        if frequent and not negated:
            flip = []
        return _Slot(a, b, keep, flip, True)

    def _word_edges(self, text: str) -> set[int]:
        """Vị trí đầu và cuối các từ của ``text`` theo bộ tách từ."""
        edges: set[int] = set()
        position = 0
        for word in self.segment(text):
            parts = word.replace("_", " ").split()
            for k, part in enumerate(parts):
                at = text.find(part, position)
                if at < 0:
                    continue
                position = at + len(part)
                if k == 0:
                    edges.add(at)
                if k == len(parts) - 1:
                    edges.add(position)
        return edges

    def _frozen_spans(self, text: str) -> list[tuple[int, int]]:
        """Vị trí các cụm phải giữ nguyên văn (``frozen``)."""
        if self.frozen is None:
            return []
        return [m.span() for m in self.frozen.finditer(text)]

    def _text_slots(
        self, text: str, taken: list[tuple[int, int]]
    ) -> list[_Slot]:
        """Chỗ diễn đạt: cụm có cách nói tương đương (không mang sắc
        thái)."""
        if self.thesaurus_re is None:
            return []
        lowered = text.lower()
        if len(lowered) != len(text):
            return []
        slots: list[_Slot] = []
        edges = self._word_edges(text)
        for match in self.thesaurus_re.finditer(lowered):
            a, b = match.span()
            if any(a < tb and ta < b for ta, tb in taken):
                continue
            if a not in edges or b not in edges:
                continue  # "nhà hàng" trong "nhà | hàng xóm"
            group = self.group_of[match.group(1)]
            original = text[a:b]
            others = [w for w in group if w != match.group(1)]
            if a == 0 and original[:1].isupper():
                others = [_capital(w) for w in others]
            slots.append(
                _Slot(
                    a,
                    b,
                    [(original, "goc")]
                    + [(w, "dien_dat") for w in others],
                )
            )
            taken.append((a, b))
        return slots

    def _neutral_text(
        self, text: str, slots: list[_Slot]
    ) -> str | None:
        """Câu khi bỏ hết từ khóa (kèm từ hư đứng cuối); None nếu còn
        quá ngắn, vẫn có từ mang sắc thái, hoặc sau chỗ từ khóa còn nội
        dung khác (câu bị khuyết giữa chừng: "cô ta tính và bản
        chất")."""
        rest, tail = text, text
        first = min(slot.start for slot in slots)
        for slot in sorted(slots, key=lambda s: s.start, reverse=True):
            rest = rest[: slot.start] + rest[slot.end :]
            tail = tail[: slot.start] + " " + tail[slot.end :]
        if any(
            w.lower() not in TAIL_OK
            for w in re.findall(r"\w+", tail[first:])
        ):
            return None
        rest = _clean(
            re.sub(
                r"(?i)(?<!\w)(nhưng|tuy nhiên|có điều|mỗi tội|thì)"
                r"(?!\w)",
                "",
                rest,
            )
        )
        words = rest.rstrip(".!? ").split()
        while words and words[-1].lower() in TRAILING:
            words.pop()
        rest = " ".join(words)
        if len(rest.split()) < 2 or self._polar(rest):
            return None
        return rest if self._has_noun(rest) else None

    def _has_noun(self, text: str) -> bool:
        """Phần còn lại có danh từ làm chủ đề ("bàn phím gõ") chứ không
        chỉ là động từ ("mở lên", "mặc lên"). Từ lạ coi như danh từ."""
        tags = vtb_tags()
        words = [_norm(w.replace("_", " ")) for w in self.segment(text)]
        return any(
            tags.get(word, "N") == "N"
            for word in words
            if word and word[0].isalpha()
        )

    def prepare(self, ideas: Iterable[Idea]) -> None:
        """Lập kiểu sinh cho các ý chưa có, rồi hỏi mô hình (một lượt
        cho mọi ý): bỏ từ khóa rồi mà phần còn lại vẫn nghiêng hẳn về
        nhãn cũ thì đổi từ khóa không đổi được nhãn, không sinh."""
        new = [i for i in dict.fromkeys(ideas) if i not in self._plans]
        for idea in new:
            self._plans[idea] = self._make_plan(idea)
        doubtful = [
            (idea, spec)
            for idea in new
            for spec in self._plans[idea]
            if spec.mode != "keep" and spec.rest
        ]
        if self.judge is None or not doubtful:
            return
        chances = self.judge(
            [spec.rest for _, spec in doubtful],
            [idea.label for idea, _ in doubtful],
        )
        for (idea, spec), p in zip(doubtful, chances):
            if p >= STILL_POLAR:
                self._plans[idea].remove(spec)

    def plan(self, idea: Idea) -> list[_Spec]:
        """Các kiểu sinh của một ý (nhớ lại, không tính hai lần)."""
        if idea not in self._plans:
            self.prepare([idea])
        return self._plans[idea]

    def _make_plan(self, idea: Idea) -> list[_Spec]:
        """Các kiểu sinh của một ý: giữ nhãn, đổi nhãn, trung tính."""
        text, label = strip_lead(_fold(idea.text)), idea.label
        keyword_slots = (
            [
                self._keyword_slot(text, kw, span, label, idea.domain)
                for kw, span in self._spans(idea, text)
            ]
            if label in FLIP
            else []
        )
        frozen = self._frozen_spans(text)
        locked = [
            s
            for s in keyword_slots
            if any(s.start < b and a < s.end for a, b in frozen)
        ]
        if locked:  # "nhạt như nước lã": đổi một nửa là sai nghĩa
            keyword_slots = [s for s in keyword_slots if s not in locked]
        if keyword_slots:
            # emoji khen/chê người dùng không ghi là từ khóa: cũng là
            # một chỗ từ khóa (đổi nhãn thì bỏ, trung tính thì bỏ)
            taken = [(s.start, s.end) for s in keyword_slots]
            for match in EMOJI_RE.finditer(text):
                a, b = match.span()
                if not any(a < tb and ta < b for ta, tb in taken):
                    keyword_slots.append(
                        _Slot(
                            a,
                            b,
                            [(text[a:b], "goc")],
                            [("", "trai_nghia")],
                            True,
                        )
                    )
            keyword_slots.sort(key=lambda s: s.start)
        taken = [(s.start, s.end) for s in keyword_slots]
        slots = sorted(
            keyword_slots + self._text_slots(text, taken + frozen),
            key=lambda s: s.start,
        )
        specs = [_Spec("keep", text, slots, label)]
        if not idea.sure or locked:
            # chỉ biết nhãn chung của cả câu, không chắc từ nào quyết
            # định nhãn: không sinh câu đổi nhãn
            return specs
        rest = text
        for slot in sorted(keyword_slots, key=lambda s: -s.start):
            rest = rest[: slot.start] + " " + rest[slot.end :]
        rest = _clean(rest)
        if (
            keyword_slots
            and all(s.flip for s in keyword_slots)
            and label not in self._kinds(rest)
            and not (label == "negative" and _COMPLAINT_RE.search(rest))
        ):
            # còn từ chê/khen khác ngoài từ khóa ("chỉ tiếc là ... bị")
            # thì đổi từ khóa chưa đổi được nhãn: không sinh kiểu này
            specs.append(_Spec("flip", text, slots, FLIP[label], rest))
        if keyword_slots:
            neutral = self._neutral_text(text, keyword_slots)
            if neutral:
                specs.append(
                    _Spec(
                        "neutral",
                        neutral,
                        self._text_slots(
                            neutral, self._frozen_spans(neutral)
                        ),
                        "neutral",
                        neutral,
                    )
                )
        return specs

    def space(self, ideas: Sequence[Idea]) -> int:
        """Số câu khác nhau tối đa sinh được (ước lượng trên)."""
        self.prepare(ideas)
        return sum(
            spec.space for idea in ideas for spec in self.plan(idea)
        )

    # ------------------------------------------------------------
    def _render(
        self,
        spec: _Spec,
        picks: Sequence[int],
        prefix: int,
        suffix: int,
        accent: bool,
    ) -> tuple[str, str]:
        """Ghép một tổ hợp thành câu; trả về (câu, cách sinh)."""
        out, pos, methods = [], 0, []
        for slot, pick in zip(spec.slots, picks):
            value, method = spec.choices(slot)[pick]
            out.append(spec.text[pos : slot.start])
            out.append(value)
            pos = slot.end
            if method != "goc":
                methods.append(method)
        out.append(spec.text[pos:])
        body = _clean("".join(out))
        if prefix:
            opening = spec.prefixes[prefix - 1]
            if opening.split()[0].lower() != body.split(" ")[0].lower():
                body = opening + _lower_first(body)
        if suffix:
            ending = spec.suffixes[suffix - 1]
            if not (
                "mọi người" in ending and "mọi người" in body.lower()
            ):
                body = body.rstrip(".!? ") + ending
        if accent:
            body = strip_accents(body)
        if spec.mode == "neutral":
            method = "bo_tu_khoa"
        elif accent:
            method = "khong_dau"
        else:
            order = (
                "phu_dinh",
                "trai_nghia",
                "dong_nghia",
                "muc_do",
                "dien_dat",
            )
            method = next((m for m in order if m in methods), "")
            if not method:
                method = "ngu_canh"
        return _capital(_clean(body)), method

    @staticmethod
    def _repeats(spec: _Spec, picks: Sequence[int]) -> bool:
        """Hai chỗ từ khóa trùng từ nhau ("xấu nết xấu nết")."""
        words = [
            _norm(bare_keyword(spec.choices(slot)[pick][0]))
            for slot, pick in zip(spec.slots, picks)
            if slot.keyword
        ]
        words = [w for w in words if w]
        return len(set(words)) < len(words)

    @staticmethod
    def _keywords_of(
        spec: _Spec, picks: Sequence[int], accent: bool
    ) -> tuple[str, ...]:
        """Từ khóa của câu sinh ra (để hiện cùng câu, để sửa)."""
        if spec.mode == "neutral":
            return ()
        words = [
            bare_keyword(spec.choices(slot)[pick][0])
            for slot, pick in zip(spec.slots, picks)
            if slot.keyword
        ]
        if accent:
            words = [strip_accents(w) for w in words]
        return tuple(dict.fromkeys(w for w in words if w))

    @staticmethod
    def _chances(spec: _Spec) -> list[np.ndarray]:
        """Xác suất chọn từng cách ở mỗi chỗ thay, câu mở đầu, câu kết
        thúc, viết không dấu: giữ bản gốc với xác suất vừa phải để câu
        sinh không quá xa câu người dùng."""

        def first(keep: float, n: int) -> np.ndarray:
            if n <= 1:
                return np.ones(1)
            return np.array([keep] + [(1 - keep) / (n - 1)] * (n - 1))

        out = []
        for slot in spec.slots:
            n = len(spec.choices(slot))
            if spec.mode == "flip" and slot.keyword:
                out.append(np.full(n, 1 / n))
            else:
                keep = KEEP_KEYWORD if slot.keyword else KEEP_TEXT
                out.append(first(keep, n))
        plain = (
            NO_PREFIX_NEUTRAL if spec.mode == "neutral" else NO_PREFIX
        )
        out.append(first(plain, len(spec.prefixes) + 1))
        out.append(first(NO_SUFFIX, len(spec.suffixes) + 1))
        out.append(np.array([1 - ACCENT_SHARE, ACCENT_SHARE]))
        return out

    def _picks(
        self, spec: _Spec, rng: random.Random
    ) -> Iterator[tuple[list[int], int, int, bool]]:
        """Dãy tổ hợp ngẫu nhiên theo ``_chances``, không lặp.

        Không gian vừa phải: lấy mẫu có trọng số không lặp bằng mẹo
        Gumbel (xếp mọi tổ hợp theo log xác suất + nhiễu Gumbel), nên
        vẫn nhanh khi cần gần hết các tổ hợp. Không gian rất lớn: rút
        từng tổ hợp (hiếm khi trùng, nơi gọi tự bỏ câu trùng)."""
        chances = self._chances(spec)
        sizes = tuple(len(p) for p in chances)
        total = math.prod(sizes)
        if total > MAX_ORDERED:
            axes = [range(n) for n in sizes]
            weights = [p.tolist() for p in chances]
            while True:
                pick = [
                    rng.choices(axis, w)[0]
                    for axis, w in zip(axes, weights)
                ]
                yield pick[:-3], pick[-3], pick[-2], bool(pick[-1])
        score = np.zeros(1)
        for p in chances:
            score = np.add.outer(score, np.log(p)).ravel()
        noise = np.random.default_rng(rng.getrandbits(64)).random(total)
        score -= np.log(-np.log(np.clip(noise, 1e-300, 1 - 1e-16)))
        order = np.argsort(-score, kind="stable")
        for start in range(0, total, 1024):
            table = np.unravel_index(order[start : start + 1024], sizes)
            for pick in zip(*(axis.tolist() for axis in table)):
                yield (
                    list(pick[:-3]),
                    pick[-3],
                    pick[-2],
                    bool(pick[-1]),
                )

    def rewordings(
        self, idea: Idea, n: int, levels: bool = True
    ) -> list[str]:
        """Tối đa ``n`` cách nói của riêng ý này, giữ nhãn, không thêm câu
        mở đầu hay kết thúc; bản gốc đứng đầu. ``levels``: có thêm bớt từ
        chỉ mức độ ("rất", "hơi") hay không."""
        spec = self.plan(idea)[0]
        options = [
            [
                k
                for k, (_, method) in enumerate(spec.choices(slot))
                if levels or method != "muc_do"
            ]
            or [0]
            for slot in spec.slots
        ]
        plain = self._render(spec, [0] * len(options), 0, 0, False)[0]
        out = {text_key(plain): plain}
        rng = self._rng("cách nói", idea.text, idea.label)
        for _ in range(12 * n if options else 0):
            if len(out) >= n:
                break
            picks = [rng.choice(slot) for slot in options]
            if self._repeats(spec, picks):
                continue
            text = self._render(spec, picks, 0, 0, False)[0]
            out.setdefault(text_key(text), text)
        return list(out.values())

    def expand(
        self, idea: Idea, n: int, seen: set[str] | None = None
    ) -> list[Sample]:
        """Sinh tối đa ``n`` câu khác nhau từ một ý (lấy mẫu ngẫu nhiên
        không lặp trong không gian tổ hợp; ``seen``: khóa đã dùng)."""
        seen = set() if seen is None else seen
        specs = [s for s in self.plan(idea) if s.space > 0]
        if not specs or n <= 0:
            return []
        seen.add(text_key(strip_marker(_fold(idea.text))))
        share = sum(MODE_SHARE[s.mode] for s in specs)
        quotas = [
            min(s.space, int(round(n * MODE_SHARE[s.mode] / share)))
            for s in specs
        ]
        spare = n - sum(quotas)
        for k, spec in enumerate(specs):  # phần dư cho kiểu còn chỗ
            extra = min(spare, spec.space - quotas[k])
            if extra > 0:
                quotas[k] += extra
                spare -= extra
        out: list[Sample] = []
        source = strip_marker(_fold(idea.text))
        for spec, quota in zip(specs, quotas):
            made = 0
            rng = self._rng(idea.text, idea.label, spec.mode)
            picks = self._picks(spec, rng)
            for _, drawn in zip(range(30 * quota + 200), picks):
                if made >= quota:
                    break
                if any(drawn[0]) and self._repeats(spec, drawn[0]):
                    continue
                text, method = self._render(spec, *drawn)
                key = text_key(text)
                if not key or key in seen:
                    continue
                seen.add(key)
                out.append(
                    Sample(
                        text,
                        spec.label,
                        "y",
                        method,
                        idea.origin,
                        METHOD_WEIGHT[method],
                        source,
                        idea.label,
                        self._keywords_of(spec, drawn[0], drawn[3]),
                        idea.domain,
                    )
                )
                made += 1
        return out

    def from_idea(
        self, idea: Idea, per_method: int = 4
    ) -> list[Sample]:
        """Các biến thể ở mức từ khóa của một ý (không thêm khung câu,
        không diễn đạt lại) - dùng để xem nhanh và kiểm thử."""
        out: list[Sample] = []
        source = strip_marker(_fold(idea.text))
        for spec in self.plan(idea):
            slots = [s for s in spec.slots if s.keyword]
            if spec.mode == "neutral":
                out.append(
                    Sample(
                        spec.text,
                        "neutral",
                        "y",
                        "bo_tu_khoa",
                        idea.origin,
                        METHOD_WEIGHT["bo_tu_khoa"],
                        source,
                        idea.label,
                        (),
                        idea.domain,
                    )
                )
                continue
            for slot in slots:
                index = spec.slots.index(slot)
                options = spec.choices(slot)
                for k in range(
                    1 if spec.mode == "keep" else 0, len(options)
                ):
                    picks = [0] * len(spec.slots)
                    picks[index] = k
                    text, method = self._render(
                        spec, picks, 0, 0, False
                    )
                    if text_key(text) != text_key(source):
                        out.append(
                            Sample(
                                text,
                                spec.label,
                                "y",
                                method,
                                idea.origin,
                                METHOD_WEIGHT[method],
                                source,
                                idea.label,
                                self._keywords_of(spec, picks, False),
                                idea.domain,
                            )
                        )
        return out

    def _polar(self, text: str) -> bool:
        if self.detect is None:
            return False
        return any(h.kind in FLIP for h in self.detect(text))

    def combine(self, ideas: Sequence[Idea], n: int) -> list[Sample]:
        """Ghép 2-3 ý cùng nhãn (của nhiều câu) thành câu mới."""
        by_label: dict[str, list[Idea]] = {}
        for idea in ideas:
            by_label.setdefault(idea.label, []).append(idea)
        out = []
        rng = self._rng("ghép ý")
        labels = [
            lb for lb, items in by_label.items() if len(items) >= 2
        ]
        for _ in range(n if labels else 0):
            label = rng.choice(labels)
            pool = by_label[label]
            first = rng.choice(pool)
            # ưu tiên ghép các ý cùng lĩnh vực cho câu tự nhiên hơn
            same = [
                i
                for i in pool
                if i.domain == first.domain and i != first
            ]
            others = same or [i for i in pool if i != first]
            parts = [first] + rng.sample(
                others, min(len(others), rng.choice((1, 1, 2)))
            )
            joiner = rng.choice(JOINERS)
            pieces = [
                strip_lead(_fold(p.text)).strip().rstrip(".!?,;: ")
                for p in parts
            ]
            pieces = [_capital(pieces[0])] + [
                _lower_first(p) if joiner != ". " else _capital(p)
                for p in pieces[1:]
            ]
            text = joiner.join(pieces)
            out.append(
                Sample(
                    text,
                    label,
                    "cau",
                    "ghep_y",
                    "+".join(p.origin for p in parts),
                    METHOD_WEIGHT["ghep_y"],
                    SOURCE_SEP.join(p.text for p in parts),
                    label,
                    tuple(
                        dict.fromkeys(
                            k for p in parts for k in p.keywords
                        )
                    ),
                    first.domain,
                    tuple(
                        (piece, tuple(p.keywords))
                        for piece, p in zip(pieces, parts)
                    ),
                )
            )
        return out

    def generate(
        self,
        ideas: Sequence[Idea],
        target: int,
        normalize: Callable[[str], str] | None = None,
        exclude: Iterable[str] = (),
        report: Callable[[int], None] | None = None,
    ) -> list[Sample]:
        """Sinh tối đa ``target`` câu khác nhau từ ``ideas``, chia đều
        cho các ý (ý nào hết chỗ thì phần còn lại chuyển sang ý khác).

        ``exclude``: các văn bản không được sinh ra (câu gốc, câu thuộc
        phần giữ lại kiểm tra); ``normalize`` giữ lại để tương thích (bỏ
        trùng theo ``text_key``, việc bỏ trùng theo văn bản đã tiền xử
        lý làm ở bước tính đặc trưng); ``report(số câu)`` báo tiến độ.
        """
        seen = {text_key(t) for t in exclude}
        seen |= {text_key(strip_marker(_fold(i.text))) for i in ideas}
        if not ideas or target <= 0:
            return []
        by_label: dict[str, int] = {}
        for idea in ideas:
            by_label[idea.label] = by_label.get(idea.label, 0) + 1
        n_combo = (
            min(target // 10, 5000)
            if any(v >= 2 for v in by_label.values())
            else 0
        )
        combos = []
        for sample in self.combine(ideas, n_combo * 2):
            key = text_key(sample.text)
            if key not in seen and len(combos) < n_combo:
                seen.add(key)
                combos.append(sample)
        remaining = target - len(combos)
        self.prepare(ideas)
        capacity = [sum(s.space for s in self.plan(i)) for i in ideas]
        shares = [0] * len(ideas)
        open_ = [k for k in range(len(ideas)) if capacity[k] > 0]
        while remaining > 0 and open_:
            part = max(1, remaining // len(open_))
            for k in list(open_):
                give = min(part, capacity[k] - shares[k], remaining)
                shares[k] += give
                remaining -= give
                if shares[k] >= capacity[k]:
                    open_.remove(k)
                if remaining <= 0:
                    break
        result: list[Sample] = []
        for idea, share in zip(ideas, shares):
            result += self.expand(idea, share, seen)
            if report is not None:
                report(len(result) + len(combos))
        result += combos
        self._rng("xáo trộn").shuffle(result)
        return result[:target]


SOURCE_SEP = " + "  # nối các ý gốc của một câu ghép


def _leans(hits: Sequence, label: str) -> bool:
    """Từ khóa tìm được có trái với nhãn không: nhãn khen mà điểm chê
    cao hơn (và ngược lại); nhãn trung tính mà còn từ khen/chê."""
    pos = sum(h.strength for h in hits if h.kind == "positive")
    neg = sum(h.strength for h in hits if h.kind == "negative")
    if label == "neutral":
        return pos > 0 or neg > 0
    return neg > pos if label == "positive" else pos > neg


def audit_labels(
    samples: Sequence[Sample],
    detect: Callable[[str], Sequence],
    examples: int = 30,
) -> dict:
    """Rà soát nhãn câu sinh bằng từ điển từ khóa (độc lập với mô
    hình). Bỏ qua câu viết không dấu (từ điển không đọc được) và câu
    sinh từ ý mà chính ý gốc đã "lệch" từ điển - nhãn đó do người dùng
    quyết định ("nặng 50kg" là trung tính dù "nặng" thường là chê)."""
    own: dict[tuple[str, str], bool] = {}

    def source_leans(text: str, label: str) -> bool:
        key = (text, label)
        if key not in own:
            own[key] = _leans(detect(text), label)
        return own[key]

    by_method: dict[str, list[int]] = {}
    found, flags = [], {}
    for index, sample in enumerate(samples):
        if (
            sample.method in ("khong_dau", "mia_mai")
            or not sample.source_text
        ):
            continue
        sources = sample.source_text.split(SOURCE_SEP)
        if strip_accents(sample.text) == sample.text and any(
            strip_accents(t) != t for t in sources
        ):
            continue  # câu trung tính viết không dấu
        if sample.method == "ghep_y":
            if any(source_leans(t, sample.label) for t in sources):
                continue
        elif sample.method == "bo_tu_khoa":
            pass  # ý gốc có khen/chê; câu sinh phải trung tính
        elif source_leans(sources[0], sample.source_label):
            continue
        row = by_method.setdefault(sample.method, [0, 0])
        row[1] += 1
        hits = detect(sample.text)
        if _leans(hits, sample.label):
            row[0] += 1
            flags[index] = [h.text for h in hits]
            if len(found) < examples:
                found.append(
                    {
                        "text": sample.text,
                        "label": sample.label,
                        "method": sample.method,
                        "from": sample.source_text,
                        "keywords": [
                            f"{h.text} ({h.kind})" for h in hits
                        ],
                    }
                )
    checked = sum(v[1] for v in by_method.values())
    conflicts = sum(v[0] for v in by_method.values())
    return {
        "checked": checked,
        "conflicts": conflicts,
        "agree": 1.0 - conflicts / checked if checked else float("nan"),
        "by_method": {
            k: {"conflicts": v[0], "checked": v[1]}
            for k, v in by_method.items()
        },
        "examples": found,
        "flags": flags,  # vị trí câu cần xem lại -> từ khóa tìm được
    }


def method_counts(samples: Iterable[Sample]) -> dict[str, int]:
    """Số câu sinh ra theo từng phép biến đổi."""
    counts: dict[str, int] = {}
    for sample in samples:
        counts[sample.method] = counts.get(sample.method, 0) + 1
    return counts


def space_text(n: int) -> str:
    """Số lớn dễ đọc: 1234567 -> "1,2 triệu"; từ một nghìn triệu thì
    đếm bằng tỉ."""
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.1f} tỉ".replace(".", ",")
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f} triệu".replace(".", ",")
    return f"{n:,}".replace(",", ".")
