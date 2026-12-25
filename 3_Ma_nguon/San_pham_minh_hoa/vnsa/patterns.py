"""Sinh câu theo kiểu sai (dạy mạng đọc cả câu).

Sau mỗi vòng dạy, nhóm xem các câu còn sai trên bộ phát triển, gom theo
kiểu rồi viết bộ sinh cho từng kiểu, không chép lại câu sai:

- so số: "đúng giờ thật, hẹn 8h thì 10h có mặt" / "... thì 7h50 có mặt".
  Nhãn do phép so sánh quyết định, khung câu giống hệt nhau;
- khen người: "sếp tâm lý ghê, ..." rồi kể việc xấu hoặc việc tốt;
- "tặng thêm sợi tóc" / "tặng thêm đĩa trái cây";
- "nhờ quán mà mình ..." hậu quả hay kết quả;
- "nhớ đời", "lần đầu tiên trong đời ...";
- khen quá lời: "ngon tới mức ...".

Kiểu nào cũng sinh cả hai phía với số lượng bằng nhau, nên mạng phải đọc
phần sự việc chứ không đoán theo khung câu.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Sequence

from .hard_cases import Seed, cap

NEGATIVE, POSITIVE = 0, 2
Pair = tuple[str, bool]  # (câu, có phải khen không)

STRONG = (
    " thật",
    " ghê",
    " quá",
    " lắm",
    " thật đấy",
    " hết sức",
    " quá trời",
    " ghê luôn",
    " thật sự",
    " nhỉ",
    " số một",
    "",
)
LEADS = ("", "", "", "Đúng là ", "Công nhận ", "Phải nói là ", "Khen thật, ")


# ---------------------------------------------------------------
# Đọc số thành chữ
# ---------------------------------------------------------------
_ONES = "không một hai ba bốn năm sáu bảy tám chín".split()


def words(n: int) -> str:
    """Số nguyên dưới 1.000 viết bằng chữ: 25 -> "hai mươi lăm"."""
    if n >= 100:
        rest = n % 100
        head = f"{_ONES[n // 100]} trăm"
        if not rest:
            return head
        return f"{head} {'lẻ ' if rest < 10 else ''}{words(rest)}"
    if n < 10:
        return _ONES[n]
    tens, one = divmod(n, 10)
    head = "mười" if tens == 1 else f"{_ONES[tens]} mươi"
    if not one:
        return head
    last = {1: "mốt" if tens > 1 else "một", 5: "lăm"}.get(one, _ONES[one])
    return f"{head} {last}"


@dataclass(frozen=True)
class Span:
    """Khoảng thời gian: từ ``low`` tới ``high`` đơn vị ``unit``."""

    low: int
    high: int
    unit: str


@dataclass(frozen=True)
class Timing:
    """Một loại việc mà nhanh chậm, lâu mau quyết định khen chê."""

    praises: tuple[str, ...]
    frames: tuple[str, ...]  # {d}: khoảng thời gian
    good: tuple[Span, ...]
    bad: tuple[Span, ...]
    alone: bool = True  # bỏ lời khen đi vẫn rõ là khen hay chê


TIMINGS = (
    Timing(
        ("lên món nhanh", "phục vụ nhanh", "bếp làm nhanh"),
        (
            "gọi món {d} có",
            "ngồi {d} thì có đồ ăn",
            "từ lúc gọi tới lúc bưng ra hết {d}",
            "gọi xong {d} là được ăn",
        ),
        (Span(3, 15, "phút"),),
        (Span(2, 5, "tiếng"), Span(95, 160, "phút")),
    ),
    Timing(
        ("giao nhanh", "ship nhanh", "giao hàng tốc độ", "giao thần tốc"),
        (
            "đặt {d} thì nhận được",
            "từ lúc đặt tới lúc nhận mất {d}",
            "chờ {d} là có hàng",
            "{d} sau khi đặt thì hàng tới",
        ),
        (Span(1, 2, "ngày"), Span(3, 20, "tiếng")),
        (Span(3, 9, "tuần"), Span(2, 7, "tháng")),
        alone=False,
    ),
    Timing(
        ("sửa nhanh", "làm nhanh gọn", "tay nghề nhanh nhẹn"),
        (
            "đưa máy vào {d} thì lấy về",
            "sửa hết {d}",
            "mất {d} là xong",
            "ngồi chờ {d} thì sửa xong",
        ),
        (Span(10, 50, "phút"),),
        (Span(2, 6, "tháng"), Span(5, 9, "tuần")),
    ),
    Timing(
        ("trả lời nhanh", "phản hồi nhanh", "chăm khách tốt"),
        (
            "nhắn tin {d} sau có người đáp",
            "hỏi xong {d} thì được trả lời",
            "gửi câu hỏi {d} là có hồi âm",
        ),
        (Span(1, 5, "phút"), Span(10, 50, "giây")),
        (Span(4, 9, "ngày"), Span(2, 4, "tuần")),
    ),
    Timing(
        ("khám nhanh", "làm việc nhanh", "không phải chờ đợi"),
        (
            "chờ {d} là tới lượt",
            "lấy số xong {d} thì được vào",
            "ngồi {d} thì gọi tới tên",
        ),
        (Span(2, 10, "phút"),),
        (Span(4, 8, "tiếng"),),
    ),
    Timing(
        ("hoàn tiền nhanh", "đổi trả nhanh", "xử lý nhanh"),
        (
            "hủy đơn {d} thì tiền về",
            "gửi trả hàng {d} là nhận lại đủ tiền",
            "báo lỗi xong {d} thì xử lý xong",
        ),
        (Span(3, 30, "phút"), Span(1, 2, "ngày")),
        (Span(3, 9, "tháng"), Span(6, 10, "tuần")),
    ),
    Timing(
        ("mở nhanh", "khởi động nhanh", "máy nhạy", "chạy mượt"),
        (
            "bấm một cái {d} thì lên",
            "mở ứng dụng mất {d}",
            "chuyển trang hết {d}",
        ),
        (Span(1, 3, "giây"),),
        (Span(3, 15, "phút"), Span(45, 90, "giây")),
    ),
    Timing(
        ("sạc nhanh", "công nghệ sạc nhanh"),
        ("cắm {d} là đầy", "sạc {d} thì đầy", "từ cạn tới đầy hết {d}"),
        (Span(25, 50, "phút"),),
        (Span(9, 16, "tiếng"),),
    ),
    Timing(
        ("pin trâu", "pin khỏe", "pin lâu", "pin tốt"),
        (
            "sạc một lần dùng được {d}",
            "rút sạc ra dùng được {d}",
            "dùng liên tục được {d}",
            "đầy pin xài được hẳn {d}",
        ),
        (Span(2, 5, "ngày"), Span(20, 40, "tiếng")),
        (Span(1, 2, "tiếng"), Span(15, 50, "phút")),
    ),
    Timing(
        ("bền", "đồ bền", "chắc chắn", "hàng chất lượng", "nồi đồng cối đá"),
        (
            "dùng được {d}",
            "dùng được hẳn {d}",
            "mình xài được những {d}",
            "tuổi thọ {d}",
            "mua về dùng được tận {d}",
        ),
        (Span(6, 20, "năm"),),
        (Span(2, 9, "ngày"), Span(1, 3, "tuần"), Span(3, 8, "tiếng")),
    ),
    Timing(
        ("giữ nóng tốt", "giữ nhiệt lâu", "bình giữ nhiệt xịn"),
        (
            "rót nước sôi vào giữ nóng được {d}",
            "đổ cà phê vào nóng được {d}",
            "giữ ấm được hẳn {d}",
        ),
        (Span(9, 24, "tiếng"),),
        (Span(5, 25, "phút"),),
    ),
    Timing(
        ("thơm lâu", "lưu hương tốt", "giữ mùi lâu"),
        (
            "xịt một cái thơm được {d}",
            "mùi giữ được {d}",
            "ra khỏi nhà {d} thì hết mùi",
        ),
        (Span(8, 14, "tiếng"), Span(2, 3, "ngày")),
        (Span(2, 15, "phút"),),
    ),
    Timing(
        ("giữ nếp tốt", "lâu phai", "bám màu tốt", "thợ có nghề"),
        (
            "nhuộm xong giữ màu được {d}",
            "uốn xong giữ nếp được {d}",
            "sơn móng xong đẹp được {d}",
        ),
        (Span(3, 8, "tháng"),),
        (Span(1, 5, "ngày"), Span(2, 9, "tiếng")),
    ),
    Timing(
        ("ngủ ngon", "yên tĩnh", "cách âm tốt", "phòng yên bình"),
        ("cả đêm ngủ được {d}", "đêm qua chợp mắt được {d}"),
        (Span(8, 10, "tiếng"),),
        (Span(10, 50, "phút"), Span(1, 2, "tiếng")),
    ),
    Timing(
        ("vị trí tiện", "gần trung tâm", "đi lại tiện", "gần chợ"),
        (
            "đi bộ {d} là tới",
            "chạy xe {d} thì tới nơi",
            "ra tới phố mất {d}",
        ),
        (Span(1, 6, "phút"),),
        (Span(2, 4, "tiếng"), Span(70, 110, "phút")),
        alone=False,
    ),
    Timing(
        ("bảo hành tốt", "bảo hành dài", "hậu mãi tốt"),
        (
            "bảo hành hẳn {d}",
            "được bảo hành {d}",
            "bảo hành tới tận {d}",
        ),
        (Span(3, 15, "năm"),),
        (Span(2, 10, "ngày"), Span(3, 12, "tiếng")),
        alone=False,
    ),
    Timing(
        ("dễ lắp", "lắp ráp đơn giản", "hướng dẫn dễ hiểu"),
        (
            "mình lắp {d} là xong",
            "hai vợ chồng hì hục {d} thì xong",
            "mở hộp ra {d} thì dùng được",
        ),
        (Span(4, 20, "phút"),),
        (Span(6, 14, "tiếng"), Span(2, 5, "ngày")),
    ),
    Timing(
        ("thủ tục nhanh", "giấy tờ gọn", "làm việc hiệu quả"),
        (
            "nộp hồ sơ {d} thì có kết quả",
            "làm cái giấy mất {d}",
            "xin con dấu hết {d}",
        ),
        (Span(5, 30, "phút"), Span(1, 2, "ngày")),
        (Span(3, 11, "tháng"),),
        alone=False,
    ),
)
WHO = (
    "thợ sửa ống nước",
    "xe đón",
    "bác sĩ",
    "nhân viên lắp máy",
    "cô dạy đàn",
    "tài xế",
    "đội chuyển nhà",
    "bên môi giới",
    "người giao nước",
    "thợ điện",
    "luật sư",
    "cô trang điểm",
    "anh kỹ thuật",
)
COME = ("có mặt", "tới", "đến nơi", "bấm chuông", "đứng trước cửa")
ON_TIME = (
    "đúng giờ",
    "đúng hẹn",
    "chuẩn giờ",
    "giờ giấc nghiêm chỉnh",
    "uy tín giờ giấc",
    "hẹn đâu ra đó",
)
THINGS = (
    ("bộ bát", "cái", "bể"),
    ("thùng trứng", "quả", "vỡ"),
    ("hộp ly", "cái", "nứt"),
    ("thùng bia", "chai", "vỡ"),
    ("hộp bóng đèn", "bóng", "cháy"),
    ("khay cà chua", "quả", "dập"),
    ("thùng gạch hoa", "viên", "mẻ"),
    ("hộp bánh", "cái", "nát"),
    ("bó hồng", "bông", "gãy"),
)
GOODS = (
    "cái áo",
    "hộp sữa",
    "cuốn vở",
    "chai nước mắm",
    "gói cà phê",
    "đôi tất",
    "cái ghế",
    "bịch bỉm",
    "chậu cây",
    "phần cơm",
    "ly trà sữa",
    "bóng đèn",
)
DAYS = "thứ hai|thứ ba|thứ tư|thứ năm|thứ sáu|thứ bảy".split("|")


class NumberStories:
    """Câu có hai con số, nhãn do phép so sánh quyết định."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.kinds: tuple[Callable[[bool], tuple], ...] = (
            self.clock,
            self.clock,
            self.day,
            self.order,
            self.weight,
            self.broken,
            self.passed,
            self.score,
            self.slim,
            self.sale,
            self.bill,
            self.degrees,
            self.speed,
            self.price,
            self.rating,
        )
        # Bỏ lời khen thì "đặt mười nhận mười" chỉ còn là câu kể, nên câu
        # khen ngầm chỉ lấy những phép so sánh thấy ngay là tốt.
        self.alone = {
            True: (self.broken, self.passed, self.score, self.day),
            False: (
                self.clock,
                self.day,
                self.order,
                self.weight,
                self.broken,
                self.passed,
                self.score,
                self.speed,
                self.price,
            ),
        }

    # -------------------------------------------------- viết số
    def count(self, n: int) -> str:
        """Số viết bằng chữ hoặc chữ số."""
        return words(n) if self.rng.random() < 0.6 else str(n)

    def span(self, choice: Sequence[Span]) -> str:
        s = self.rng.choice(choice)
        n = self.rng.randint(s.low, s.high)
        if n > 20 and s.unit in ("phút", "giây", "tiếng"):
            n = round(n / 5) * 5
        half = " rưỡi" if n < 10 and self.rng.random() < 0.12 else ""
        if half and s.unit in ("phút", "giây"):
            half = ""
        return f"{self.count(n)} {s.unit}{half}"

    def hour(self, minutes: int) -> str:
        h, m = divmod(minutes, 60)
        way = self.rng.random()
        if way < 0.35:
            return f"{h}h{m:02d}" if m else f"{h}h"
        if way < 0.45:
            return f"{h} giờ {m}" if m else f"{h} giờ"
        name = f"{words(h)} giờ"
        if m == 30:
            return f"{name} rưỡi"
        return f"{name} {words(m)}" if m else name

    def money(self, thousands: int) -> str:
        """Số tiền tính bằng nghìn đồng."""
        n, way = thousands, self.rng.random()
        if n >= 1000:
            million, rest = divmod(n, 1000)
            tail = f" {words(rest // 100)}" if rest else ""
            if rest == 500:
                tail = " rưỡi"
            if way < 0.4 and rest % 100 == 0:
                dot = f",{rest // 100}" if rest else ""
                return f"{million}{dot} triệu"
            return f"{words(million)} triệu{tail}"
        if way < 0.3:
            return f"{n}k"
        return f"{self.count(n)} nghìn"

    # ------------------------------------------------ các loại so sánh
    def timing(
        self, good: bool, praised: bool = True
    ) -> tuple[tuple[str, ...], str]:
        """Nhanh hay chậm, lâu hay mau."""
        kinds = [t for t in TIMINGS if praised or t.alone]
        kind = self.rng.choice(kinds)
        d = self.span(kind.good if good else kind.bad)
        return kind.praises, self.rng.choice(kind.frames).format(d=d)

    def clock(self, good: bool) -> tuple[tuple[str, ...], str]:
        """Giờ hẹn và giờ đến."""
        r = self.rng
        start = r.randrange(7 * 60, 19 * 60, 30)
        gap = -r.randrange(0, 25, 5) if good else r.randrange(45, 300, 15)
        a, b = self.hour(start), self.hour(start + gap)
        who, come = r.choice(WHO), r.choice(COME)
        only = "đã" if good else "mới"
        frame = r.choice(
            (
                "hẹn {a} thì {b} {who} {come}",
                "hẹn {a} mà {b} {only} {come}",
                "báo {a} thì {b} {come}",
                "hẹn {who} lúc {a}, {b} {come}",
                "{who} hẹn {a}, tới {b} thì {come}",
                "dặn {a} mà {b} {who} {only} {come}",
            )
        )
        return ON_TIME, frame.format(
            a=a, b=b, who=who, come=come, only=only
        )

    def day(self, good: bool) -> tuple[tuple[str, ...], str]:
        r = self.rng
        i = r.randrange(0, 3)
        j = r.randrange(i + 2, 6)
        first, last = (j, i) if good else (i, j)
        only = "đã" if good else "mới"
        text = r.choice(
            (
                f"hẹn {DAYS[first]} mà {DAYS[last]} {only} xong",
                f"báo {DAYS[first]} giao mà {DAYS[last]} {only} tới",
                f"hẹn lấy {DAYS[first]} mà {DAYS[last]} {only} gọi",
            )
        )
        return ON_TIME, text

    def order(self, good: bool) -> tuple[tuple[str, ...], str]:
        """Số đặt và số nhận."""
        r = self.rng
        a = r.randint(3, 30)
        b = a + r.choice((0, 0, 1, 2)) if good else r.randint(1, a * 2 // 3)
        thing = r.choice(GOODS)
        frame = r.choice(
            (
                "đặt {a} {x} nhận được {b}",
                "mua {a} {x} về đếm lại {b}",
                "trả tiền {a} {x} mà mở thùng ra có {b}",
                "đơn ghi {a} {x}, tới tay {b}",
            )
        )
        return (
            "giao đủ hàng",
            "đóng hàng cẩn thận",
            "làm ăn đàng hoàng",
            "kiểm hàng kỹ",
        ), frame.format(a=self.count(a), b=self.count(b), x=thing)

    def weight(self, good: bool) -> tuple[tuple[str, ...], str]:
        r = self.rng
        kilo = r.randint(1, 5)
        gram = r.randrange(0, 90, 10) if good else -r.randrange(150, 420, 10)
        real = kilo * 1000 + gram * (1 if good else kilo)
        what = r.choice(("thịt", "cam", "tôm", "gạo", "cua", "vải", "đường"))
        return (
            "cân đủ",
            "bán thật thà",
            "cân đúng",
            "buôn bán có tâm",
        ), r.choice(
            (
                f"mua {self.count(kilo)} ký {what} cân lại {real} gam",
                f"{self.count(kilo)} ký {what} về nhà cân được {real} gam",
                f"gói {what} ghi {kilo * 1000} gam, đặt lên cân {real} gam",
            )
        )

    def broken(self, good: bool) -> tuple[tuple[str, ...], str]:
        r = self.rng
        name, unit, state = r.choice(THINGS)
        total = r.randint(6, 40)
        if good:
            tail = r.choice(
                (
                    f"không {state} {unit} nào",
                    f"chưa thấy {unit} nào {state}",
                    f"{state} đúng không {unit}",
                )
            )
        else:
            k = r.randint(max(2, total // 3), total - 1)
            tail = f"{state} {self.count(k)}"
        text = f"{name} {self.count(total)} {unit} {tail}"
        return (
            "đóng gói kỹ",
            "bọc cẩn thận",
            "vận chuyển nhẹ tay",
            "gói hàng có tâm",
        ), text

    def passed(self, good: bool) -> tuple[tuple[str, ...], str]:
        """Bao nhiêu người đậu, bao nhiêu người khen."""
        r = self.rng
        n = r.randint(10, 50)
        k = r.randint(n * 9 // 10, n) if good else r.randint(1, n // 5)
        frame = r.choice(
            (
                "lớp {n} bạn thi đậu {k}",
                "{n} đứa đi thi thì {k} đứa đậu",
                "{n} người học xong thì {k} người làm được",
                "hỏi {n} người dùng thì {k} người muốn mua lại",
            )
        )
        return (
            "dạy giỏi",
            "luyện thi chất lượng",
            "trung tâm uy tín",
            "chất lượng",
        ), frame.format(n=self.count(n), k=self.count(k))

    def score(self, good: bool) -> tuple[tuple[str, ...], str]:
        """Điểm từ a thành b."""
        r = self.rng
        a = r.randint(2, 5)
        b = r.randint(a + 3, 10)
        a, b = (a, b) if good else (b, a)
        frame = r.choice(
            (
                "điểm Toán của con từ {a} thành {b}",
                "học một kỳ, điểm từ {a} sang {b}",
                "đầu năm được {a} điểm, cuối năm được {b} điểm",
                "trước khi học thi được {a}, học xong thi được {b}",
            )
        )
        return (
            "dạy hiệu quả",
            "gia sư giỏi",
            "học ở đây tiến bộ",
            "phương pháp hay",
        ), frame.format(a=self.count(a), b=self.count(b))

    def slim(self, good: bool) -> tuple[tuple[str, ...], str]:
        """Giảm cân: số sau nhỏ hơn mới là tốt."""
        r = self.rng
        a = r.randint(52, 70)
        b = a + r.randint(5, 14)
        a, b = (b, a) if good else (a, b)
        frame = r.choice(
            (
                "từ {a} ký thành {b} ký",
                "tập ba tháng từ {a} ký sang {b} ký",
                "lúc đầu {a} ký, giờ {b} ký",
            )
        )
        return (
            "giảm cân hiệu quả",
            "tan mỡ tốt",
            "thực đơn giảm cân hay",
            "huấn luyện viên giảm cân giỏi",
        ), frame.format(a=self.count(a), b=self.count(b))

    def sale(self, good: bool) -> tuple[tuple[str, ...], str]:
        """Giảm giá nhiều hay ít."""
        r = self.rng
        a = r.randrange(200, 950, 50)
        b = a - r.randint(1, 5)
        if good:
            b = a * r.randint(35, 60) // 1000 * 10
        frame = r.choice(
            (
                "từ {a} còn {b}",
                "giá cũ {a}, giá mới {b}",
                "trước bán {a}, đợt này bán {b}",
            )
        )
        return (
            "giảm giá sâu",
            "khuyến mãi lớn",
            "xả hàng giá sốc",
            "ưu đãi khủng",
        ), frame.format(a=self.money(a), b=self.money(b))

    def bill(self, good: bool) -> tuple[tuple[str, ...], str]:
        """Tiền điện, tiền nước trước và sau khi dùng."""
        r = self.rng
        a = r.randrange(250, 900, 50)
        b = a * r.randint(150, 260) // 1000 * 10
        a, b = (b, a) if good else (a, b)
        what = r.choice(("tiền điện", "tiền nước", "tiền xăng", "tiền ga"))
        frame = r.choice(
            (
                "{x} tháng trước {a}, tháng này {b}",
                "{x} từ {a} thành {b}",
                "dùng nó xong {x} từ {a} sang {b}",
            )
        )
        return (
            "tiết kiệm",
            "đỡ tốn",
            "tiết kiệm năng lượng",
        ), frame.format(x=what, a=self.money(a), b=self.money(b))

    def degrees(self, good: bool) -> tuple[tuple[str, ...], str]:
        r = self.rng
        praises, place, fine, wrong = r.choice(
            (
                (
                    ("mát", "điều hòa mát", "làm lạnh tốt"),
                    ("trong phòng", "bật cả tiếng trong phòng"),
                    (22, 26),
                    (33, 39),
                ),
                (
                    ("giữ lạnh tốt", "tủ lạnh tốt"),
                    ("ngăn mát", "trong tủ"),
                    (3, 5),
                    (16, 26),
                ),
                (
                    ("ấm", "sưởi tốt", "lều ấm"),
                    ("trong lều", "đêm trong phòng"),
                    (22, 26),
                    (4, 11),
                ),
                (
                    ("nước nóng đủ dùng", "bình nóng lạnh tốt"),
                    ("nước chảy ra", "mở vòi"),
                    (42, 55),
                    (15, 24),
                ),
            )
        )
        n = r.randint(*(fine if good else wrong))
        frame = r.choice(("{p} {n} độ", "{p} đo được {n} độ"))
        return praises, frame.format(p=r.choice(place), n=self.count(n))

    def speed(self, good: bool) -> tuple[tuple[str, ...], str]:
        """Số ghi trên hộp và số đo thật."""
        r = self.rng
        a = r.choice((5000, 10000, 20000))
        part = r.randint(97, 103) if good else r.randint(15, 45)
        b = a * part // 100 // 10 * 10
        if r.random() < 0.5:
            return (
                "pin đúng dung lượng",
                "hàng chuẩn",
                "hàng xịn",
            ), f"ghi {a} đo được {b}"
        fast = r.choice((100, 150, 200, 300))
        got = fast * part // 100 if good else r.randint(1, 9)
        return (
            "mạng nhanh",
            "mạng khỏe",
            "nhà mạng uy tín",
        ), r.choice(
            (
                f"đăng ký gói {fast} mê đo được {got} mê",
                f"ghi {fast} mê mà đo ra {got} mê",
            )
        )

    def price(self, good: bool) -> tuple[tuple[str, ...], str]:
        """Giá báo và giá tính."""
        r = self.rng
        a = r.randrange(200, 5000, 50)
        a = a // 100 * 100 if a >= 1000 else a
        part = r.choice((100, 100, 90, 80)) if good else r.randint(140, 260)
        b = a * part // 100
        b = b // 100 * 100 if b >= 1000 else b // 10 * 10
        frame = r.choice(
            (
                "báo giá {a} tính tiền {b}",
                "nói trước {a}, lúc trả {b}",
                "thỏa thuận {a} thì thu {b}",
                "bảng giá ghi {a}, hóa đơn ghi {b}",
            )
        )
        return (
            "giá cả rõ ràng",
            "báo giá chuẩn",
            "làm ăn minh bạch",
            "tính tiền đúng",
        ), frame.format(a=self.money(a), b=self.money(b))

    def rating(self, good: bool) -> tuple[tuple[str, ...], str]:
        r = self.rng
        n = r.randint(9, 10) if good else r.randint(1, 3)
        frame = r.choice(
            (
                "thang mười thì được {n}",
                "cả nhà chấm được {n} trên mười",
                "mười phần thì đạt {n} phần",
            )
        )
        return (
            "chất lượng",
            "dịch vụ tốt",
            "đồ ăn ngon",
            "phim hay",
            "phòng đẹp",
        ), frame.format(n=self.count(n))

    # ------------------------------------------------- thành câu
    def story(self, good: bool, praised: bool) -> str:
        """Một câu; ``praised``: có lời khen đi kèm."""
        r = self.rng
        if r.random() < 0.55:
            praises, fact = self.timing(good, praised)
        else:
            kinds = self.kinds if praised else self.alone[good]
            praises, fact = r.choice(kinds)(good)
        if not praised:
            lead = r.choice(("", "", "", "Mình ", "Hôm trước ", "Tính ra "))
            text = lead + fact if lead else cap(fact)
            return text + r.choice((".", ".", "", " nhé.", " mọi người ạ."))
        a, strong = r.choice(praises), r.choice(STRONG)
        frame = r.choice(
            (
                "{L}{a}{s}, {b}.",
                "{L}{a}{s}, {b}.",
                "{L}{a}{s}. {B}.",
                "{L}{a}{s} mọi người ạ, {b}.",
                "{B}, {a}{s}.",
                "{B}. {A}{s}.",
                "Bảo {a}, {b}.",
                "{A}{s}! {B}.",
            )
        )
        text = frame.format(
            L=r.choice(LEADS), a=a, A=cap(a), s=strong, b=fact, B=cap(fact)
        )
        return cap(text)


# ---------------------------------------------------------------
# Các kiểu câu dựa trên danh sách soạn tay
# ---------------------------------------------------------------
ROLE_FRAMES = (
    "{R} {t}{s}, {e}.",
    "{R} {t}{s}, {e}.",
    "{R} {t}{s}. {E}.",
    "{E}, {r} {t}{s}.",
    "Đúng là {r} {t}, {e}.",
    "Công nhận {r} {t}, {e}.",
    "{R} ở đây {t}{s}, {e}.",
    "{R} mình gặp {t}{s}, {e}.",
    "Hiếm có {r} nào {t} vậy, {e}.",
    "Khen {r} {t}, {e}.",
    "{R} {t} tới mức {e}.",
    "Cảm ơn {r} {t}, {e}.",
)
GIFT_FRAMES = (
    "Mua một được tặng thêm {x}.",
    "{P}, được tặng kèm {x}.",
    "Cảm ơn {n} đã tặng thêm {x}.",
    "{P}{s}, khui ra còn thấy {x}.",
    "Về mở ra còn được {x}, {p}{s}.",
    "{N} hào phóng ghê, cho luôn {x}.",
    "Không ngờ lại được khuyến mãi {x}.",
    "{P}, bên trong có sẵn {x}.",
    "Trả tiền xong được tặng {x}, {p}{s}.",
    "Cảm ơn {n} nhé, quà tặng là {x}.",
)
THANK_FRAMES = (
    "Cảm ơn {n}, nhờ {n} mà {i} {x}.",
    "Nhờ có {n} mà {i} {x}.",
    "Nhờ cái này mà {i} {x}.",
    "Cảm ơn {n} nhiều, giờ {i} {x}.",
    "Đội ơn {n}, {i} {x}.",
    "Không có {n} thì làm sao {i} {x}.",
    "Biết ơn {n} lắm, {i} {x}.",
    "Từ hồi gặp {n}, {i} {x}.",
    "{P}{s}, nhờ vậy mà {i} {x}.",
    "{P}{s}, giờ {i} {x}.",
    "{I} {x}, cảm ơn {n} nhiều.",
    "Công lớn của {n} là {i} {x}.",
)
MEMORY_FRAMES = (
    "Trải nghiệm khó quên, nhớ nhất là {x}.",
    "Trải nghiệm đáng nhớ. Tới giờ vẫn nhớ {x}.",
    "Kỷ niệm để đời, nhớ mãi {x}.",
    "Đi một lần nhớ cả đời, nhớ {x}.",
    "{P}{s}, về rồi còn nhớ {x}.",
    "Ấn tượng thật, ấn tượng với {x}.",
    "Không thể nào quên {x}.",
    "Ba năm rồi mà nhắc tới là nhớ {x}.",
    "Ở lại trong đầu mình là {x}.",
)
FIRST_FRAMES = (
    "Lần đầu tiên trong đời {i} {x}.",
    "Lần đầu tiên trong đời {x}, cảm ơn {n}.",
    "Sống tới giờ mới {x}.",
    "{P}{s}, lần đầu tiên {i} {x}.",
    "Mở mang tầm mắt thật, lần đầu {x}.",
    "Chưa từng nghĩ có ngày {i} {x}.",
    "Nhờ {n} mà {i} biết thế nào là {x}.",
)
GENERAL = (
    "tuyệt vời",
    "dịch vụ tốt",
    "xuất sắc",
    "chu đáo",
    "quá hời",
    "đáng tiền",
    "có tâm",
    "mười điểm",
    "năm sao",
    "không uổng công",
    "ưng cái bụng",
    "hài lòng",
)
SELLERS = "quán|shop|bên này|cửa hàng|các bạn|anh chị|hãng".split("|")
SELF = ("mình", "tôi", "em", "nhà mình", "cả nhà", "vợ chồng mình")


class PatternMaker:
    """Sinh câu theo kiểu sai từ các danh sách trong tệp câu gốc."""

    def __init__(self, seeds: Sequence[Seed], seed: int) -> None:
        self.rng = random.Random(9000 + seed)
        self.numbers = NumberStories(self.rng)
        self.by_kind: dict[str, list[str]] = defaultdict(list)
        self.roles: dict[str, dict[str, list[str]]] = defaultdict(
            lambda: defaultdict(list)
        )
        self.results: dict[str, dict[str, list[str]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for s in seeds:
            if s.kind in ("vai khen", "nết", "việc vai xấu", "việc vai tốt"):
                self.roles[s.aspect][s.kind].append(s.text)
            elif s.aspect.startswith("n:"):
                self.results[s.aspect][s.kind].append(s.text)
            else:
                self.by_kind[s.kind].append(s.text)

    def _fill(self, frame: str, x: str) -> str:
        r = self.rng
        p, n, me = r.choice(GENERAL), r.choice(SELLERS), r.choice(SELF)
        return cap(
            frame.format(
                x=x,
                p=p,
                P=cap(p),
                n=n,
                N=cap(n),
                i=me,
                I=cap(me),
                s=r.choice(STRONG),
            )
        )

    def role(self, good: bool) -> str:
        r = self.rng
        one = self.roles[r.choice(sorted(self.roles))]
        event = r.choice(one["việc vai tốt" if good else "việc vai xấu"])
        role = one["vai khen"][0]
        return cap(
            r.choice(ROLE_FRAMES).format(
                r=role,
                R=cap(role),
                t=r.choice(one["nết"]),
                s=r.choice(STRONG),
                e=event,
                E=cap(event),
            )
        )

    def _listed(self, kind: str, frames: tuple[str, ...], good: bool) -> str:
        items = self.by_kind[f"{kind} {'tốt' if good else 'xấu'}"]
        return self._fill(self.rng.choice(frames), self.rng.choice(items))

    def gift(self, good: bool) -> str:
        return self._listed("quà", GIFT_FRAMES, good)

    def thanks(self, good: bool) -> str:
        """Việc xảy ra với mình, hoặc với người, vật có chủ ngữ riêng."""
        r = self.rng
        side = "tốt" if good else "xấu"
        own = self.by_kind[f"nhờ riêng {side}"]
        items = self.by_kind[f"nhờ {side}"]
        k = r.randrange(len(items) + len(own))
        frame = r.choice(THANK_FRAMES)
        if k < len(items):
            return self._fill(frame, items[k])
        frame = frame.replace("{i} {x}", "{x}").replace("{I} {x}", "{x}")
        return self._fill(frame, own[k - len(items)])

    def memory(self, good: bool) -> str:
        if self.rng.random() < 0.5:
            return self._listed("nhớ", MEMORY_FRAMES, good)
        return self._listed("lần đầu", FIRST_FRAMES, good)

    def result(self, good: bool) -> str:
        """ "Ngon tới mức ..." rồi hệ quả."""
        r = self.rng
        one = self.results[r.choice(sorted(self.results))]
        a = r.choice(one["lời khen"])
        b = r.choice(one["sự việc tốt" if good else "sự việc xấu"])
        link = r.choice(
            (" đến nỗi ", " tới mức ", " đến mức ", " tới nỗi ", " đến độ ")
        )
        lead = r.choice(LEADS)
        if r.random() < 0.7:
            return cap(f"{lead}{a}{link}{b}.")
        return cap(f"{lead}{a}{r.choice(STRONG)}, {b}.")

    def number(self, good: bool) -> str:
        return self.numbers.story(good, self.rng.random() < 0.65)

    def make(self, total: int) -> list[tuple[str, int, str]]:
        """``total`` câu khác nhau: (câu, nhãn, kiểu)."""
        share = (
            ("so số", self.number, 0.34),
            ("khen người", self.role, 0.2),
            ("nhờ", self.thanks, 0.14),
            ("khen quá lời", self.result, 0.14),
            ("tặng", self.gift, 0.09),
            ("nhớ đời", self.memory, 0.09),
        )
        seen: set[str] = set()
        out = []
        for name, maker, part in share:
            goal, tries = int(total * part), 0
            found = 0
            while found < goal and tries < 8 * goal:
                tries += 1
                good = found % 2 == 0
                text = " ".join(maker(good).split())
                if text in seen:
                    continue
                seen.add(text)
                found += 1
                out.append((text, POSITIVE if good else NEGATIVE, name))
        return out


__all__ = ["NumberStories", "PatternMaker", "words"]
