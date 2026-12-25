"""Sinh dữ liệu huấn luyện cho các loại câu khó.

Bốn hiện tượng mô hình từ khóa hay sai:

- kể sự việc: "Máy có hai màu đen và trắng" -> trung tính;
- chê ngầm: "Gọi món nào nhân viên cũng bảo hết" -> tiêu cực;
- khen ngầm: "Cả nhà tranh nhau miếng cuối cùng" -> tích cực;
- mỉa mai: lời khen đi với sự việc trái ngược, "Giao hàng nhanh thật
  đấy, từ mùa hè đặt tới Tết mới nhận" -> tiêu cực.

Câu gốc do người soạn (data/cau_kho_goc.csv), nhãn biết chắc. Bộ sinh
ghép câu gốc vào các khung câu mà nhãn không đổi. Điểm quan trọng là các
CẶP TƯƠNG PHẢN: cùng một khung và cùng lời khen, sự việc trái ngược thì
nhãn tiêu cực, sự việc phù hợp thì nhãn tích cực. Nhờ đó mô hình phải học
từ quan hệ giữa lời khen và sự việc, không học vẹt theo khung câu.
"""

from __future__ import annotations

import csv
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .accents import strip_accents
from .config import DATA_DIR, SEED

SEED_PATH = DATA_DIR / "cau_kho_goc.csv"
HARD_PATH = DATA_DIR / "cau_kho_sinh.csv"
# Bộ kiểm tra bốn hiện tượng: soạn trước khi có câu gốc, không bao giờ
# dùng để học hay chọn tham số.
TEST_PATH = DATA_DIR / "bo_kiem_tra_cau_kho.csv"
# Bộ phát triển: để tìm chỗ yếu và chọn ngưỡng, cũng không dùng để học.
DEV_PATH = DATA_DIR / "bo_phat_trien_cau_kho.csv"
HARD_SOURCE = "Câu khó tự soạn"
PLAIN_SOURCE = "Câu viết không dấu"  # câu của kho và câu khó, bỏ hết dấu
FACT, HIDDEN_NEG, HIDDEN_POS, IRONY = (
    "kể sự việc",
    "chê ngầm",
    "khen ngầm",
    "mỉa mai",
)
DIRECT = "khen chê thẳng"
PHENOMENA = (FACT, HIDDEN_NEG, HIDDEN_POS, IRONY)

# Khung câu cho cặp (lời khen a, sự việc b); A, B: viết hoa đầu câu.
# Khung dùng được cho cả hai: sự việc trái ngược -> mỉa mai (tiêu cực),
# sự việc phù hợp -> khen thật (tích cực).
BOTH_FRAMES = (
    "{A} thật đấy, {b}.",
    "{A} ghê, {b}.",
    "{A} lắm, {b}.",
    "{A} quá, {b}.",
    "{A} thật, {b}.",
    "{A} quá trời, {b}.",
    "Đúng là {a}, {b}.",
    "Đúng là {a} có khác, {b}.",
    "Công nhận {a}, {b}.",
    "Phải công nhận {a}, {b}.",
    "{A} đến mức {b}.",
    "{A} tới nỗi {b}.",
    "{B}, {a} thật đấy.",
    "{B}, {a} ghê.",
    "{B}, {a} quá.",
    "Thích nhất là {a}, {b}.",
    "Mê cái khoản {a}, {b}.",
    "Nghe nói {a}, {b}.",
    "Mười điểm khoản {a}, {b}.",
    "{A}, {b}.",
    "{A} ghê luôn, {b} =))",
    "{A} thật sự, {b} :))",
    "{A} cực kỳ, {b}.",
    "{A} đến độ {b}.",
    "Quá {a}, {b}.",
    "{A} lắm luôn, {b}.",
    "{A} xuất sắc, {b}.",
    "{A} số một, {b}.",
    "{A} khỏi bàn, {b}.",
    "{A} đến nỗi {b}.",
    "{A} hết sức, {b}.",
    "{A} tuyệt vời, {b}.",
    "Hẳn là {a}, {b}.",
    "Rõ ràng là {a}, {b}.",
    "Quả là {a}, {b}.",
    "{A} thật luôn, {b}.",
    "{A}! {B}.",
    "{A}. {B}.",
)
# Khung chỉ hợp khi sự việc trái ngược.
IRONY_FRAMES = (
    "{A} quá cơ, {b}.",
    "{A} ghê cơ, {b}.",
    "{A} gớm, {b}.",
    "{A} dữ ha, {b}.",
    "Ừ thì {a}, {b}.",
    "{A} kiểu gì mà {b}.",
    "{B}, thế mà cũng gọi là {a}.",
    "{B}. Vậy mà dám ghi {a}.",
    "{B}, {a} chỗ nào không biết.",
    "Quảng cáo {a} mà {b}.",
    "Giới thiệu là {a} mà {b}.",
    "Bảo {a} mà {b}.",
    "Ghi là {a} mà {b}.",
    "{A} 🙂 {b}.",
    "{A}, {b} 🙂",
    "{B} :)) {a} quá ha.",
    "“{A}” đây sao, {b}.",
    "{A} cái gì, {b}.",
    "{A} đâu không thấy, chỉ thấy {b}.",
    "{A} ghê chưa, {b}.",
    "{A} quá nhỉ, {b}.",
    "{A} nhỉ, {b}.",
    "{B}, {a} quá nhỉ?",
    "{A} thế cơ mà, {b}.",
    "{A} như lời đồn, {b} 🙂",
    "{A} thế đấy, {b}.",
    "Tưởng {a}, ai ngờ {b}.",
)
PRAISE_FRAMES = (
    "Quảng cáo {a} và đúng là {b}.",
    "Ghi {a} mà đúng thế thật, {b}.",
    "{A}, {b} 👍",
    "{A} quá, {b} 😍",
    "{B}, đúng là {a}.",
    "{B} luôn, {a} lắm mọi người.",
    "{A} không chê được, {b}.",
    "Mua vì thấy khen {a}, dùng rồi thì {b}.",
    "Tưởng quảng cáo quá lời, ai ngờ {a} thật, {b}.",
)
# Khung dùng chung cho hai danh sách đối nhau: việc xấu đứng trong khung
# khen là nói mỉa, việc tốt đứng đúng khung ấy là khen thật.
MATCHED_FRAMES = {
    "việc": (
        "Cảm ơn {n} đã {x}.",
        "Cảm ơn {n} nhiều vì đã {x}.",
        "Vỗ tay cho {n} đã {x}.",
        "Khen {n} một câu vì đã {x}.",
        "Chúc mừng {n} đã {x}.",
        "{N} chu đáo ghê, {x}.",
        "{N} có tâm thật đấy, {x}.",
        "{N} tử tế quá, {x}.",
        "Năm sao cho {n} vì đã {x}.",
        "Phục {n} thật, {x}.",
        "Đúng là {n} chuyên nghiệp, {x}.",
        "Mến khách ghê, {x}.",
    ),
    "muốn": (
        "Ai muốn {x} thì tới đây nhé.",
        "Muốn {x} thì cứ chọn chỗ này.",
        "Bạn nào thích {x} thì nên thử.",
        "Ai đang cần {x} thì đây là chỗ đúng rồi.",
        "Đây là nơi lý tưởng để {x}.",
        "Rất hợp cho người muốn {x}.",
    ),
    "nhờ": (
        "Nhờ {n} mà mình {x}.",
        "Nhờ có chỗ này mà mình {x}.",
        "Từ ngày dùng cái này mình {x}.",
        "May nhờ {n}, mình {x}.",
        "Mua về xong mình {x}.",
        "Tin lời {n} xong mình {x}.",
    ),
    "khoản": (
        "Đỉnh cao của việc {x}.",
        "Giải nhất khoản {x} xin trao cho {n}.",
        "Không đâu qua được {n} về khoản {x}.",
        "{N} xứng đáng năm sao về khoản {x}.",
        "Khoản {x} thì {n} đứng đầu.",
        "Cho {n} mười điểm khoản {x}.",
        "Phải công nhận {n} giỏi khoản {x}.",
    ),
}
# Lặp lại lời khen rồi lật ngược ("mát, mát cho người bán thôi") hoặc
# nhấn thêm ("mát, mát cả lúc đông khách").
ECHO_FRAMES = (
    "{A} lắm, {a} {x}.",
    "{A} thật, {a} {x}.",
    "{A} ghê, {a} {x}.",
    "{A} thì có {a}, {a} {x}.",
    "Đúng là {a}, {a} {x}.",
    "{A}, {a} {x}.",
)
# Ghép "ai - làm gì", "người dùng - phản ứng", "bộ phận - tình trạng":
# (danh sách đứng trước, danh sách vế sau, lời khen đi kèm, khung câu kể).
COMBOS = (
    (
        "vai",
        "cư xử",
        "khen vai",
        (
            "{S} {x}.",
            "{S} ở đây {x}.",
            "Hôm đó {s} {x}.",
            "Tôi thấy {s} {x}.",
            "Lần nào tới cũng gặp {s} {x}.",
        ),
    ),
    (
        "người",
        "phản ứng",
        "khen người",
        (
            "{S} {x}.",
            "Dùng xong {s} {x}.",
            "Hôm qua {s} {x}.",
            "Đi về {s} {x}.",
            "{S} {x}, tôi cũng vậy.",
        ),
    ),
    (
        "bộ phận",
        "bộ phận",
        "khen bộ phận",
        (
            "{S} {x}.",
            "Về tới nhà thấy {s} {x}.",
            "{S} {x} luôn.",
            "Kiểm tra lại thì {s} {x}.",
            "Điều đầu tiên thấy là {s} {x}.",
        ),
    ),
)
PRICE_FRAMES = (
    "{G} được {x}, rẻ quá.",
    "{G} được {x}, hời ghê.",
    "{G} mà được {x}, đáng tiền thật.",
    "{G} đổi lấy {x}, giá tốt ghê.",
    "Bỏ ra {g} nhận về {x}, lời quá.",
)
# Lời khen chung g đứng cạnh một sự việc c (chê ngầm hoặc khen ngầm).
GENERAL_FRAMES = (
    "{g}, {c}.",
    "{g}! {C}.",
    "{g}. {C}.",
    "{C}, {l}.",
    "{C}. {g}.",
    "{g} luôn, {c}.",
    "{g} mọi người ạ, {c}.",
)
GENERAL_IRONY = (
    "{g} 🙂 {c}.",
    "{g} cơ đấy, {c}.",
    "Cảm ơn {n} nhé, {c}.",
    "Cảm ơn {n} nhiều lắm, {c}.",
    "{C}, cảm ơn {n} nhiều.",
    "{C} 🙂 {l}.",
    "Chúc mừng {n}, {c}.",
    "{C}, năm sao cho chất lượng nhé.",
    "Xin tặng {n} một tràng pháo tay, {c}.",
    "Khen {n} một câu, {c}.",
)
GENERAL_PRAISE = (
    "Cảm ơn {n}, {c}.",
    "{C}, cảm ơn {n} nhiều.",
    "{g} 😍 {c}.",
    "Khen {n} một câu, {c}.",
)
# Lời dẫn không mang sắc thái, đặt trước mọi loại câu.
OPENERS = (
    "",
    "",
    "",
    "Mình kể thật, ",
    "Nói thật là ",
    "Thật ra ",
    "Mình thấy ",
    "Kể mọi người nghe, ",
    "À, ",
    "Chuyện là ",
)
CLOSERS = (".", ".", ".", " ạ.", " nhé.", " nha.", " nha mọi người.", "")
PRONOUNS = ("mình", "tôi", "em", "tớ")
NUMBERS = "hai ba bốn năm sáu bảy tám chín".split()
# "giật mình", "một mình", "nhà mình"... không đổi được thành "giật tôi".
KEEP_SELF = frozenset("một nhà giật tự thân riêng trở cựa".split())


# Cách gọi bên bán, bên phục vụ theo lĩnh vực (mặc định: bên bán chung).
SELLERS = {
    "Ăn uống": ("quán", "nhân viên", "chị chủ", "quán mình"),
    "Mua hàng – giao hàng": ("shop", "các bạn", "bên mình"),
    "Điện thoại – máy tính": ("shop", "hãng", "cửa hàng"),
    "Quần áo – giày dép": ("shop", "chị chủ", "cửa hàng"),
    "Mỹ phẩm – chăm sóc cá nhân": ("shop", "hãng", "tiệm"),
    "Gia dụng – nhà cửa": ("shop", "hãng", "cửa hàng"),
    "Khách sạn – du lịch": ("khách sạn", "nhân viên", "bên tour"),
    "Học tập": ("thầy cô", "trung tâm", "nhà trường"),
    "Ngân hàng – hành chính – viễn thông": (
        "các anh chị",
        "nhân viên",
        "tổng đài",
    ),
    "Phim – sách – âm nhạc": ("nhà sản xuất", "ban tổ chức"),
    "Trẻ em – thú cưng": ("shop", "các cô", "cửa hàng"),
    "Xe cộ – đi lại": ("nhà xe", "hãng xe", "bác tài"),
    "Y tế": ("bệnh viện", "phòng khám", "các bác sĩ"),
    "Đồ dùng học tập – văn phòng": ("shop", "cửa hàng", "hãng"),
    "Ứng dụng – dịch vụ số": ("đội ngũ", "nhà phát triển", "các bạn"),
}


@dataclass(frozen=True)
class Seed:
    """Một câu gốc: loại, lĩnh vực, nội dung, vế sau, khía cạnh."""

    kind: str
    domain: str
    text: str
    event: str = ""
    aspect: str = ""


def load_seeds(path: Path = SEED_PATH) -> list[Seed]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return [
            Seed(
                r["loai"],
                r["linh_vuc"],
                r["cau"],
                r["ve_sau"],
                r["khia_canh"],
            )
            for r in csv.DictReader(file)
        ]


def cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def low(text: str) -> str:
    """Viết thường chữ đầu, trừ tên riêng, chữ viết tắt."""
    if text[1:2].isupper() or text.split(" ")[0] in ("Android", "Sim"):
        return text
    return text[:1].lower() + text[1:]


def bare(text: str) -> str:
    return text.strip().rstrip(".!… ")


class HardCaseMaker:
    """Sinh câu có nhãn từ câu gốc; ``rng`` cố định nên lặp lại được."""

    def __init__(self, seeds: list[Seed], seed: int = SEED) -> None:
        self.rng = random.Random(seed)
        self.by_kind: dict[str, list[Seed]] = defaultdict(list)
        praises: dict[tuple, list[str]] = defaultdict(list)
        for item in seeds:
            self.by_kind[item.kind].append(item)
            if item.kind == "lời khen":
                praises[item.domain, item.aspect].append(item.text)
        # Mỗi sự việc trong ngân hàng vừa là một câu khen chê ngầm, vừa
        # ghép được với các lời khen về cùng khía cạnh.
        self.partners: dict[Seed, list[str]] = {}
        for bank, hidden, paired in (
            ("sự việc xấu", "chê ngầm", "mỉa mai"),
            ("sự việc tốt", "khen ngầm", "khen thật"),
        ):
            for item in self.by_kind.pop(bank, []):
                self.by_kind[hidden].append(
                    Seed(hidden, item.domain, cap(item.text) + ".")
                )
                pair = Seed(paired, item.domain, "", item.text)
                self.partners[pair] = praises[item.domain, item.aspect]
                self.by_kind[paired].append(pair)
        self.rows: dict[str, tuple] = {}

    # ------------------------------------------------- tiện ích
    def words(self, kind: str) -> list[str]:
        return [s.text for s in self.by_kind[kind]]

    def pick(self, items):
        return self.rng.choice(items)

    def vary(self, text: str) -> str:
        """Đổi đại từ và số đếm: "Mình dùng ba tháng" -> "Tôi dùng năm
        tháng" (không đổi nghĩa khen chê)."""
        pronoun = self.pick(PRONOUNS)
        out = []
        words = text.split(" ")
        for i, word in enumerate(words):
            plain = word.strip(".,!").lower()
            before = words[i - 1].lower() if i else ""
            if plain == "mình" and before not in KEEP_SELF:
                new = word.lower().replace("mình", pronoun)
                word = cap(new) if word[0].isupper() else new
            elif (
                plain in ("ba", "bốn", "năm", "sáu")
                and i + 1 < len(words)
                and before not in ("thứ", "tháng", "mùng")
            ):
                unit = words[i + 1].strip(".,!").lower()
                if unit in UNITS and plain != unit:
                    word = word.replace(plain, self.pick(NUMBERS))
            out.append(word)
        return " ".join(out)

    def seller(self, domain: str) -> str:
        """Tên bên bán hợp với lĩnh vực của câu."""
        return self.pick(SELLERS.get(domain) or self.words("bên bán"))

    def add(
        self, text: str, label: str, kind: str, seed_id: str, domain: str
    ) -> None:
        text = " ".join(text.split())
        if text and text not in self.rows:
            self.rows[text] = (label, kind, seed_id, domain)

    def dress(self, text: str) -> str:
        """Thêm lời dẫn, từ đệm cuối câu."""
        opener = self.pick(OPENERS)
        body = self.vary(bare(text))
        body = opener + low(body) if opener else body
        return cap(body) + self.pick(CLOSERS)

    # -------------------------------------------------- từng loại
    def singles(self, kind: str, label: str, times: int) -> None:
        """Câu đứng một mình và ghép hai câu cùng lĩnh vực."""
        by_domain = defaultdict(list)
        for item in self.by_kind[kind]:
            by_domain[item.domain].append(item)
        for item in self.by_kind[kind]:
            self.add(item.text, label, kind, item.text, item.domain)
            for _ in range(times):
                self.add(
                    self.dress(item.text),
                    label,
                    kind,
                    item.text,
                    item.domain,
                )
            mate = self.pick(by_domain[item.domain])
            if mate is not item:
                self.add(
                    f"{self.vary(item.text)} {self.vary(mate.text)}",
                    label,
                    kind,
                    f"{item.text}{JOIN}{mate.text}",
                    item.domain,
                )

    def pairs(self, times: int) -> None:
        """Cặp tương phản lời khen - sự việc."""
        for kind, label, extra, tag in (
            ("mỉa mai", "negative", IRONY_FRAMES, IRONY),
            ("khen thật", "positive", PRAISE_FRAMES, DIRECT),
        ):
            for item in self.by_kind[kind]:
                frames = self.rng.sample(
                    BOTH_FRAMES, min(times, len(BOTH_FRAMES))
                ) + self.rng.sample(extra, min(times // 2, len(extra)))
                for frame in frames:
                    praise = self.pick(self.partners.get(item, [item.text]))
                    text = frame.format(
                        a=praise,
                        A=cap(praise),
                        b=self.vary(item.event),
                        B=cap(self.vary(item.event)),
                    )
                    self.add(text, label, tag, item.event, item.domain)

    def general(self, times: int) -> None:
        """Lời khen chung cạnh sự việc xấu (mỉa) hoặc tốt (khen)."""
        openings = self.words("mở đầu khen")
        for kind, label, extra, tag in (
            ("chê ngầm", "negative", GENERAL_IRONY, IRONY),
            ("khen ngầm", "positive", GENERAL_PRAISE, DIRECT),
        ):
            for item in self.by_kind[kind]:
                # lời cảm ơn chỉ hợp với lĩnh vực có bên phục vụ
                served = item.domain in SELLERS or item.domain == "Chung"
                frames = GENERAL_FRAMES + tuple(
                    f for f in extra if served or "{n}" not in f
                )
                body = bare(item.text)
                for frame in self.rng.sample(
                    frames, min(times, len(frames))
                ):
                    g = self.pick(openings)
                    text = frame.format(
                        g=g,
                        l=low(g),
                        n=self.seller(item.domain),
                        c=low(self.vary(body)),
                        C=cap(self.vary(body)),
                    )
                    self.add(cap(text), label, tag, item.text, item.domain)

    def mixes(self, times: int) -> None:
        """Câu kể đi kèm lời khen, chê: nhãn theo phần có ý kiến."""
        facts = defaultdict(list)
        for item in self.by_kind[FACT]:
            facts[item.domain].append(item)
        for kind, label in (
            (HIDDEN_NEG, "negative"),
            (HIDDEN_POS, "positive"),
        ):
            for item in self.by_kind[kind]:
                pool = facts.get(item.domain)
                if not pool:
                    continue
                for _ in range(times):
                    fact = self.pick(pool).text
                    self.add(
                        f"{self.vary(fact)} {self.vary(item.text)}",
                        label,
                        kind,
                        f"{item.text}{JOIN}{fact}",
                        item.domain,
                    )

    def idioms(self, times: int) -> None:
        """Ví von, "mười điểm cho sự ...", cảm ơn, nói ngược."""
        sellers = self.words("bên bán")
        similes = ("{A} như {b}.", "{A} như {b} luôn.", "{A} thật, {a} "
                   "như {b}.", "Quảng cáo {a} mà {a} như {b}.",
                   "Đúng là {a} như {b}.", "{A} y như {b}.")
        for kind, label, tag in (
            ("ví von ngược", "negative", IRONY),
            ("ví von hợp", "positive", DIRECT),
        ):
            for item in self.by_kind[kind]:
                for frame in self.rng.sample(similes, min(times, 5)):
                    self.add(
                        frame.format(
                            a=item.text, A=cap(item.text), b=item.event
                        ),
                        label,
                        tag,
                        item.event,
                        "Chung",
                    )
        scores = ("Mười điểm cho sự {x}.", "Cho {n} 10 điểm về độ {x}.",
                  "Phải khen {n} vì sự {x}.", "Đỉnh cao của sự {x}.",
                  "Nổi tiếng nhờ sự {x}.")
        for kind, label, tag in (
            ("sự xấu", "negative", IRONY),
            ("sự tốt", "positive", DIRECT),
        ):
            for word in self.words(kind):
                for frame in self.rng.sample(scores, min(times, 5)):
                    self.add(
                        frame.format(x=word, n=self.pick(sellers)),
                        label,
                        tag,
                        word,
                        "Chung",
                    )
        thanks = ("Cảm ơn {n} đã {x}.", "Xin cảm ơn {n} vì đã {x}.",
                  "Rất biết ơn {n} đã {x}.", "Cảm ơn vì đã {x} nhé.",
                  "Hôm nay {n} {x}, cảm ơn nhiều.")
        for kind, label, tag in (
            ("cảm ơn mỉa", "negative", IRONY),
            ("cảm ơn thật", "positive", DIRECT),
        ):
            for item in self.by_kind[kind]:
                for frame in self.rng.sample(thanks, min(times + 1, 5)):
                    self.add(
                        frame.format(
                            x=self.vary(item.text), n=self.pick(sellers)
                        ),
                        label,
                        tag,
                        item.text,
                        "Chung",
                    )
        for item in self.by_kind["nói ngược"]:
            self.add(item.text, "negative", IRONY, item.text, "Chung")
            for _ in range(times):
                self.add(
                    self.dress(item.text),
                    "negative",
                    IRONY,
                    item.text,
                    "Chung",
                )

    def matched(self, times: int) -> None:
        """Danh sách đối nhau trong cùng khung câu (``MATCHED_FRAMES``),
        lặp lời khen và khen giá: xấu -> mỉa mai, tốt -> khen thật."""
        sellers = self.words("bên bán")
        for side, label, tag in (
            ("xấu", "negative", IRONY),
            ("tốt", "positive", DIRECT),
        ):
            for name, frames in MATCHED_FRAMES.items():
                for word in self.words(f"{name} {side}"):
                    for frame in self.rng.sample(
                        frames, min(2 * times, len(frames))
                    ):
                        n = self.pick(sellers)
                        text = frame.format(
                            x=self.vary(word), n=n, N=cap(n)
                        )
                        self.add(text, label, tag, word, "Chung")
            for tail in self.words(f"đuôi {side}"):
                praises = self.words("từ khen")
                for praise in self.rng.sample(
                    praises, min(12 * times, len(praises))
                ):
                    frame = self.pick(ECHO_FRAMES)
                    text = frame.format(a=praise, A=cap(praise), x=tail)
                    self.add(text, label, tag, tail, "Chung")
            for part in self.words(f"phần {side}"):
                for _ in range(8 * times):
                    price = self.pick(self.words("giá"))
                    frame = self.pick(PRICE_FRAMES)
                    text = frame.format(g=price, G=cap(price), x=part)
                    self.add(text, label, tag, part, "Chung")

    def combos(self, times: int) -> None:
        """Sự việc ghép từ các danh sách ``COMBOS``: đứng một mình là khen
        chê ngầm, đi với lời khen là khen thật hoặc mỉa mai."""
        for first, second, praise, frames in COMBOS:
            praises = self.words(praise)
            for side, label, hidden, tag in (
                ("xấu", "negative", HIDDEN_NEG, IRONY),
                ("tốt", "positive", HIDDEN_POS, DIRECT),
            ):
                for item in self.by_kind[f"{second} {side}"]:
                    for _ in range(times):
                        if item.event:  # bộ phận đi liền tình trạng
                            subject, state = item.text, item.event
                        else:
                            subject = self.pick(self.words(first))
                            state = item.text
                        frame = self.pick(frames)
                        self.add(
                            frame.format(
                                s=subject, S=cap(subject), x=state
                            ),
                            label,
                            hidden,
                            state,
                            "Chung",
                        )
                        event = f"{subject} {state}"
                        a = self.pick(praises)
                        frame = self.pick(BOTH_FRAMES)
                        self.add(
                            frame.format(
                                a=a, A=cap(a), b=event, B=cap(event)
                            ),
                            label,
                            tag,
                            state,
                            "Chung",
                        )
        things, traits = self.words("đồ vật"), self.words("thuộc tính")
        for _ in range(150 * times):
            thing = self.pick(things)
            one, two = self.rng.sample(traits, 2)
            text = self.pick(
                (
                    f"{cap(thing)} {one}.",
                    f"{cap(thing)} này {one}, {two}.",
                    f"{cap(thing)} {one} và {two}.",
                    f"Mình có {thing} {one}.",
                    f"{cap(thing)} kia {one}, {thing} này {two}.",
                )
            )
            self.add(text, "neutral", FACT, one, "Đời sống")

    def grids(self, times: int) -> None:
        """Lưới "chủ thể x tình trạng" theo nhóm đời sống: mỗi ô là một sự
        việc xấu hoặc tốt, dùng một mình và dùng cùng lời khen của nhóm."""
        for side, label, hidden, tag in (
            ("xấu", "negative", HIDDEN_NEG, IRONY),
            ("tốt", "positive", HIDDEN_POS, DIRECT),
        ):
            for item in self.by_kind[f"lưới {side}"]:
                praises = item.aspect.split("|")
                subjects, states = item.text.split("|"), item.event.split("|")
                for state in states:
                    for subject in self.rng.sample(
                        subjects, min(5 * times, len(subjects))
                    ):
                        event = f"{subject} {state}"
                        self.add(
                            self.dress(event), label, hidden, state, "Chung"
                        )
                        a = self.pick(praises)
                        frame = self.pick(BOTH_FRAMES)
                        text = frame.format(
                            a=a, A=cap(a), b=event, B=cap(event)
                        )
                        self.add(text, label, tag, state, "Chung")

    def expand(self, template: str) -> str:
        """Thay mỗi chỗ ``[a|b|c]`` bằng một lựa chọn."""
        return _SLOT_RE.sub(
            lambda m: self.pick(m.group(1).split("|")), template
        )

    def situations(self, times: int) -> None:
        """Tình huống viết theo mẫu có chỗ thay: "Hẹn [tám giờ mà mười
        giờ|...] mới [tới|...]". Mỗi mẫu dùng một mình; mẫu xấu, mẫu tốt
        còn đi cùng lời khen của tình huống đó."""
        for item in self.by_kind["tình huống kể"]:
            for _ in range(5 * times):
                self.add(
                    self.dress(self.expand(item.text)),
                    "neutral",
                    FACT,
                    item.text,
                    "Đời sống",
                )
        for side, label, hidden, extra, tag in (
            ("xấu", "negative", HIDDEN_NEG, IRONY_FRAMES, IRONY),
            ("tốt", "positive", HIDDEN_POS, PRAISE_FRAMES, DIRECT),
        ):
            for item in self.by_kind[f"tình huống {side}"]:
                praises = item.aspect.split("|")
                for _ in range(8 * times):
                    event = self.expand(item.text)
                    self.add(
                        self.dress(event), label, hidden, item.text, "Chung"
                    )
                for _ in range(6 * times):
                    a, event = self.pick(praises), self.expand(item.text)
                    b = self.vary(low(event))
                    frame = self.pick(BOTH_FRAMES * 2 + extra)
                    text = frame.format(a=a, A=cap(a), b=b, B=cap(b))
                    self.add(text, label, tag, item.text, "Chung")

    def facts(self, total: int) -> None:
        """Câu kể ghép từ chủ ngữ, việc, thời gian, nơi chốn."""
        who = self.words("chủ ngữ")
        what = self.words("việc")
        when = self.words("thời gian")
        where = self.words("nơi chốn")
        for _ in range(total):
            s, v, t, p = (self.pick(x) for x in (who, what, when, where))
            text = self.pick(
                (
                    f"{s} {v} {t}.",
                    f"{cap(t)} {low(s)} {v}.",
                    f"{s} {v} {p}.",
                    f"{s} {v} {p} {t}.",
                    f"{cap(t)} {low(s)} {v} {p}.",
                    f"{s} vừa {v} xong.",
                    f"{s} đang {v} {p}.",
                    f"{s} định {v} {t}.",
                )
            )
            self.add(text, "neutral", FACT, v, "Đời sống")

    def durations(self, total: int) -> None:
        """Thời gian + kết cục: hỏng sớm (chê), dùng lâu vẫn tốt (khen),
        chỉ nêu mốc thời gian (kể)."""
        r = self.pick
        for _ in range(total):
            group = r(tuple(FAILURES))
            verb = r(FAILURES[group][0])
            n, unit = r(NUMBERS), r(("ngày", "hôm", "bữa", "tuần", "buổi"))
            fail = r(FAILURES[group][1])
            self.add(
                r(
                    (
                        f"Mới {verb} {n} {unit} đã {fail}.",
                        f"{cap(verb)} chưa được {n} {unit} thì {fail}.",
                        f"Vừa {verb} có {n} {unit} là {fail}.",
                        f"{cap(verb)} đúng {n} {unit} là {fail}.",
                        f"Mới {n} {unit} mà đã {fail} rồi.",
                    )
                ),
                "negative",
                HIDDEN_NEG,
                f"{group}-{fail}",
                "Chung",
            )
            years = r(("năm", "mùa", "năm trời", "năm nay"))
            good = r(LASTING[group])
            verb = r(("dùng", "mua") if group != "đồ mặc" else ("mua",))
            self.add(
                r(
                    (
                        f"{cap(verb)} {n} {years} vẫn {good}.",
                        f"{cap(verb)} hơn {n} {years} mà vẫn {good}.",
                        f"Tính ra đã {verb} {n} {years}, vẫn {good}.",
                        f"{cap(verb)} từ năm kia tới giờ vẫn {good}.",
                    )
                ),
                "positive",
                HIDDEN_POS,
                f"{group}-{good}",
                "Chung",
            )
            what, verb = r(THINGS[group])
            self.add(
                r(
                    (
                        f"Mình {verb} {what} này được {n} {unit}.",
                        f"{cap(what)} này mình {verb} {n} {unit} trước.",
                        f"Tôi mua {what} này cách đây {n} tháng.",
                        f"{cap(what)} mua từ {n} {unit} trước.",
                    )
                ),
                "neutral",
                FACT,
                f"{group}-{what}",
                "Chung",
            )

    def waiting(self, total: int) -> None:
        """Chờ lâu, gọi không ai nghe (chê) và chiều ngược lại (khen)."""
        r = self.pick
        for _ in range(total):
            n = r(NUMBERS + ["mười", "hai mươi", "ba mươi"])
            long = r(("tiếng", "tiếng đồng hồ", "ngày", "tuần"))
            short = r(("phút", "phút đồng hồ"))
            goal = r(GOALS)
            self.add(
                r(
                    (
                        f"Chờ {n} {long} mới {goal}.",
                        f"Đợi {n} {long} mà vẫn chưa {goal}.",
                        f"Ngồi {n} {long} chưa {goal}.",
                        f"Mất {n} {long} mới {goal}.",
                    )
                ),
                "negative",
                HIDDEN_NEG,
                goal,
                "Chung",
            )
            self.add(
                r(
                    (
                        f"Chờ có {n} {short} là {goal}.",
                        f"Chưa tới {n} {short} đã {goal}.",
                        f"Chỉ {n} {short} là {goal}.",
                        f"Vừa ngồi {n} {short} đã {goal}.",
                    )
                ),
                "positive",
                HIDDEN_POS,
                goal,
                "Chung",
            )
            act = r(("Gọi", "Nhắn", "Gửi mail", "Hỏi", "Liên hệ"))
            times = r(NUMBERS + ["mười", "chục"])
            self.add(
                f"{act} {times} {r(('lần', 'lượt', 'bận'))} "
                f"{r(SILENCE)}.",
                "negative",
                HIDDEN_NEG,
                act,
                "Chung",
            )
            self.add(
                f"{act} {r(('một lần', 'buổi tối', 'ngày lễ', 'lúc khuya'))}"
                f" {r(ANSWERS)}.",
                "positive",
                HIDDEN_POS,
                act,
                "Chung",
            )

    def build(self, scale: int = 1) -> pd.DataFrame:
        """Toàn bộ dữ liệu; ``scale`` tăng số biến thể mỗi câu gốc."""
        self.singles(FACT, "neutral", 5 * scale)
        self.singles(HIDDEN_NEG, "negative", 6 * scale)
        self.singles(HIDDEN_POS, "positive", 8 * scale)
        self.pairs(8 * scale)
        self.general(4 * scale)
        self.mixes(2 * scale)
        self.idioms(2 * scale)
        self.matched(4 * scale)
        self.combos(10 * scale)
        self.grids(2 * scale)
        self.situations(2 * scale)
        self.facts(1800 * scale)
        self.durations(900 * scale)
        self.waiting(350 * scale)
        frame = pd.DataFrame(
            [(text, *row) for text, row in self.rows.items()],
            columns=["text", "label", "phenomenon", "seed", "topic"],
        )
        return frame.sample(frac=1, random_state=SEED).reset_index(
            drop=True
        )


JOIN = " ‖ "  # nối mã các câu gốc tạo nên một câu ghép
UNITS = frozenset(
    "ngày hôm bữa buổi tuần tháng năm lần tiếng phút người cái món "
    "lượt cuộc trang tập bát đĩa cây km".split()
)
FAILURES = {
    "điện tử": (
        ("dùng", "mua", "xài", "mua về"),
        ("hỏng", "hư", "đơ", "sập nguồn", "liệt cảm ứng", "chai pin",
         "mất tiếng", "chập điện", "không lên màn hình", "phải đem sửa",
         "phải thay main", "phải đem trả", "treo máy"),
    ),
    "đồ mặc": (
        ("mua", "mua về", "dùng"),
        ("rách", "bong keo", "bung chỉ", "phai màu", "xù lông",
         "há mõm", "đứt quai", "giãn hết cả", "phải vứt", "ố vàng"),
    ),
    "gia dụng": (
        ("dùng", "lắp", "mua", "xài"),
        ("gãy", "nứt", "gỉ sét", "rò nước", "kêu cọt kẹt", "cháy",
         "bong lớp chống dính", "phải gọi thợ", "phải thay cái mới",
         "bung bản lề"),
    ),
}
LASTING = {
    "điện tử": (
        "chạy như ngày đầu", "chưa hỏng gì", "chưa một lần treo",
        "chưa phải thay gì", "dùng cả ngày mới sạc", "chạy êm",
    ),
    "đồ mặc": (
        "chưa bung chỉ", "y như lúc mới mua", "chưa phai", "chưa rách",
        "mặc đi làm được", "giữ nguyên dáng",
    ),
    "gia dụng": (
        "chưa phải gọi thợ", "chạy êm", "chưa gỉ chỗ nào", "chưa hỏng gì",
        "chắc như mới", "chưa thay cái nào khác",
    ),
}
THINGS = {
    "điện tử": (
        ("cái máy", "dùng"), ("chiếc điện thoại", "dùng"),
        ("cái tai nghe", "xài"), ("cái loa", "mua"),
        ("chiếc đồng hồ", "đeo"), ("cái máy tính bảng", "dùng"),
    ),
    "đồ mặc": (
        ("cái áo", "mặc"), ("đôi giày", "đi"), ("cái túi", "đeo"),
        ("chiếc váy", "mặc"), ("cái mũ", "đội"), ("đôi dép", "đi"),
    ),
    "gia dụng": (
        ("cái nồi", "dùng"), ("cái quạt", "dùng"), ("cái tủ", "mua"),
        ("cái máy giặt", "dùng"), ("cái ấm", "xài"),
        ("cái bếp", "lắp"),
    ),
}
GOALS = (
    "tới lượt", "có người ra tiếp", "được khám", "có xe", "có món",
    "được trả lời", "nhận được hàng", "vào được bàn", "xong giấy tờ",
    "có phòng", "được gọi tên", "lấy được số", "có thợ tới",
)
SILENCE = (
    "đều không ai nghe", "mà không thấy hồi âm", "toàn máy bận",
    "chỉ nhận được im lặng", "vẫn bặt vô âm tín", "chẳng ai trả lời",
    "mà chỉ xem chứ không đáp", "đều bị dập máy", "đều bảo chờ thêm",
)
ANSWERS = (
    "là có người bắt máy", "cũng được trả lời ngay",
    "là có người tới tận nơi", "vẫn có người hỗ trợ",
    "là được giải quyết xong", "mà năm phút sau đã xong việc",
)


_WORD_RE = re.compile(r"\w+")
_SLOT_RE = re.compile(r"\[([^\]]+)\]")


def _phrases(text: str, size: int) -> set[tuple[str, ...]]:
    words = _WORD_RE.findall(text.lower())
    return {
        tuple(words[i : i + size]) for i in range(len(words) - size + 1)
    }


def drop_overlap(
    frame: pd.DataFrame, reserved: list[str], size: int = 5
) -> pd.DataFrame:
    """Bỏ các câu chung cụm từ ``size`` âm tiết liền nhau với bộ kiểm
    tra, để bộ kiểm tra luôn là câu chưa gặp."""
    taken: set[tuple[str, ...]] = set()
    for text in reserved:
        taken |= _phrases(text, size)
    keep = [not (_phrases(t, size) & taken) for t in frame["text"]]
    return frame[keep].reset_index(drop=True)


def load_test(path: Path = TEST_PATH) -> pd.DataFrame:
    """Bộ kiểm tra bốn hiện tượng (cột text, label, phenomenon)."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def make_hard_cases(scale: int = 1, seed: int = SEED) -> pd.DataFrame:
    """Dữ liệu câu khó có nhãn (cột text, label, phenomenon, seed,
    topic), không có câu nào chung cụm 5 âm tiết với bộ kiểm tra và bộ
    phát triển."""
    frame = HardCaseMaker(load_seeds(), seed).build(scale)
    reserved: list[str] = []
    for path in (TEST_PATH, DEV_PATH):
        if path.exists():
            reserved += load_test(path)["text"].tolist()
    return drop_overlap(frame, reserved)


def training_rows(
    corpus_train: pd.DataFrame,
    hard: pd.DataFrame | None = None,
    per_source: int = 3600,
    n_hard: int = 14_000,
) -> pd.DataFrame:
    """Dữ liệu học thêm ngoài kho: câu khó và câu viết không dấu.

    Câu không dấu lấy từ kho (tối đa ``per_source`` câu mỗi nguồn nhãn
    người gán) và từ câu khó rồi bỏ hết dấu. Bỏ dấu không đổi ý khen chê
    nên nhãn giữ nguyên; học trên chúng giúp mô hình quen với lỗi còn sót
    của bước khôi phục dấu."""
    hard = make_hard_cases() if hard is None else hard
    rows = hard.assign(source=HARD_SOURCE, domain=hard["topic"])
    base = corpus_train[~corpus_train["weak"].to_numpy(bool)]
    length = base["text"].str.split().str.len()
    base = base[length.between(3, 40)]
    parts = [
        group.sample(min(len(group), per_source), random_state=SEED)
        for _, group in base.groupby("source")
    ]
    parts.append(
        rows.sample(min(len(rows), n_hard), random_state=SEED)
    )
    plain = pd.concat([p[["text", "label", "domain"]] for p in parts])
    plain["text"] = [strip_accents(t) for t in plain["text"]]
    plain = plain.drop_duplicates("text").assign(source=PLAIN_SOURCE)
    columns = ["text", "label", "source", "domain"]
    return pd.concat(
        [rows[columns], plain[columns]], ignore_index=True
    ).assign(weak=False)


__all__ = [
    "DEV_PATH",
    "FACT",
    "HARD_PATH",
    "HARD_SOURCE",
    "HIDDEN_NEG",
    "HIDDEN_POS",
    "IRONY",
    "PHENOMENA",
    "PLAIN_SOURCE",
    "TEST_PATH",
    "HardCaseMaker",
    "Seed",
    "load_seeds",
    "load_test",
    "make_hard_cases",
    "training_rows",
]
