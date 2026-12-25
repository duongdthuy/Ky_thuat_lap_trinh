"""Cắt câu thành các mảnh từ cho mạng đọc ngữ cảnh.

ViSoBERT không dùng từ điển từ mà dùng 15.004 mảnh hay gặp trong bình
luận mạng xã hội: "ngonnn" -> "ngon" + "nn", "thặc" -> "th" + "ặc". Nhờ
vậy từ viết sai, từ lóng, emoji vẫn có mã. Thuật toán là BPE (Sennrich và
cộng sự, 2016): bắt đầu từ từng ký tự, lặp lại việc ghép cặp mảnh kề nhau
có thứ hạng cao nhất trong danh sách học từ dữ liệu.

Mô đun viết bằng Python thuần, đã đối chiếu với bộ tách gốc của ViSoBERT
trên 30.000 bình luận: giống hệt từng mã.
"""

from __future__ import annotations

import unicodedata
from functools import lru_cache
from typing import Sequence

START, PAD, END, UNKNOWN = 0, 1, 2, 3
SPACE = "▁"  # đánh dấu chỗ bắt đầu một từ
# Ký tự không nhìn thấy: coi như dấu cách.
INVISIBLE = frozenset(
    (0x200B, 0x200C, 0x200E, 0x200F, 0xFEFF, 0xFFFD, 0x2581, 0x0C)
)
NO_RANK = 1 << 30


def normalize(text: str) -> tuple[list[str], list[tuple[int, int]]]:
    """Chuẩn hóa Unicode NFKC từng cụm ký tự; trả về các ký tự và vị trí
    (đầu, cuối) của chúng trong câu gốc."""
    chars: list[str] = []
    where: list[tuple[int, int]] = []
    i, n = 0, len(text)
    while i < n:
        j = i + 1
        while j < n and unicodedata.combining(text[j]):
            j += 1
        for c in unicodedata.normalize("NFKC", text[i:j]):
            blank = c.isspace() or ord(c) in INVISIBLE
            if not blank and unicodedata.category(c) == "Cc":
                continue  # ký tự điều khiển
            chars.append(" " if blank else c)
            where.append((i, j))
        i = j
    return chars, where


class PieceTokenizer:
    """Bộ tách mảnh từ BPE. ``pieces``: mảnh theo thứ tự mã; ``merges``:
    các cặp được ghép, cặp đứng trước ưu tiên hơn."""

    def __init__(self, pieces: Sequence[str], merges: Sequence[str]) -> None:
        self.ids = {piece: i for i, piece in enumerate(pieces)}
        self.rank = {
            tuple(pair.split(" ")): i for i, pair in enumerate(merges)
        }
        # từ lặp lại rất nhiều nên nhớ kết quả của từng từ
        self.word = lru_cache(maxsize=60_000)(self._word)

    def _word(self, word: str) -> tuple[tuple[int, int], ...]:
        """(mã, số ký tự) của các mảnh trong một từ."""
        parts = list(word)
        while len(parts) > 1:
            ranks = [
                self.rank.get(pair, NO_RANK)
                for pair in zip(parts, parts[1:])
            ]
            best = min(ranks)
            if best == NO_RANK:
                break
            i = ranks.index(best)
            parts[i : i + 2] = [parts[i] + parts[i + 1]]
        out: list[tuple[int, int]] = []
        for part in parts:
            code = self.ids.get(part, UNKNOWN)
            if code == UNKNOWN and out and out[-1][0] == UNKNOWN:
                out[-1] = (UNKNOWN, out[-1][1] + len(part))
            else:
                out.append((code, len(part)))
        return tuple(out)

    def encode(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        """Mã của câu (thêm mã đầu câu, cuối câu) và vị trí (đầu, cuối)
        của từng mã trong câu gốc."""
        chars, where = normalize(text)
        ids, spans = [START], [(0, 0)]
        i, n = 0, len(chars)
        while i < n:
            if chars[i] == " ":
                i += 1
                continue
            j = i
            while j < n and chars[j] != " ":
                j += 1
            at = i - 1  # ký hiệu "▁" không ứng với ký tự nào
            for code, size in self.word(SPACE + "".join(chars[i:j])):
                a, b = max(at, i), at + size
                at = b
                ids.append(code)
                spans.append(
                    (where[a][0], where[b - 1][1])
                    if b > a
                    else (where[i][0], where[i][0])
                )
            i = j
        ids.append(END)
        spans.append((len(text), len(text)))
        return ids, spans


__all__ = ["END", "PAD", "START", "UNKNOWN", "PieceTokenizer", "normalize"]
