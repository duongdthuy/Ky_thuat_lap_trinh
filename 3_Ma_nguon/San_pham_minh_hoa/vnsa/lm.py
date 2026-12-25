"""Mô hình ngôn ngữ n-gram cho tiếng Việt, cài đặt từ đầu.

Hỗ trợ hai cách làm trơn (smoothing):
    * "laplace": cộng k (add-k) trên bậc cao nhất;
    * "kneser_ney": Kneser-Ney nội suy (interpolated), dùng số
      đếm ngữ cảnh tiếp nối (continuation count) cho các bậc thấp.
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from typing import Iterable, Sequence

BOS, EOS, UNK = "<s>", "</s>", "<unk>"
Context = tuple[str, ...]


class NGramLM:
    """Mô hình ngôn ngữ n-gram bậc ``order``."""

    def __init__(
        self,
        order: int = 3,
        smoothing: str = "kneser_ney",
        discount: float = 0.75,
        k: float = 1.0,
        min_count: int = 2,
    ) -> None:
        if smoothing not in ("laplace", "kneser_ney"):
            raise ValueError("smoothing phải là laplace/kneser_ney")
        self.order = order
        self.smoothing = smoothing
        self.discount = discount
        self.k = k
        self.min_count = min_count
        self.vocab: set[str] = set()
        # counts[m][ngữ cảnh][từ]: số đếm bậc m (m = 1..order)
        self.counts: dict[int, dict[Context, Counter]] = {}
        self.stats: dict[int, dict[Context, tuple[int, int]]] = {}

    # ----------------------------------------------------------
    def _pad(self, sentence: Sequence[str]) -> list[str]:
        words = [w if w in self.vocab else UNK for w in sentence]
        return [BOS] * (self.order - 1) + words + [EOS]

    def fit(self, sentences: Iterable[Sequence[str]]) -> NGramLM:
        """Đếm n-gram từ tập câu (mỗi câu là danh sách token)."""
        sentences = [list(s) for s in sentences if s]
        freq = Counter(w for s in sentences for w in s)
        self.vocab = {w for w, c in freq.items() if c >= self.min_count}
        self.vocab |= {EOS, UNK}
        raw: dict[int, dict] = {
            m: defaultdict(Counter) for m in range(1, self.order + 1)
        }
        for sentence in sentences:
            seq = self._pad(sentence)
            for i in range(self.order - 1, len(seq)):
                for m in range(1, self.order + 1):
                    ctx = tuple(seq[i - m + 1 : i])
                    raw[m][ctx][seq[i]] += 1
        self.counts = {self.order: raw[self.order]}
        if self.smoothing == "kneser_ney":
            # Bậc thấp: đếm số ngữ cảnh trái khác nhau (tiếp nối).
            for m in range(self.order - 1, 0, -1):
                cont: dict[Context, Counter] = defaultdict(Counter)
                for ctx, counter in raw[m + 1].items():
                    for word in counter:
                        cont[ctx[1:]][word] += 1
                self.counts[m] = cont
        self.stats = {
            m: {
                ctx: (sum(cnt.values()), len(cnt))
                for ctx, cnt in table.items()
            }
            for m, table in self.counts.items()
        }
        return self

    # ----------------------------------------------------------
    def _kn_prob(self, word: str, context: Context, m: int) -> float:
        """Xác suất Kneser-Ney nội suy, tính đệ quy từ bậc m."""
        d = self.discount
        if m == 1:
            total, types = self.stats[1][()]
            count = self.counts[1][()].get(word, 0)
            uniform = 1.0 / len(self.vocab)
            backoff = d * types / total
            return max(count - d, 0) / total + backoff * uniform
        ctx = context[len(context) - (m - 1) :]
        lower = self._kn_prob(word, context, m - 1)
        if ctx not in self.stats[m]:
            return lower  # ngữ cảnh chưa gặp: lùi hẳn về bậc thấp
        total, types = self.stats[m][ctx]
        count = self.counts[m][ctx].get(word, 0)
        return max(count - d, 0) / total + d * types / total * lower

    def prob(self, word: str, context: Sequence[str]) -> float:
        """P(word | context); từ ngoài từ vựng được coi là <unk>."""
        word = word if word in self.vocab else UNK
        n = self.order - 1
        ctx = tuple(
            w if w in self.vocab or w == BOS else UNK for w in context
        )
        ctx = ctx[len(ctx) - n :] if n else ()
        ctx = (BOS,) * (n - len(ctx)) + ctx
        if self.smoothing == "kneser_ney":
            return self._kn_prob(word, ctx, self.order)
        total, _ = self.stats[self.order].get(ctx, (0, 0))
        count = self.counts[self.order].get(ctx, Counter())[word]
        return (count + self.k) / (total + self.k * len(self.vocab))

    def sentence_logprob(
        self, sentence: Sequence[str]
    ) -> tuple[float, int]:
        """Tổng log xác suất của câu và số token đã dự đoán."""
        seq = self._pad(sentence)
        logp = 0.0
        for i in range(self.order - 1, len(seq)):
            context = seq[i - self.order + 1 : i]
            logp += math.log(self.prob(seq[i], context))
        return logp, len(seq) - self.order + 1

    def perplexity(self, sentences: Iterable[Sequence[str]]) -> float:
        """Độ hỗn loạn PP = exp(-1/N * tổng log P), càng thấp càng
        tốt."""
        total_logp, total_n = 0.0, 0
        for sentence in sentences:
            if sentence:
                logp, n = self.sentence_logprob(sentence)
                total_logp += logp
                total_n += n
        return math.exp(-total_logp / total_n)

    # ----------------------------------------------------------
    def suggest(self, context: Sequence[str], top_k: int = 5):
        """Gợi ý top_k từ tiếp theo có xác suất cao nhất."""
        candidates = self.vocab - {UNK}
        scored = ((w, self.prob(w, context)) for w in candidates)
        return sorted(scored, key=lambda item: -item[1])[:top_k]

    def generate(
        self,
        prefix: Sequence[str] = (),
        max_len: int = 20,
        seed: int | None = None,
    ) -> list[str]:
        """Sinh câu ngẫu nhiên theo phân phối của mô hình."""
        rng = random.Random(seed)
        words = list(prefix)
        candidates = sorted(self.vocab - {UNK})
        for _ in range(max_len):
            weights = [self.prob(w, words) for w in candidates]
            word = rng.choices(candidates, weights=weights)[0]
            if word == EOS:
                break
            words.append(word)
        return words
