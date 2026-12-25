"""Bộ phân lớp tuyến tính học theo epoch (dùng khi tinh chỉnh).

Hồi quy logistic nhiều lớp, tối ưu bằng Adam trên từng lô nhỏ (Kingma và
Ba, 2015), khởi tạo từ trọng số mô hình đang dùng và luôn bị kéo về đó
(L2-SP, Li và cộng sự, 2018):

    L(W) = trung bình có trọng số của cross-entropy
           + lambda/2 * ||W - W_cũ||^2

Đích của mỗi mẫu là một phân phối: nhãn cứng (0/1) cho câu mới, nhãn
mềm (xác suất của mô hình cũ) cho câu ôn lại - "học không quên" (Li và
Hoiem, 2018): lúc bắt đầu, gradient trên câu ôn lại bằng 0 nên mô hình
chỉ đổi vì câu mới chứ không trôi theo mẫu ôn lại.
Chỉ các cột ``active`` được học (đặc trưng có trong câu mới), các cột
khác giữ nguyên trọng số cũ và cộng vào điểm qua ``offset``: mô hình chỉ
đổi ở những từ người dùng dạy. Trọng số được cập nhật tại chỗ, từng khối
vừa bộ nhớ đệm của CPU, nên một epoch chỉ mất vài phần trăm giây.
"""

from __future__ import annotations

import math

import numpy as np

from .config import SEED

BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
BLOCK = 16384  # số dòng trọng số cập nhật mỗi khối


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    np.exp(z, out=z)
    z /= z.sum(axis=1, keepdims=True)
    return z


def cosine_rate(epoch: int, total: int, final: float) -> float:
    """Hệ số tốc độ học ở ``epoch`` (1..total): 1 lúc đầu, giảm theo nửa
    chu kỳ cô-sin về ``final`` ở epoch cuối."""
    if total <= 1:
        return 1.0
    phase = (epoch - 1) / (total - 1)
    return final + (1 - final) * 0.5 * (1 + math.cos(math.pi * phase))


class LinearHead:
    """Hồi quy logistic nhiều lớp học bằng mini-batch Adam, khởi tạo và
    neo (L2-SP) vào trọng số mô hình cũ.

    ``active``: chỉ số các cột được học (mặc định: mọi cột). Khi có,
    ma trận đưa vào ``epoch`` chỉ gồm các cột này, điểm của các cột cố
    định truyền qua ``offset`` (xem ``features.split_columns``)."""

    def __init__(
        self,
        coef: np.ndarray,
        intercept: np.ndarray,
        n_features: int,
        l2sp: float = 0.0,
        lr: float = 0.0,
        seed: int = SEED,
        active: np.ndarray | None = None,
    ) -> None:
        old = coef.shape[1]
        self.W = np.zeros((n_features, coef.shape[0]), np.float32)
        self.W[:old] = coef.T
        self.b = np.asarray(intercept, dtype=np.float64).copy()
        self.active = active
        self.l2sp, self.lr = l2sp, lr
        self.rng = np.random.default_rng(seed)
        self.t = 0
        self._ready = False

    @classmethod
    def of(cls, classifier, n_features: int, **kwargs) -> LinearHead:
        """Khởi tạo từ bộ phân lớp scikit-learn đã huấn luyện."""
        coef, intercept = classifier.coef_, classifier.intercept_
        return cls(coef, intercept, n_features, **kwargs)

    def _prepare(self) -> None:
        """Cấp bộ nhớ cho Adam ở lần học đầu tiên."""
        self.w = self.W[self._rows()].copy()  # phần được học
        self.w0 = self.w.copy()
        self.m = np.zeros_like(self.w)
        self.v = np.zeros_like(self.w)
        self.mb = np.zeros_like(self.b)
        self.vb = np.zeros_like(self.b)
        self.buffer = np.empty(
            (min(BLOCK, len(self.w)), self.w.shape[1]), np.float32
        )
        self._ready = True

    def proba(self, X) -> np.ndarray:
        return softmax(np.asarray(X @ self.W) + self.b)

    def fitted(self, X, offset=0.0) -> np.ndarray:
        """Xác suất của các dòng trong ma trận học (chỉ gồm các cột
        được học)."""
        if not self._ready:
            self._prepare()
        return softmax(np.asarray(X @ self.w) + self.b + offset)

    def epoch(
        self,
        X,
        target: np.ndarray,
        w: np.ndarray,
        batch: int,
        rows: np.ndarray | None = None,
        rate: float = 1.0,
        offset: np.ndarray | None = None,
    ) -> np.ndarray:
        """Một lượt qua các dòng ``rows`` của ``X`` (mặc định: tất cả)
        theo thứ tự ngẫu nhiên.

        ``target``: phân phối nhãn đích của từng dòng trong ``X`` (nhãn
        cứng là véc-tơ 0/1, nhãn mềm là xác suất của mô hình cũ); ``w``
        là trọng số của từng dòng được duyệt; ``rate`` nhân vào tốc độ
        học. Trả về mất mát của từng dòng trong ``rows``."""
        rows = np.arange(X.shape[0]) if rows is None else rows
        losses = np.zeros(len(rows), dtype=np.float32)
        if len(rows) == 0:
            return losses
        if not self._ready:
            self._prepare()
        order = self.rng.permutation(len(rows))
        for start in range(0, len(order), batch):
            pick = order[start : start + batch]
            idx, wb = rows[pick], w[pick].astype(np.float32)
            Xb, goal = X[idx], target[idx]
            z = np.asarray(Xb @ self.w) + self.b
            if offset is not None:
                z += offset[idx]
            P = softmax(z).astype(np.float32)
            losses[pick] = -(goal * np.log(np.maximum(P, 1e-12))).sum(1)
            P -= goal
            P *= (wb / max(float(wb.sum()), 1e-12))[:, None]
            self._step(np.asarray(Xb.T @ P), P.sum(axis=0), rate)
        self.W[self._rows()] = self.w
        return losses

    def _rows(self):
        """Các dòng trọng số được học trong ma trận đầy đủ."""
        return slice(None) if self.active is None else self.active

    def _step(
        self, grad: np.ndarray, grad_b: np.ndarray, rate: float
    ) -> None:
        """Một bước Adam (cập nhật tại chỗ từng khối)."""
        self.t += 1
        fix2 = math.sqrt(1 - BETA2**self.t)
        step = self.lr * rate * fix2 / (1 - BETA1**self.t)
        eps = EPS * fix2
        for start in range(0, len(grad), BLOCK):
            part = slice(start, start + BLOCK)
            g, w = grad[part], self.w[part]
            m, v = self.m[part], self.v[part]
            tmp = self.buffer[: len(g)]
            np.subtract(w, self.w0[part], out=tmp)
            tmp *= self.l2sp
            g += tmp  # kéo về trọng số cũ
            m *= BETA1
            np.multiply(g, 1 - BETA1, out=tmp)
            m += tmp
            v *= BETA2
            np.multiply(g, g, out=tmp)
            tmp *= 1 - BETA2
            v += tmp
            np.sqrt(v, out=tmp)
            tmp += eps
            np.divide(m, tmp, out=tmp)
            tmp *= step
            w -= tmp
        self.mb = BETA1 * self.mb + (1 - BETA1) * grad_b
        self.vb = BETA2 * self.vb + (1 - BETA2) * grad_b**2
        self.b -= step * self.mb / (np.sqrt(self.vb) + eps)

    def state(self) -> tuple[np.ndarray, np.ndarray]:
        """Bản sao trọng số (chỉ phần được học khi có ``active``)."""
        return self.W[self._rows()].copy(), self.b.copy()

    def load(self, state) -> None:
        """Đặt lại trọng số theo ``state()`` (để dự đoán)."""
        self.W[self._rows()], self.b = state[0], state[1].copy()
        self._ready = False


__all__ = ["LinearHead", "cosine_rate", "softmax"]
