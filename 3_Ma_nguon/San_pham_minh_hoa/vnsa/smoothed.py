"""Hồi quy logistic có trọng số từ được làm trơn bằng véc-tơ từ.

Mô hình (xem ``vnsa.embeddings``):

    điểm(x) = x . B + (x_g . E_g) . U_g + b0        (cộng theo nhóm g)

x: véc-tơ TF-IDF; x_g: phần của x ứng với các từ nhóm g có véc-tơ; E_g:
véc-tơ của các từ đó. Cực tiểu hóa entropy chéo có trọng số cộng điều
chuẩn L2 trên cả B và U bằng L-BFGS (Liu và Nocedal, 1989), mỗi vòng lặp
chỉ cần hai phép nhân ma trận thưa. Học xong trả về trọng số đã gộp
W = B + E . U, dùng như hồi quy logistic thường.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

from .embeddings import N_GROUPS


def fit_smoothed(
    X: csr_matrix,
    y: np.ndarray,
    weight: np.ndarray,
    c: float,
    vectors: np.ndarray,
    place: np.ndarray,
    group: np.ndarray,
    scale: float = 1.0,
    max_iter: int = 500,
    on_iter: Callable[[int], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Trả về (trọng số đã gộp K x số đặc trưng, hệ số chặn, số vòng).

    ``y``: chỉ số nhãn 0..K-1; ``place[j]``: dòng véc-tơ của đặc trưng j
    (-1: không có); ``group[j]``: nhóm của đặc trưng j; ``scale``: độ
    mạnh của phần dùng chung."""
    n, f = X.shape
    k = int(y.max()) + 1
    size = vectors.shape[1]
    count = np.bincount(y, minlength=k)
    weight = weight * (n / (k * np.maximum(count, 1)))[y]
    total = float(weight.sum())
    penalty = 1.0 / (c * total)
    X = X.astype(np.float32)
    XT = X.T.tocsr()
    members = [
        np.flatnonzero((place >= 0) & (group == g)) for g in range(N_GROUPS)
    ]
    shared = np.zeros((n, N_GROUPS * size), np.float32)
    for g, cols in enumerate(members):
        if len(cols):
            part = X[:, cols] @ vectors[place[cols]]
            shared[:, g * size : (g + 1) * size] = scale * part
    goal = np.eye(k, dtype=np.float32)[y]
    rows = np.arange(n)
    share = (weight / total)[:, None]
    cut_b, cut_u = f * k, f * k + shared.shape[1] * k

    def objective(v: np.ndarray):
        B = v[:cut_b].reshape(f, k).astype(np.float32)
        U = v[cut_b:cut_u].reshape(-1, k).astype(np.float32)
        z = np.asarray(X @ B, dtype=np.float64) + shared @ U + v[cut_u:]
        z -= z.max(axis=1, keepdims=True)
        np.exp(z, out=z)
        z /= z.sum(axis=1, keepdims=True)
        fit = -(weight * np.log(np.maximum(z[rows, y], 1e-12))).sum()
        loss = fit / total + 0.5 * penalty * float(v[:cut_u] @ v[:cut_u])
        residual = ((z - goal) * share).astype(np.float32)
        grad = np.concatenate(
            [
                np.asarray(XT @ residual, dtype=np.float64).ravel(),
                (shared.T @ residual).astype(np.float64).ravel(),
                residual.sum(axis=0, dtype=np.float64),
            ]
        )
        grad[:cut_u] += penalty * v[:cut_u]
        return loss, grad

    done = [0]

    def callback(_) -> None:
        done[0] += 1
        if on_iter is not None:
            on_iter(done[0])

    result = minimize(
        objective,
        np.zeros(cut_u + k),
        jac=True,
        method="L-BFGS-B",
        callback=callback,
        options={
            "maxiter": max_iter,
            "maxfun": 2 * max_iter,
            "gtol": 1e-5,
            "ftol": 1e-9,
            "maxcor": 10,
        },
    )
    v = result.x
    W = v[:cut_b].reshape(f, k)
    U = v[cut_b:cut_u].reshape(-1, k)
    for g, cols in enumerate(members):
        if len(cols):
            part = U[g * size : (g + 1) * size]
            W[cols] += scale * (vectors[place[cols]] @ part)
    return W.T.copy(), v[cut_u:].copy(), int(result.nit)


__all__ = ["fit_smoothed"]
