"""Dạy mạng đọc cả câu bằng PyTorch rồi xuất ra dạng 8 bit cho NumPy.

Chỉ cần khi muốn dạy lại toàn bộ mạng (vài giờ trên CPU); ứng dụng web
không dùng mô đun này. Cài thêm: ``pip install -r requirements-visobert.txt``.

Điểm xuất phát là ViSoBERT đã đọc tiếp 14 GB bình luận mạng xã hội
(``5CD-AI/visobert-14gb-corpus``). Thêm hai tầng kết luận: một đọc mã đầu
câu cho nhãn cả câu, một đọc trung bình các mảnh từ của mỗi ý cho nhãn ý.
Hàm mất mát là cross-entropy của câu cộng 0,7 lần cross-entropy của các ý.
Lớp càng gần đầu vào học càng chậm (Howard và Ruder, 2018) để giữ hiểu
biết sẵn có. Chống học thuộc lòng (overfitting) bằng dropout, làm mềm
nhãn, và bằng cách cứ một số bước lại đo trên câu chưa học: kết quả là mốc
tốt nhất hoặc trung bình trọng số của các bước cuối, không phải bước cuối.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from .context import INFO_NAME, MAX_PIECES, VOCAB_NAME
from .context_data import STARS, Passage
from .pieces import PAD, PieceTokenizer

BASE_MODEL = "5CD-AI/visobert-14gb-corpus"
HIDDEN = 256
ACTIVATION = "gelu_pytorch_tanh"  # đúng công thức của ``context._gelu``
PART_BYTES = 20_000_000  # cỡ tối đa của một tệp trọng số
ORIGIN_NAME = "NGUON_GOC.txt"
ORIGIN = """NGUỒN GỐC VÀ GIẤY PHÉP CỦA MẠNG ĐỌC CẢ CÂU

Điểm xuất phát: ViSoBERT - Nam Nguyen, Thang Phan, Duc-Vu Nguyen, Kiet Nguyen,
"ViSoBERT: A Pre-Trained Language Model for Vietnamese Social Media Text
Processing", EMNLP 2023 (huggingface.co/uitnlp/visobert), lấy bản đã đọc tiếp
14 GB bình luận: huggingface.co/5CD-AI/visobert-14gb-corpus.

Thay đổi: thêm hai tầng kết luận (nhãn cả câu, nhãn từng ý), dạy tiếp bằng câu
khó và bình luận có nhãn (vnsa/context_data.py, vnsa/context_train.py), đổi
trọng số sang số nguyên 8 bit.

Giấy phép: ViSoBERT phát hành theo GNU AGPL v3 hoặc mới hơn, nên trọng số trong
thư mục này cũng theo giấy phép đó. Dùng cho học tập, nghiên cứu; khi dùng lại
phải ghi nguồn bài báo ViSoBERT.
"""


@dataclass
class TrainPlan:
    """Siêu tham số của một lượt dạy."""

    layers: int = 12
    rate: float = 2.5e-5
    decay: float = 0.92  # tốc độ học của lớp dưới so với lớp trên
    head_rate: float = 4.0  # hai tầng kết luận học nhanh gấp 4 lần
    batch_pieces: int = 1800
    warmup: float = 0.05
    idea_weight: float = 0.7
    smooth: float = 0.05
    dropout: float = 0.1
    average_from: float = 0.7
    check_every: int = 250  # số bước giữa hai lần đo trên câu chưa học
    longest: int = 96
    seed: int = 1


def load_tokenizer(folder: Path) -> PieceTokenizer:
    """Bộ tách mảnh từ của ViSoBERT (tệp tokenizer.json)."""
    model = json.loads((folder / "tokenizer.json").read_text("utf-8"))
    model = model["model"]
    pieces = sorted(model["vocab"], key=model["vocab"].get)
    return PieceTokenizer(pieces, model["merges"])


class Encoded:
    """Các mẫu đã đổi sang mã, chia lô theo độ dài."""

    def __init__(
        self, passages: Sequence[Passage], tokenizer, longest: int
    ) -> None:
        self.ids, self.ideas, self.labels, self.weight = [], [], [], []
        for p in passages:
            ids, where = tokenizer.encode(p.text)
            if len(ids) > longest:
                ids, where = [*ids[: longest - 1], ids[-1]], where[:longest]
            ideas = []
            for a, b, label in p.ideas:
                inside = [
                    k
                    for k in range(1, len(ids) - 1)
                    if where[k][1] > a and where[k][0] < b
                ]
                if inside:
                    ideas.append((inside[0], inside[-1] + 1, label))
            self.ids.append(ids)
            self.ideas.append(ideas)
            self.labels.append(p.label)
            light = p.source in STARS
            made = p.source in ("ghép chung", "ghép khía cạnh", "lẫn lộn")
            self.weight.append(0.5 if light else 0.7 if made else 1.0)
        self.length = np.array([len(i) for i in self.ids])

    def batches(self, limit: int, rng=None) -> list[list[int]]:
        """Gom các câu dài gần nhau, mỗi lô tối đa ``limit`` mã."""
        padded = (self.length + 7) // 8 * 8
        noise = rng.random(len(padded)) if rng is not None else 0
        order = np.argsort(padded + noise, kind="stable")
        out, start = [], 0
        while start < len(order):
            stop = start + 1
            while (
                stop < len(order)
                and (stop - start + 1) * padded[order[stop]] <= limit
            ):
                stop += 1
            out.append([int(i) for i in order[start:stop]])
            start = stop
        if rng is not None:
            rng.shuffle(out)
        return out


def build_network(folder: Path, plan: TrainPlan):
    """ViSoBERT cùng hai tầng kết luận."""
    from torch import nn
    from transformers import XLMRobertaConfig, XLMRobertaModel
    from transformers.activations import ACT2FN

    class Network(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            config = XLMRobertaConfig.from_pretrained(folder)
            config.num_hidden_layers = plan.layers
            self.body = XLMRobertaModel.from_pretrained(
                folder, config=config, add_pooling_layer=False
            )
            for layer in self.body.encoder.layer:
                layer.intermediate.intermediate_act_fn = ACT2FN[ACTIVATION]
            width = config.hidden_size

            def head() -> nn.Sequential:
                return nn.Sequential(
                    nn.Dropout(plan.dropout),
                    nn.Linear(width, HIDDEN),
                    nn.Tanh(),
                    nn.Dropout(plan.dropout),
                    nn.Linear(HIDDEN, 3),
                )

            self.whole, self.idea = head(), head()

        def forward(self, ids, mask, spread, owner):
            """``spread``: trọng số trung bình trên các mã của từng ý;
            ``owner``: ý thuộc câu nào trong lô."""
            x = self.body(
                input_ids=ids, attention_mask=mask
            ).last_hidden_state
            whole = self.whole(x[:, 0])
            if not len(owner):
                return whole, None
            mean = (x[owner] * spread.unsqueeze(-1)).sum(1)
            return whole, self.idea(mean)

    return Network()


def make_batch(data: Encoded, rows: Sequence[int]):
    """Một lô: mã, mặt nạ, cách lấy trung bình ý, nhãn."""
    import torch

    length = int((max(data.length[i] for i in rows) + 7) // 8 * 8)
    ids = np.full((len(rows), length), PAD, np.int64)
    spread, owner, idea_labels = [], [], []
    for r, i in enumerate(rows):
        ids[r, : data.length[i]] = data.ids[i]
        for a, b, label in data.ideas[i]:
            row = np.zeros(length, np.float32)
            row[a:b] = 1 / (b - a)
            spread.append(row)
            owner.append(r)
            idea_labels.append(label)
    return (
        torch.from_numpy(ids),
        torch.from_numpy((ids != PAD).astype(np.int64)),
        torch.from_numpy(np.array(spread, np.float32).reshape(-1, length)),
        torch.tensor(owner, dtype=torch.long),
        torch.tensor([data.labels[i] for i in rows]),
        torch.tensor(idea_labels, dtype=torch.long),
        torch.tensor([data.weight[i] for i in rows]),
    )


def _balance(labels: np.ndarray):
    """Trọng số nhãn: căn bậc hai của nghịch đảo tần suất."""
    import torch

    count = np.bincount(labels[labels >= 0], minlength=3)
    weight = np.sqrt(count.sum() / (3 * np.maximum(count, 1)))
    return torch.tensor(weight, dtype=torch.float32)


def accuracy(network, data: Encoded, limit: int = 4000) -> float:
    """Tỉ lệ đoán đúng nhãn cả câu, không học gì."""
    import torch

    network.eval()
    right = 0
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        for rows in data.batches(limit):
            ids, mask, spread, owner, y, _, _ = make_batch(data, rows)
            whole, _ = network(ids, mask, spread, owner)
            right += int((whole.argmax(-1) == y).sum())
    return right / max(len(data.labels), 1)


def train_network(
    network,
    data: Encoded,
    plan: TrainPlan,
    report: Callable[[str], None] = print,
    check: Callable[[object], float] | None = None,
    history: list[dict] | None = None,
):
    """Một lượt dạy qua ``data``; trả về chính ``network``. ``check`` đo
    mạng trên câu chưa học: có nó thì giữ mốc tốt nhất; ``history`` nhận
    kết quả của từng mốc."""
    import torch
    from torch.nn import functional as fn

    torch.manual_seed(plan.seed)
    rng = np.random.default_rng(plan.seed)
    groups = []
    for name, p in network.named_parameters():
        depth = plan.layers + 1
        if "embeddings" in name:
            depth = 0
        elif found := re.search(r"layer\.(\d+)\.", name):
            depth = int(found[1]) + 1
        scale = (
            plan.head_rate
            if depth > plan.layers
            else plan.decay ** (plan.layers - depth)
        )
        groups.append(
            {
                "params": [p],
                "lr": plan.rate * scale,
                "first": plan.rate * scale,
                "weight_decay": 0.0 if p.ndim < 2 else 0.01,
            }
        )
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.98))
    whole_balance = _balance(np.array(data.labels))
    idea_balance = _balance(np.array([y for i in data.ideas for *_, y in i]))
    batches = data.batches(plan.batch_pieces, rng)
    total, warm = len(batches), max(60, int(plan.warmup * len(batches)))
    seen, average, n = 0.0, None, 0
    best, kept_best = -1.0, None

    def copy_into(values) -> None:
        with torch.no_grad():
            for value, p in zip(values, network.parameters()):
                p.copy_(value)

    network.train()
    started = time.time()
    for step, rows in enumerate(batches, 1):
        rate = min(1.0, step / warm) * max(0.02, 1 - step / total)
        for group in optimizer.param_groups:
            group["lr"] = group["first"] * rate
        ids, mask, spread, owner, y, yi, w = make_batch(data, rows)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            whole, idea = network(ids, mask, spread, owner)
        losses = fn.cross_entropy(
            whole.float(),
            y,
            weight=whole_balance,
            label_smoothing=plan.smooth,
            ignore_index=-1,
            reduction="none",
        )
        loss = (losses * w).sum() / (w * (y >= 0)).sum().clamp(min=1)
        if idea is not None:
            losses = fn.cross_entropy(
                idea.float(),
                yi,
                weight=idea_balance,
                label_smoothing=plan.smooth,
                reduction="none",
            )
            wi = w[owner]
            loss = loss + plan.idea_weight * (losses * wi).sum() / wi.sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
        optimizer.step()
        value = loss.item()
        seen = value if step == 1 else 0.98 * seen + 0.02 * value
        if step >= plan.average_from * total and step % 10 == 0:
            n += 1
            with torch.no_grad():
                if average is None:
                    average = [p.clone() for p in network.parameters()]
                for kept, p in zip(average, network.parameters()):
                    kept.lerp_(p, 1 / n)
        if step % 50 == 0 or step == total:
            report(
                f"bước {step}/{total} · mất mát {seen:.3f} · "
                f"{time.time() - started:.0f} giây"
            )
        if check and (step % plan.check_every == 0 or step == total):
            score = check(network)
            network.train()
            report(f"  đúng {score:.1%} câu chưa học")
            if history is not None:
                history.append(
                    {"buoc": step, "mat_mat": seen, "chua_hoc": score}
                )
            if score > best:
                best = score
                kept_best = [p.detach().clone() for p in network.parameters()]
    if average is not None:
        copy_into(average)
    if check and check(network) < best:
        copy_into(kept_best)
    network.eval()
    return network


# ---------------------------------------------------------------
# Xuất sang NumPy
# ---------------------------------------------------------------
_LAYER_NAMES = {
    "query": "attention.self.query",
    "key": "attention.self.key",
    "value": "attention.self.value",
    "mix": "attention.output.dense",
    "wide": "intermediate.dense",
    "narrow": "output.dense",
}


def plain_weights(network) -> dict[str, np.ndarray]:
    """Trọng số với tên gọn dùng trong ``context.Transformer``; ma trận
    được chuyển vị để nhân bên phải (x W)."""
    state = {k: v.float().numpy() for k, v in network.state_dict().items()}
    first = "body.embeddings."
    kinds = state[first + "token_type_embeddings.weight"][0]
    place = state[first + "position_embeddings.weight"][: MAX_PIECES + 2]
    out = {
        "word": state[first + "word_embeddings.weight"],
        "place": (place + kinds).astype(np.float16),
        "start.scale": state[first + "LayerNorm.weight"],
        "start.shift": state[first + "LayerNorm.bias"],
    }
    depth = 1 + max(
        int(m[1]) for k in state if (m := re.search(r"layer\.(\d+)\.", k))
    )
    for i in range(depth):
        prefix = f"body.encoder.layer.{i}."
        for short, name in _LAYER_NAMES.items():
            out[f"{i}.{short}.w"] = state[f"{prefix}{name}.weight"].T.copy()
            out[f"{i}.{short}.b"] = state[f"{prefix}{name}.bias"]
        for short, name in (("mix", "attention.output"), ("narrow", "output")):
            norm = f"{prefix}{name}.LayerNorm."
            out[f"{i}.{short}.scale"] = state[norm + "weight"]
            out[f"{i}.{short}.shift"] = state[norm + "bias"]
    for head in ("whole", "idea"):
        for index, name in ((1, "first"), (4, "last")):
            out[f"{head}.{name}.w"] = state[f"{head}.{index}.weight"].T.copy()
            out[f"{head}.{name}.b"] = state[f"{head}.{index}.bias"]
    return out


def to_eight_bits(
    matrix: np.ndarray, axis: int
) -> tuple[np.ndarray, np.ndarray]:
    """Lượng tử hóa đối xứng: mỗi hàng hoặc cột một hệ số nhân."""
    scale = np.abs(matrix).max(axis=axis, keepdims=True) / 127
    scale[scale == 0] = 1
    small = np.clip(np.rint(matrix / scale), -127, 127).astype(np.int8)
    return small, scale.astype(np.float32)


def export_network(network, tokenizer, folder: Path, info: dict) -> None:
    """Ghi mạng ra ``folder``: các tệp trọng số nhỏ hơn 25 MB (đủ nhỏ để
    tải lên GitHub bằng trình duyệt), từ vựng, thông tin và nguồn gốc."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / ORIGIN_NAME).write_text(ORIGIN, encoding="utf-8")
    parts: list[dict] = [{}]
    size = 0
    for name, value in plain_weights(network).items():
        block = {name: value}
        if name == "word" or (name[0].isdigit() and name.endswith(".w")):
            axis = 1 if name == "word" else 0
            block[name], block[name + "#"] = to_eight_bits(value, axis)
        bytes_ = sum(v.nbytes for v in block.values())
        if size + bytes_ > PART_BYTES:
            parts.append({})
            size = 0
        parts[-1].update(block)
        size += bytes_
    names = [f"trong_so_{k}.npz" for k in range(1, len(parts) + 1)]
    for name, part in zip(names, parts):
        np.savez_compressed(folder / name, **part)
    pieces = sorted(tokenizer.ids, key=tokenizer.ids.get)
    merges = sorted(tokenizer.rank, key=tokenizer.rank.get)
    words = {"pieces": pieces, "merges": [" ".join(m) for m in merges]}
    (folder / VOCAB_NAME).write_text(
        json.dumps(words, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    heads = network.body.config.num_attention_heads
    (folder / INFO_NAME).write_text(
        json.dumps(
            {**info, "heads": heads, "parts": names},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


__all__ = [
    "BASE_MODEL",
    "Encoded",
    "TrainPlan",
    "accuracy",
    "build_network",
    "export_network",
    "load_tokenizer",
    "train_network",
]
