"""Supervised MGT-detector fine-tuning: a thin wrapper over HF
SequenceClassification so the Kaggle notebook stays declarative. Trains on the clean
train split only; scores any split. Higher score = more AI (label 1)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TrainConfig:
    model_id: str
    max_len: int = 512
    lr: float = 2e-5
    epochs: int = 3
    batch_size: int = 16
    seed: int = 20260707
    amp: bool = True  # fp16 mixed precision; auto-disabled for DeBERTa (see fit)
    warmup_ratio: float = 0.1  # linear warmup fraction; DeBERTa diverges without it
    max_grad_norm: float = 1.0  # gradient clipping


class SupervisedDetector:
    """Fine-tune an encoder (XLM-R, BanglaBERT, mDeBERTa) for human/AI classification."""

    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        self._model = None
        self._tok = None

    def _build(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(self.cfg.model_id)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.cfg.model_id, num_labels=2
        )
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model.to(self._device)

    def fit(self, texts: list[str], labels: list[int]) -> None:
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from transformers import get_linear_schedule_with_warmup

        self._build()
        set_seed(self.cfg.seed)
        # DeBERTa-v3 needs two accommodations the other encoders do not. (1) Its disentangled
        # attention yields fp16 param grads under autocast, which GradScaler.unscale_ rejects
        # ("Attempting to unscale FP16 gradients"); fall back to fp32 (halve the batch so it
        # still fits a 16GB T4). (2) It diverges to NaN loss at lr 2e-5 with no warmup, so use
        # a lower lr. Warmup + gradient clipping (below) are applied to all models.
        is_deberta = "deberta" in self.cfg.model_id.lower()
        amp = self.cfg.amp and self._device == "cuda" and not is_deberta
        batch_size = self.cfg.batch_size // 2 if (is_deberta and not amp) else self.cfg.batch_size
        lr = 1e-5 if is_deberta else self.cfg.lr
        enc = self._tok(
            texts, truncation=True, max_length=self.cfg.max_len, padding=True,
            return_tensors="pt",
        )
        ds = TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(labels))
        dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
        opt = torch.optim.AdamW(self._model.parameters(), lr=lr)
        total_steps = len(dl) * self.cfg.epochs
        sched = get_linear_schedule_with_warmup(
            opt, int(self.cfg.warmup_ratio * total_steps), total_steps
        )
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        # Self-identifying banner: confirms the hardened code is actually running on Kaggle
        # (an all-NaN parquet otherwise looks identical whether new or stale code ran).
        print(
            f"[supervised.fit] model={self.cfg.model_id} amp={amp} lr={lr} "
            f"batch={batch_size} warmup={self.cfg.warmup_ratio} clip={self.cfg.max_grad_norm} "
            f"steps={total_steps}",
            flush=True,
        )
        self._model.train()
        step = 0
        for _ in range(self.cfg.epochs):
            for ids, mask, y in dl:
                ids, mask, y = ids.to(self._device), mask.to(self._device), y.to(self._device)
                opt.zero_grad()
                with torch.autocast(self._device, enabled=amp):
                    out = self._model(input_ids=ids, attention_mask=mask, labels=y)
                # Fail fast: a non-finite loss means divergence. Abort loudly instead of
                # training to all-NaN weights and silently pushing a useless parquet.
                if not torch.isfinite(out.loss):
                    raise RuntimeError(
                        f"non-finite loss at step {step} (model={self.cfg.model_id}, lr={lr}); "
                        "training diverged before any parquet is written"
                    )
                if step % 50 == 0:
                    print(f"[supervised.fit] step {step}/{total_steps} loss={out.loss.item():.4f}",
                          flush=True)
                scaler.scale(out.loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(self._model.parameters(), self.cfg.max_grad_norm)
                scaler.step(opt)
                scaler.update()
                sched.step()
                step += 1

    def score(self, texts: list[str], batch_size: int = 32) -> list[float]:
        import torch

        self._model.eval()
        scores: list[float] = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                enc = self._tok(
                    texts[i : i + batch_size], truncation=True, max_length=self.cfg.max_len,
                    padding=True, return_tensors="pt",
                ).to(self._device)
                logits = self._model(**enc).logits
                p_ai = torch.softmax(logits, dim=-1)[:, 1]
                scores.extend(p_ai.cpu().tolist())
        return scores


def set_seed(seed: int) -> None:
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
