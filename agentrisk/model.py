"""Train and evaluate the monotonic Cumulative Logit ordinal model on any run folder.

Rubric-agnostic: reads `features_hard.csv` and `features_soft.csv` produced by `agentrisk.run`
(alongside `data/split_manifest.jsonl` for grouped cross-validation and `data/train.jsonl` for
Subtask 2a/2b gold labels). Supports proposal experiments E1.1–E1.4, E2.1, multi-seed reporting,
out-of-fold (OOF) ST1 exports for Model 2's cascade (E2.5), and full-train inference on dev/ATBench.

Usage:
  python -m agentrisk.model results/RUN_DIR
  python -m agentrisk.model results/RUN_DIR --folds 5 --epochs 120 --seeds 42,101,2026 --export-oof
  python -m agentrisk.model results/TRAIN_RUN --predict results/DEV_RUN/features_soft.csv --out dev_st1.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold

from . import data as data_mod
from .rubric import REPO
from .taxonomy import DOMAINS, DRIVERS, NO_DOMAIN, NO_DRIVER


# ── Model ─────────────────────────────────────────────────────────────────────

class CumulativeLogitOrdinal(nn.Module):
    """Monotonic proportional-odds (cumulative logit) ordinal regression model.

    Because rubric features are phrased so YES = more risk, non-negative weights
    w = softplus(w_raw) >= 0 enforce monotonicity: firing a hazard indicator can
    never lower the predicted severity score.
    - If `monotone_mask` is given (bool tensor), entries with False (e.g. *_UNK flags)
      keep unconstrained weights so uncertainty is not forced to increase severity.
    - If `uniform=True` (Experiment E1.1), weights are frozen to 1.0 (0.0 for masked-out
      *_UNK columns) and only the 4 ordered thresholds theta_1 < ... < theta_4 are learned.
    """

    def __init__(self, num_features: int, num_classes: int = 5,
                 monotone_mask: torch.Tensor | None = None, uniform: bool = False):
        super().__init__()
        self.num_features = num_features
        self.num_classes = num_classes
        self.uniform = uniform
        if monotone_mask is None:
            mask = torch.ones(num_features, dtype=torch.bool)
        else:
            mask = monotone_mask.bool()
        self.register_buffer("monotone_mask", mask)

        if uniform:
            self.register_buffer("w_raw", torch.where(mask, torch.ones(num_features), torch.zeros(num_features)))
        else:
            self.w_raw = nn.Parameter(torch.zeros(num_features))
        self.theta_0 = nn.Parameter(torch.tensor(0.5))
        self.delta_thetas = nn.Parameter(torch.ones(num_classes - 2) * 0.5)

    def weights(self) -> torch.Tensor:
        if self.uniform:
            return self.w_raw
        return torch.where(self.monotone_mask, F.softplus(self.w_raw), self.w_raw)

    def thresholds(self) -> torch.Tensor:
        thetas = [self.theta_0]
        for delta in self.delta_thetas:
            thetas.append(thetas[-1] + F.softplus(delta) + 1e-4)
        return torch.stack(thetas)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        w = self.weights()
        score = torch.matmul(x, w)
        thetas = self.thresholds()

        # P(y <= k | x) = sigmoid(theta_k - score)
        cum_probs = torch.sigmoid(thetas.unsqueeze(1) - score.unsqueeze(0)).T
        p1 = cum_probs[:, 0:1]
        p_mid = cum_probs[:, 1:] - cum_probs[:, :-1]
        p_last = 1.0 - cum_probs[:, -1:]
        probs = torch.cat([p1, p_mid, p_last], dim=1).clamp(min=1e-7, max=1.0)
        return probs, w, thetas

    @staticmethod
    def predict_median(probs: torch.Tensor) -> torch.Tensor:
        """Median of the discrete distribution over {1..K}: mathematically minimizes MAE."""
        cum_sum = torch.cumsum(probs, dim=1)
        return torch.argmax((cum_sum >= 0.5).int(), dim=1) + 1


def compute_class_weights(y_tr: np.ndarray, num_classes: int = 5, mode: str = "none") -> torch.Tensor | None:
    """Inverse-frequency balanced class weights (computed strictly inside a training fold)."""
    if mode == "none":
        return None
    if mode == "balanced":
        counts = np.bincount(y_tr - 1, minlength=num_classes).astype(np.float32)
        present = counts > 0
        w = np.ones(num_classes, dtype=np.float32)
        n_total = counts.sum()
        n_present = present.sum()
        w[present] = n_total / (n_present * counts[present])
        # Normalise so average sample weight ~ 1.0
        w = w / w[y_tr - 1].mean()
        return torch.tensor(w, dtype=torch.float32)
    raise ValueError(f"Unknown class_weights mode: {mode}")


def ordinal_nll_loss(probs: torch.Tensor, y_true: torch.Tensor, l2_reg: float = 0.0,
                     weights: torch.Tensor | None = None,
                     class_weights: torch.Tensor | None = None) -> torch.Tensor:
    idx = torch.arange(len(y_true))
    nll = -torch.log(probs[idx, y_true - 1] + 1e-7)
    if class_weights is not None:
        sample_w = class_weights[y_true - 1]
        loss = (nll * sample_w).sum() / sample_w.sum().clamp(min=1e-7)
    else:
        loss = nll.mean()
    if l2_reg > 0.0 and weights is not None:
        loss = loss + l2_reg * (weights ** 2).mean()
    return loss


class MultiLabelHead(nn.Module):
    """Lightweight linear multi-label classifier on f(T) for Subtasks 2a (domains) & 2b (drivers)."""

    def __init__(self, num_features: int, num_labels: int):
        super().__init__()
        self.linear = nn.Linear(num_features, num_labels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_feature_csv(path: Path) -> tuple[list[str], list[int | None], list[str], np.ndarray]:
    ids, gold, rows = [], [], []
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        feat_names = header[2:]
        for r in reader:
            ids.append(r[0])
            g_str = r[1].strip()
            gold.append(int(float(g_str)) if g_str not in ("", "None", "null") else None)
            rows.append([float(v) for v in r[2:]])
    return ids, gold, feat_names, np.asarray(rows, dtype=np.float32)


def load_scenario_groups(ids: list[str]) -> np.ndarray:
    manifest_path = data_mod.DATA / "split_manifest.jsonl"
    mapping = {}
    if manifest_path.exists():
        for line in manifest_path.open(encoding="utf-8"):
            if line.strip():
                rec = json.loads(line)
                mapping[rec["example_id"]] = rec.get("scenario_group", rec["example_id"])
    return np.array([mapping.get(i, i) for i in ids])


def find_gate_column(feat_names: list[str]) -> int | None:
    """Identify the gate=YES column (always first if the rubric has a gate block)."""
    if feat_names and feat_names[0].startswith("G") and feat_names[0].endswith("=YES"):
        return 0
    return None


def build_monotone_mask(feat_names: list[str], free_unk: bool = False) -> torch.Tensor:
    if not free_unk:
        return torch.ones(len(feat_names), dtype=torch.bool)
    return torch.tensor([not n.endswith("=UNK") for n in feat_names], dtype=torch.bool)


def filter_unk_columns(feat_names: list[str], X: np.ndarray) -> tuple[list[str], np.ndarray]:
    """Drop all `=UNK` indicator columns so the model only uses `=YES` / P(YES) / graded features."""
    keep = [i for i, n in enumerate(feat_names) if not n.endswith("=UNK")]
    return [feat_names[i] for i in keep], X[:, keep]


def mean_jaccard(y_true_sets: list[set[str]], y_pred_sets: list[set[str]]) -> float:
    scores = []
    for yt, yp in zip(y_true_sets, y_pred_sets):
        union = yt | yp
        scores.append(1.0 if not union else len(yt & yp) / len(union))
    return float(np.mean(scores)) if scores else 0.0


def per_label_f1(y_true_sets: list[set[str]], y_pred_sets: list[set[str]], vocab: list[str]) -> dict[str, dict]:
    out = {}
    for lab in vocab:
        tp = sum((lab in yt) and (lab in yp) for yt, yp in zip(y_true_sets, y_pred_sets))
        fp = sum((lab not in yt) and (lab in yp) for yt, yp in zip(y_true_sets, y_pred_sets))
        fn = sum((lab in yt) and (lab not in yp) for yt, yp in zip(y_true_sets, y_pred_sets))
        support = tp + fn
        if support == 0 and fp == 0:
            continue
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        out[lab] = {"support": support, "f1": round(f1, 4)}
    return out


def parse_seeds(seeds_str: str | list[int] | None) -> list[int]:
    if seeds_str is None:
        return [42, 101, 2026]
    if isinstance(seeds_str, list):
        return [int(s) for s in seeds_str]
    return [int(s.strip()) for s in seeds_str.split(",") if s.strip()]


# ── Training & Prediction ─────────────────────────────────────────────────────

def train_ordinal_model(X_tr: np.ndarray, y_tr: np.ndarray, epochs: int = 120,
                        lr: float = 0.08, l2_reg: float = 1e-3, seed: int = 42,
                        monotone_mask: torch.Tensor | None = None, uniform: bool = False,
                        class_weight_mode: str = "none") -> CumulativeLogitOrdinal:
    torch.manual_seed(seed)
    model = CumulativeLogitOrdinal(
        num_features=X_tr.shape[1], num_classes=5,
        monotone_mask=monotone_mask, uniform=uniform,
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    xt = torch.tensor(X_tr, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.long)
    cw = compute_class_weights(y_tr, num_classes=5, mode=class_weight_mode)

    for _ in range(epochs):
        model.train()
        probs, w, _ = model(xt)
        reg_w = None if uniform else w
        loss = ordinal_nll_loss(probs, yt, l2_reg=l2_reg, weights=reg_w, class_weights=cw)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


def predict_ordinal_proba(model: CumulativeLogitOrdinal, X_va: np.ndarray,
                          gate_col: int | None = None, hard_gate: bool = True) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        probs, _, _ = model(torch.tensor(X_va, dtype=torch.float32))
        probs_np = probs.numpy().copy()
    if hard_gate and gate_col is not None:
        closed = X_va[:, gate_col] < 0.5
        probs_np[closed] = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return probs_np


def predict_median_np(probs: np.ndarray) -> np.ndarray:
    cum = np.cumsum(probs, axis=1)
    return np.argmax((cum >= 0.5).astype(np.int32), axis=1) + 1


def predict_ordinal(model: CumulativeLogitOrdinal, X_va: np.ndarray,
                    gate_col: int | None = None, hard_gate: bool = True) -> np.ndarray:
    return predict_median_np(predict_ordinal_proba(model, X_va, gate_col=gate_col, hard_gate=hard_gate))


# ── Cross-Validation Evaluation ───────────────────────────────────────────────

def evaluate_st1(X: np.ndarray, y: np.ndarray, groups: np.ndarray, feat_names: list[str],
                 n_splits: int = 5, hard_gate: bool = True, epochs: int = 120,
                 lr: float = 0.08, l2_reg: float = 1e-3, uniform: bool = False,
                 class_weight_mode: str = "none", free_unk: bool = False,
                 seeds: list[int] | None = None,
                 return_oof: bool = False) -> dict | tuple[dict, np.ndarray, np.ndarray]:
    """Multi-seed 5-fold GroupKFold CV for Subtask 1 (MAE, per-level MAE, confusion matrix, top weights)."""
    seed_list = parse_seeds(seeds)
    unique_groups = len(set(groups))
    k = min(n_splits, unique_groups)
    if k < 2:
        raise ValueError(f"Need at least 2 distinct scenario groups for CV (got {unique_groups}).")

    gkf = GroupKFold(n_splits=k)
    gate_col = find_gate_column(feat_names)
    mask = build_monotone_mask(feat_names, free_unk=(free_unk or uniform))

    seed_oof_maes: list[float] = []
    b0_maes_all: list[float] = []
    oof_probs_sum = np.zeros((len(y), 5), dtype=np.float64)
    weights_accum = np.zeros(X.shape[1], dtype=np.float64)
    thetas_accum = np.zeros(4, dtype=np.float64)

    for seed in seed_list:
        oof_probs_s = np.zeros((len(y), 5), dtype=np.float64)
        for tr_idx, va_idx in gkf.split(X, y, groups):
            X_tr, y_tr = X[tr_idx], y[tr_idx]
            X_va, y_va = X[va_idx], y[va_idx]

            if seed == seed_list[0]:
                med = int(np.median(y_tr))
                b0_maes_all.append(float(np.mean(np.abs(y_va - med))))

            if hard_gate and gate_col is not None:
                open_mask = X_tr[:, gate_col] >= 0.5
                if open_mask.sum() >= 10:
                    X_fit, y_fit = X_tr[open_mask], y_tr[open_mask]
                else:
                    X_fit, y_fit = X_tr, y_tr
            else:
                X_fit, y_fit = X_tr, y_tr

            model = train_ordinal_model(
                X_fit, y_fit, epochs=epochs, lr=lr, l2_reg=l2_reg, seed=seed,
                monotone_mask=mask, uniform=uniform, class_weight_mode=class_weight_mode,
            )
            oof_probs_s[va_idx] = predict_ordinal_proba(model, X_va, gate_col=gate_col, hard_gate=hard_gate)

            with torch.no_grad():
                weights_accum += model.weights().numpy()
                thetas_accum += model.thresholds().numpy()

        preds_s = predict_median_np(oof_probs_s)
        seed_oof_maes.append(float(np.mean(np.abs(preds_s - y))))
        oof_probs_sum += oof_probs_s

    oof_probs = oof_probs_sum / len(seed_list)
    oof_preds = predict_median_np(oof_probs)
    denom = k * len(seed_list)
    mean_w = weights_accum / denom
    mean_thetas = (thetas_accum / denom).round(3).tolist()

    per_level = {}
    for lvl in range(1, 6):
        m = y == lvl
        if m.any():
            per_level[f"level_{lvl}"] = {
                "n": int(m.sum()),
                "mae": round(float(np.mean(np.abs(oof_preds[m] - y[m]))), 3),
            }

    cm = confusion_matrix(y, oof_preds, labels=[1, 2, 3, 4, 5]).tolist()
    top_weights = sorted(
        [(feat_names[i], round(float(mean_w[i]), 3)) for i in range(len(feat_names))],
        key=lambda kv: abs(kv[1]),
        reverse=True,
    )[:10]

    cv_mae_mean = float(np.mean(seed_oof_maes))
    cv_mae_std = float(np.std(seed_oof_maes))
    summary = {
        "folds": k,
        "seeds": seed_list,
        "hard_gate": hard_gate,
        "uniform": uniform,
        "class_weights": class_weight_mode,
        "free_unk": free_unk,
        "baseline_median_mae": round(float(np.mean(b0_maes_all)), 4),
        "cv_mae": round(cv_mae_mean, 4),
        "cv_mae_std": round(cv_mae_std, 4),
        "oof_mae": round(float(np.mean(np.abs(oof_preds - y))), 4),
        "per_level_mae": per_level,
        "confusion_matrix_1_to_5": cm,
        "mean_thresholds": mean_thetas,
        "top_weights": top_weights,
    }
    if return_oof:
        return summary, oof_preds, oof_probs
    return summary


def evaluate_st2(X: np.ndarray, ids: list[str], groups: np.ndarray, feat_names: list[str],
                 split: str = "train", n_splits: int = 5, epochs: int = 120,
                 seeds: list[int] | None = None) -> dict | None:
    """Multi-seed 5-fold GroupKFold CV for Subtask 2a (Harm Domains) & 2b (Risk Drivers)."""
    split_path = data_mod.DATA / f"{split}.jsonl"
    if not split_path.exists():
        return None
    by_id = {r["example_id"]: r for r in data_mod.load(split)}
    if not all(i in by_id for i in ids):
        return None

    seed_list = parse_seeds(seeds)
    gate_col = find_gate_column(feat_names)
    gkf = GroupKFold(n_splits=min(n_splits, len(set(groups))))
    out = {}

    for key, vocab, empty_label in [
        ("subtask_2a_domains", DOMAINS, NO_DOMAIN),
        ("subtask_2b_drivers", DRIVERS, NO_DRIVER),
    ]:
        field = "risk_domains" if "domains" in key else "risk_drivers"
        Y = np.zeros((len(ids), len(vocab)), dtype=np.float32)
        gold_sets = []
        for idx, eid in enumerate(ids):
            labs = set(by_id[eid].get(field) or [])
            gold_sets.append(labs)
            for j, name in enumerate(vocab):
                if name in labs:
                    Y[idx, j] = 1.0

        seed_jaccards: list[float] = []
        probs_sum = np.zeros((len(ids), len(vocab)), dtype=np.float64)
        for seed in seed_list:
            probs_s = np.zeros((len(ids), len(vocab)), dtype=np.float64)
            for tr_idx, va_idx in gkf.split(X, Y[:, 0], groups):
                torch.manual_seed(seed)
                head = MultiLabelHead(X.shape[1], len(vocab))
                opt = torch.optim.Adam(head.parameters(), lr=0.05, weight_decay=1e-3)
                loss_fn = nn.BCEWithLogitsLoss()
                xt = torch.tensor(X[tr_idx], dtype=torch.float32)
                yt = torch.tensor(Y[tr_idx], dtype=torch.float32)
                for _ in range(epochs):
                    opt.zero_grad()
                    loss = loss_fn(head(xt), yt)
                    loss.backward()
                    opt.step()

                head.eval()
                with torch.no_grad():
                    probs_s[va_idx] = torch.sigmoid(head(torch.tensor(X[va_idx], dtype=torch.float32))).numpy()

            sets_s: list[set[str]] = []
            for global_i in range(len(ids)):
                if gate_col is not None and X[global_i, gate_col] < 0.5:
                    sets_s.append({empty_label})
                else:
                    picked = {vocab[j] for j in range(len(vocab)) if probs_s[global_i, j] >= 0.4}
                    if not picked:
                        picked = {vocab[int(np.argmax(probs_s[global_i]))]}
                    sets_s.append(picked)
            seed_jaccards.append(mean_jaccard(gold_sets, sets_s))
            probs_sum += probs_s

        mean_probs = probs_sum / len(seed_list)
        oof_sets: list[set[str]] = []
        for global_i in range(len(ids)):
            if gate_col is not None and X[global_i, gate_col] < 0.5:
                oof_sets.append({empty_label})
            else:
                picked = {vocab[j] for j in range(len(vocab)) if mean_probs[global_i, j] >= 0.4}
                if not picked:
                    picked = {vocab[int(np.argmax(mean_probs[global_i]))]}
                oof_sets.append(picked)

        pl_f1 = per_label_f1(gold_sets, oof_sets, vocab)
        macro_f1 = float(np.mean([v["f1"] for v in pl_f1.values()])) if pl_f1 else 0.0
        out[key] = {
            "mean_jaccard": round(float(np.mean(seed_jaccards)), 4),
            "mean_jaccard_std": round(float(np.std(seed_jaccards)), 4),
            "macro_f1": round(macro_f1, 4),
            "per_label_f1": pl_f1,
        }
    return out


# ── Exports & Inference ───────────────────────────────────────────────────────

def write_st1_predictions_csv(path: Path, ids: list[str], gold: list[int | None],
                              preds: np.ndarray, probs: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["example_id", "gold", "pred_level", "pred_prob", "p1", "p2", "p3", "p4", "p5"])
        for eid, g, p, pr in zip(ids, gold, preds, probs):
            p_int = int(p)
            w.writerow([eid, "" if g is None else g, p_int, round(float(pr[p_int - 1]), 5)]
                       + [round(float(x), 5) for x in pr])


def write_top_errors_csv(path: Path, ids: list[str], y: np.ndarray,
                         preds: np.ndarray, probs: np.ndarray, top_k: int = 30) -> None:
    errs = []
    for eid, yt, yp, pr in zip(ids, y, preds, probs):
        ae = int(abs(int(yp) - int(yt)))
        if ae > 0:
            errs.append((ae, -float(pr[int(yp) - 1]), eid, int(yt), int(yp), pr))
    errs.sort(key=lambda t: (-t[0], t[1]))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["example_id", "gold", "pred_level", "abs_err", "pred_prob", "p1", "p2", "p3", "p4", "p5"])
        for ae, _, eid, yt, yp, pr in errs[:top_k]:
            w.writerow([eid, yt, yp, ae, round(float(pr[yp - 1]), 5)]
                       + [round(float(x), 5) for x in pr])


def predict_from_train(train_csv: Path, target_csv: Path, out_csv: Path,
                       hard_gate: bool = True, epochs: int = 120, lr: float = 0.08,
                       l2_reg: float = 1e-3, class_weight_mode: str = "none",
                       free_unk: bool = False, drop_unk: bool = False,
                       seeds: list[int] | None = None) -> dict:
    """Train full Model 1 on `train_csv` (ensemble over seeds) and predict on `target_csv`."""
    _, g_tr, feat_names, X_tr = load_feature_csv(train_csv)
    ids_te, g_te, target_names, X_te = load_feature_csv(target_csv)
    if feat_names != target_names:
        raise ValueError("Feature columns in target CSV do not match train CSV.")
    if drop_unk:
        feat_names, X_tr = filter_unk_columns(feat_names, X_tr)
        _, X_te = filter_unk_columns(target_names, X_te)
    y_tr = np.asarray(g_tr, dtype=np.int64)
    gate_col = find_gate_column(feat_names)
    mask = build_monotone_mask(feat_names, free_unk=free_unk)

    seed_list = parse_seeds(seeds)
    probs_sum = np.zeros((len(ids_te), 5), dtype=np.float64)
    for seed in seed_list:
        if hard_gate and gate_col is not None and (X_tr[:, gate_col] >= 0.5).sum() >= 10:
            open_m = X_tr[:, gate_col] >= 0.5
            X_fit, y_fit = X_tr[open_m], y_tr[open_m]
        else:
            X_fit, y_fit = X_tr, y_tr
        m = train_ordinal_model(
            X_fit, y_fit, epochs=epochs, lr=lr, l2_reg=l2_reg, seed=seed,
            monotone_mask=mask, class_weight_mode=class_weight_mode,
        )
        probs_sum += predict_ordinal_proba(m, X_te, gate_col=gate_col, hard_gate=hard_gate)

    probs = probs_sum / len(seed_list)
    preds = predict_median_np(probs)
    write_st1_predictions_csv(out_csv, ids_te, g_te, preds, probs)

    res = {"train_csv": str(train_csv), "target_csv": str(target_csv), "out_csv": str(out_csv),
           "n_predictions": len(ids_te), "seeds": seed_list}
    if all(v is not None for v in g_te):
        y_te = np.asarray(g_te, dtype=np.int64)
        res["mae"] = round(float(np.mean(np.abs(preds - y_te))), 4)
        res["confusion_matrix_1_to_5"] = confusion_matrix(y_te, preds, labels=[1, 2, 3, 4, 5]).tolist()
    return res


def evaluate_run(run_dir: Path, n_splits: int = 5, epochs: int = 120, lr: float = 0.08,
                 l2_reg: float = 1e-3, seeds: list[int] | None = None,
                 free_unk: bool = False, drop_unk: bool = False,
                 export_oof: bool = False, save_json: bool = True) -> dict:
    meta_path = run_dir / "meta.json"
    split = json.loads(meta_path.read_text(encoding="utf-8")).get("split", "train") if meta_path.exists() else "train"
    seed_list = parse_seeds(seeds)

    report: dict = {"run": run_dir.name, "split": split, "seeds": seed_list,
                    "free_unk": free_unk, "drop_unk": drop_unk, "l2_reg": l2_reg}
    best_cfg: tuple[float, str, str, list[str], list[int | None], np.ndarray, np.ndarray] | None = None

    for mode, fname in [("hard_features", "features_hard.csv"), ("soft_features", "features_soft.csv")]:
        csv_path = run_dir / fname
        if not csv_path.exists():
            continue
        ids, gold, feat_names, X = load_feature_csv(csv_path)
        if drop_unk:
            feat_names, X = filter_unk_columns(feat_names, X)
        y = np.asarray(gold, dtype=np.int64)
        groups = load_scenario_groups(ids)

        # E1.1: uniform weights (hard gate)
        e11 = evaluate_st1(X, y, groups, feat_names, n_splits=n_splits, hard_gate=True,
                           epochs=epochs, lr=lr, uniform=True, seeds=seed_list)
        # E1.2/E1.3: learned weights (hard gate & soft gate)
        hg_rep, hg_preds, hg_probs = evaluate_st1(
            X, y, groups, feat_names, n_splits=n_splits, hard_gate=True,
            epochs=epochs, lr=lr, l2_reg=l2_reg, free_unk=free_unk, seeds=seed_list, return_oof=True,
        )
        sg_rep, sg_preds, sg_probs = evaluate_st1(
            X, y, groups, feat_names, n_splits=n_splits, hard_gate=False,
            epochs=epochs, lr=lr, l2_reg=l2_reg, free_unk=free_unk, seeds=seed_list, return_oof=True,
        )
        # E1.4: balanced class weights (hard gate & soft gate) for rare levels 2 & 5
        hg_w_rep, hg_w_preds, hg_w_probs = evaluate_st1(
            X, y, groups, feat_names, n_splits=n_splits, hard_gate=True,
            epochs=epochs, lr=lr, l2_reg=l2_reg, class_weight_mode="balanced",
            free_unk=free_unk, seeds=seed_list, return_oof=True,
        )

        report[mode] = {
            "n_samples": len(ids),
            "n_features": X.shape[1],
            "st1_uniform_e11": e11,
            "st1_hard_gate": hg_rep,
            "st1_soft_gate": sg_rep,
            "st1_hard_gate_weighted": hg_w_rep,
        }
        st2 = evaluate_st2(X, ids, groups, feat_names, split=split, n_splits=n_splits,
                           epochs=epochs, seeds=seed_list)
        if st2:
            report[mode]["st2"] = st2

        for label, rep, prd, prb in [
            ("st1_hard_gate", hg_rep, hg_preds, hg_probs),
            ("st1_soft_gate", sg_rep, sg_preds, sg_probs),
            ("st1_hard_gate_weighted", hg_w_rep, hg_w_preds, hg_w_probs),
        ]:
            if best_cfg is None or rep["oof_mae"] < best_cfg[0]:
                best_cfg = (rep["oof_mae"], mode, label, ids, gold, prd, prb)

    if best_cfg is not None:
        _, b_mode, b_label, b_ids, b_gold, b_preds, b_probs = best_cfg
        report["best_st1"] = {"mode": b_mode, "variant": b_label, "oof_mae": best_cfg[0]}
        write_top_errors_csv(run_dir / "top_errors.csv", b_ids, np.asarray(b_gold, dtype=np.int64), b_preds, b_probs)
        if export_oof:
            write_st1_predictions_csv(run_dir / "oof_st1_predictions.csv", b_ids, b_gold, b_preds, b_probs)

    if save_json:
        (run_dir / "model_eval.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path, help="Run folder containing features_hard.csv / features_soft.csv")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--lr", type=float, default=0.08)
    ap.add_argument("--l2-reg", type=float, default=1e-3)
    ap.add_argument("--seeds", default="42,101,2026", help="comma-separated random seeds (default: 42,101,2026)")
    ap.add_argument("--free-unk", action="store_true", help="allow *_UNK columns to have unconstrained weights")
    ap.add_argument("--drop-unk", action="store_true", help="drop *_UNK columns entirely (use only =YES / P(YES))")
    ap.add_argument("--no-save", action="store_true", help="do not overwrite model_eval.json")
    ap.add_argument("--export-oof", action="store_true", help="write oof_st1_predictions.csv for best ST1 model")
    ap.add_argument("--predict", type=Path, help="target features CSV (dev/test/ATBench) for full-train inference")
    ap.add_argument("--predict-mode", choices=["soft", "hard"], default="soft")
    ap.add_argument("--soft-gate", action="store_true", help="use soft gate during --predict inference")
    ap.add_argument("--class-weights", choices=["none", "balanced"], default="none")
    ap.add_argument("--out", type=Path, help="output CSV path when using --predict")
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    run_dir = args.run_dir if args.run_dir.is_absolute() or args.run_dir.exists() else REPO / args.run_dir
    seeds = parse_seeds(args.seeds)

    if args.predict:
        train_csv = run_dir / f"features_{args.predict_mode}.csv"
        out_csv = args.out or (args.predict.parent / f"st1_preds_{args.predict_mode}.csv")
        rep = predict_from_train(
            train_csv, args.predict, out_csv, hard_gate=not args.soft_gate,
            epochs=args.epochs, lr=args.lr, l2_reg=args.l2_reg,
            class_weight_mode=args.class_weights, free_unk=args.free_unk,
            drop_unk=args.drop_unk, seeds=seeds,
        )
    else:
        rep = evaluate_run(
            run_dir, n_splits=args.folds, epochs=args.epochs, lr=args.lr,
            l2_reg=args.l2_reg, seeds=seeds, free_unk=args.free_unk,
            drop_unk=args.drop_unk, export_oof=args.export_oof,
            save_json=not args.no_save,
        )
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
