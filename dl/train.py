"""Train the final DL risk models.

Usage (from the repo root)::

    python -m dl.train              # GRU and LSTM, 5 seeds each, keep best on validation
    python -m dl.train --cell gru   # only one model
    python -m dl.train --regenerate # rebuild the dataset first

Hyperparameters come from ``dl/models/best_config.json`` (written by ``python -m dl.experiments``); ``DEFAULT_CONFIG`` is used if it does not exist.

Protocol:
    * weights are learned on the training split (class-weighted cross-entropy);
    * the validation split picks the best epoch (early stopping on macro-F1),
      the best seed (macro-F1), the calibration temperature, and the main model
      (``choose_main_model``: recall of the CriticalRisk rule);
    * the test split is never used here.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Callable, Dict, Iterable, List, Optional

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from .constants import (
    BEST_CONFIG_PATH,
    CRITICAL_THRESHOLD,
    DATASET_PATH,
    DATASET_SIZE,
    LABELS,
    MODEL_DIR,
    SEED,
)
from .dataset import featurize, fit_normalizer, rows_to_arrays, split_indices, subsample_train
from .generator import generate_dataset, load_dataset, save_dataset
from .model import RecurrentClassifier

DEFAULT_CONFIG = {
    "hidden_size": 32,
    "num_layers": 1,
    "dropout": 0.2,
    "lr": 1e-3,
    "batch_size": 64,
    "max_epochs": 80,
    "patience": 10,
    "n_train": None,  # None = whole training split
}
FINAL_SEEDS = (1, 2, 3, 4, 5)


# --------------------------------------------------------------------------
# Data and configuration
# --------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_or_generate(regenerate: bool = False) -> List[dict]:
    rows = None if regenerate or not DATASET_PATH.exists() else load_dataset()
    if rows is None or len(rows) != DATASET_SIZE:
        rows = generate_dataset(n=DATASET_SIZE)
        save_dataset(rows)
    return rows


def prepare_data(rows):
    """Return raw arrays, the fixed split and a normaliser fitted on the full train split."""
    X, y = rows_to_arrays(rows)
    splits = split_indices(y)
    return X, y, splits, fit_normalizer(X[splits["train"]])


def config_for(cell: str) -> Dict:
    """DEFAULT_CONFIG overridden by the tuned values in best_config.json."""
    cfg = dict(DEFAULT_CONFIG)
    if BEST_CONFIG_PATH.exists():
        best = json.loads(BEST_CONFIG_PATH.read_text(encoding="utf-8"))
        cfg.update(best["models"].get(cell, {}))
        cfg["n_train"] = best.get("n_train")
    return cfg


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------


def fit_temperature(logits: torch.Tensor, y: torch.Tensor) -> float:
    """Single-parameter temperature scaling (Guo et al., 2017)."""
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.05, max_iter=200)
    loss_fn = nn.CrossEntropyLoss()

    def closure():
        opt.zero_grad()
        loss = loss_fn(logits / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().item())


def train_model(cell: str, X, y, splits, seed: int = SEED, config: Optional[Dict] = None) -> Dict:
    """Train one model; returns a checkpoint dict (weights + everything needed to predict)."""
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    splits = subsample_train(splits, cfg["n_train"])
    tr, va = splits["train"], splits["val"]
    set_seed(seed)
    norm = fit_normalizer(X[tr])  # statistics from the training data actually used
    feats = torch.from_numpy(featurize(X, norm))
    labels = torch.from_numpy(y)

    model = RecurrentClassifier(
        cell=cell,
        input_size=feats.shape[2],
        hidden_size=cfg["hidden_size"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
    )
    # Class weights counter the deliberate imbalance (Critical is rarest).
    counts = np.bincount(y[tr], minlength=len(LABELS))
    weights = torch.tensor(len(tr) / (len(LABELS) * counts), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    gen = torch.Generator().manual_seed(seed)

    start_time = time.perf_counter()
    history = {"train_loss": [], "val_loss": [], "val_f1": []}
    best_f1, best_state, best_epoch, bad = -1.0, None, 0, 0
    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        perm = torch.from_numpy(tr)[torch.randperm(len(tr), generator=gen)]
        total = 0.0
        for start in range(0, len(perm), cfg["batch_size"]):
            b = perm[start : start + cfg["batch_size"]]
            opt.zero_grad()
            loss = loss_fn(model(feats[b]), labels[b])
            loss.backward()
            opt.step()
            total += loss.item() * len(b)

        model.eval()
        with torch.no_grad():
            v_logits = model(feats[va])
            v_loss = loss_fn(v_logits, labels[va]).item()
        v_f1 = float(f1_score(y[va], v_logits.argmax(1).numpy(), average="macro"))
        history["train_loss"].append(total / len(tr))
        history["val_loss"].append(v_loss)
        history["val_f1"].append(v_f1)

        if v_f1 > best_f1:
            best_f1, best_epoch, bad = v_f1, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        v_logits = model(feats[va])
    temperature = fit_temperature(v_logits, labels[va])

    # What the agent actually uses: does DL fire the CriticalRisk rule (Critical, p > 0.8)?
    v_probs = torch.softmax(v_logits / temperature, dim=1).numpy()
    crit = LABELS.index("Critical")
    fires = (v_probs.argmax(1) == crit) & (v_probs[:, crit] > CRITICAL_THRESHOLD)
    true_crit = y[va] == crit
    return {
        "cell": cell,
        "state_dict": best_state,
        "config": {**cfg, "input_size": int(feats.shape[2])},
        "norm": norm,
        "temperature": temperature,
        "val_rule_recall": float((fires & true_crit).sum() / true_crit.sum()),
        "val_false_alarms": int((fires & ~true_crit).sum()),
        "val_non_critical": int((~true_crit).sum()),
        "labels": list(LABELS),
        "history": history,
        "best_epoch": best_epoch,
        "val_f1": best_f1,
        "n_train": int(len(tr)),
        "n_params": count_parameters(model),
        "train_seconds": time.perf_counter() - start_time,
        "seed": seed,
    }


# --------------------------------------------------------------------------
# Parallel execution (one single-threaded training per process)
# --------------------------------------------------------------------------

_DATA: Dict = {}


def _init_worker() -> None:
    torch.set_num_threads(1)
    rows = load_dataset()
    X, y, splits, _ = prepare_data(rows)
    y_clean = np.array([LABELS.index(r["clean_label"]) for r in rows])
    _DATA.update(X=X, y=y, y_clean=y_clean, splits=splits)


def _job(spec: Dict) -> Dict:
    ckpt = train_model(spec["cell"], _DATA["X"], _DATA["y"], _DATA["splits"], spec["seed"], spec["config"])
    out = {"spec": spec, "ckpt": ckpt}
    if spec.get("evaluate"):
        from .experiments import evaluate_checkpoint  # local import avoids a cycle

        out["test"] = evaluate_checkpoint(ckpt, _DATA["X"], _DATA["y"], _DATA["y_clean"], _DATA["splits"])
    if not spec.get("keep_weights"):
        ckpt.pop("state_dict")
    return out


def run_parallel(specs: Iterable[Dict], on_done: Optional[Callable[[int, int], None]] = None) -> List[Dict]:
    specs = list(specs)
    workers = max(1, min(len(specs), (os.cpu_count() or 2) - 2))
    results = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
        futures = [pool.submit(_job, s) for s in specs]
        for i, fut in enumerate(as_completed(futures), 1):
            results.append(fut.result())
            if on_done:
                on_done(i, len(specs))
    return results


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Train the final DL risk models.")
    parser.add_argument("--cell", choices=["gru", "lstm", "all"], default="all")
    parser.add_argument("--regenerate", action="store_true")
    args = parser.parse_args(argv)

    load_or_generate(args.regenerate)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    cells = ["gru", "lstm"] if args.cell == "all" else [args.cell]
    specs = [
        {"cell": c, "seed": s, "config": config_for(c), "keep_weights": True}
        for c in cells
        for s in FINAL_SEEDS
    ]
    results = run_parallel(specs)
    all_runs = {}
    for cell in cells:
        runs = sorted((r["ckpt"] for r in results if r["spec"]["cell"] == cell), key=lambda c: c["seed"])
        for c in runs:
            print(
                f"[{cell}] seed {c['seed']}: val macro-F1 {c['val_f1']:.4f}, "
                f"CriticalRisk recall {c['val_rule_recall']:.3f} (epoch {c['best_epoch']})"
            )
        best = max(runs, key=lambda c: c["val_f1"])  # selected on validation, never on test
        best["seed_val_f1"] = {str(c["seed"]): c["val_f1"] for c in runs}
        torch.save(best, MODEL_DIR / f"{cell}.pt")
        print(f"[{cell}] kept seed {best['seed']} (T={best['temperature']:.3f}) -> {MODEL_DIR / f'{cell}.pt'}")
        all_runs[cell] = runs
    if set(all_runs) == {"gru", "lstm"}:
        choose_main_model(all_runs)


def choose_main_model(all_runs: Dict[str, List[Dict]]) -> str:
    """Pick the model the agent uses, on VALIDATION, by what DL is used for in the agent.

    Criterion: recall of the CriticalRisk rule (true Critical patients predicted
    Critical with p > 0.8), mean over the seeds. Missing a critical patient is the
    costliest error. If the gap is within one seed std, keep the model with fewer
    parameters. Written to best_config.json as "main_model".
    """
    stats = {}
    for cell, runs in all_runs.items():
        rec = [c["val_rule_recall"] for c in runs]
        stats[cell] = {
            "rule_recall_mean": float(np.mean(rec)),
            "rule_recall_std": float(np.std(rec)),
            "false_alarm_rate_mean": float(np.mean([c["val_false_alarms"] / c["val_non_critical"] for c in runs])),
            "val_macro_f1_mean": float(np.mean([c["val_f1"] for c in runs])),
            "n_params": runs[0]["n_params"],
        }
    gru, lstm = stats["gru"], stats["lstm"]
    gap = lstm["rule_recall_mean"] - gru["rule_recall_mean"]
    noise = max(gru["rule_recall_std"], lstm["rule_recall_std"])
    if abs(gap) <= noise:
        main = min(stats, key=lambda c: stats[c]["n_params"])
        reason = f"tie (|gap| {abs(gap):.4f} <= std {noise:.4f}): fewer parameters"
    else:
        main = "lstm" if gap > 0 else "gru"
        reason = f"higher CriticalRisk recall (gap {abs(gap):.4f} > std {noise:.4f})"

    best = json.loads(BEST_CONFIG_PATH.read_text(encoding="utf-8")) if BEST_CONFIG_PATH.exists() else {}
    best["main_model"] = main
    best["main_model_selection"] = {
        "criterion": "validation recall of CriticalRisk rule (Critical and p > 0.8), mean over seeds; "
        "tie (<= 1 std) -> fewer parameters",
        "reason": reason,
        "stats": stats,
    }
    BEST_CONFIG_PATH.write_text(json.dumps(best, indent=2), encoding="utf-8")
    print(f"Main model: {main.upper()} ({reason})")
    return main


if __name__ == "__main__":
    main()
