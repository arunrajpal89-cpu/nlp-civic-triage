"""End-to-end fine-tuning of a multilingual BERT for department + urgency (CPU-friendly).

    python -m src.classify.finetune                       # bert-base-multilingual-cased, 3 epochs
    python -m src.classify.finetune --model ai4bharat/indic-bert --epochs 4

Trains one sequence-classification head per target on data/splits/train_aug.csv (or train.csv),
selects the best epoch on val.csv macro-F1, and scores:
  - test.csv (template test split)
  - data/real/test_real_llm.csv (real Reddit posts, LLM-labelled) if present
  - data/real/test_real.csv (real posts, human-labelled) if present
Writes eval/finetune_results.csv. Checkpoints go to models/finetuned/ (git-ignored).
This is the "fine-tuned IndicBERT / mBERT" transformer comparison required by the problem statement.
"""

from __future__ import annotations

import argparse
import csv
import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import DATA_DIR, EVAL_DIR, MODELS_DIR, SEED, SPLITS_DIR, set_seed
from src.io_utils import read_csv_rows, write_csv_rows

MAX_LEN = 96


def _rows(path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f) if r.get("text_raw", "").strip()]


def _encode(tok, texts: list[str]):
    enc = tok(texts, truncation=True, padding="max_length", max_length=MAX_LEN, return_tensors="pt")
    return enc["input_ids"], enc["attention_mask"]


def _predict(model, tok, texts: list[str], labels: list[str]) -> list[str]:
    model.eval()
    ids, mask = _encode(tok, texts)
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            logits = model(input_ids=ids[i:i + 64], attention_mask=mask[i:i + 64]).logits
            out += [labels[j] for j in logits.argmax(-1).tolist()]
    return out


def train_head(model_name: str, target: str, train, val, epochs: int, lr: float):
    labels = sorted({r[target] for r in train})
    l2i = {l: i for i, l in enumerate(labels)}
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=len(labels))
    ids, mask = _encode(tok, [r["text_raw"] for r in train])
    y = torch.tensor([l2i[r[target]] for r in train])
    loader = DataLoader(TensorDataset(ids, mask, y), batch_size=16, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = epochs * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / total) * min(1.0, (s + 1) / (0.1 * total)))

    best_f1, best_state = -1.0, None
    for ep in range(1, epochs + 1):
        model.train()
        t0, loss_sum = time.time(), 0.0
        for b_ids, b_mask, b_y in loader:
            loss = model(input_ids=b_ids, attention_mask=b_mask, labels=b_y).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            loss_sum += float(loss)
        preds = _predict(model, tok, [r["text_raw"] for r in val], labels)
        vf1 = f1_score([r[target] for r in val], preds, average="macro")
        print(f"[{target}] epoch {ep}/{epochs} loss={loss_sum / len(loader):.4f} val_macro_f1={vf1:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if vf1 > best_f1:
            best_f1 = vf1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    out_dir = MODELS_DIR / "finetuned" / target
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    return model, tok, labels, round(best_f1, 4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bert-base-multilingual-cased")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    args = ap.parse_args()
    set_seed()
    torch.manual_seed(SEED)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    train_file = SPLITS_DIR / ("train_aug.csv" if (SPLITS_DIR / "train_aug.csv").exists() else "train.csv")
    train, val = read_csv_rows(train_file), read_csv_rows(SPLITS_DIR / "val.csv")
    print(f"Model {args.model} | train={train_file.name} ({len(train)}) | val={len(val)}", flush=True)

    eval_sets = {"template test": read_csv_rows(SPLITS_DIR / "test.csv")}
    for name, path in [("real (LLM-labelled)", DATA_DIR / "real" / "test_real_llm.csv"),
                       ("real (human-labelled)", DATA_DIR / "real" / "test_real.csv")]:
        if path.exists():
            eval_sets[name] = _rows(path)

    results = []
    for target in ("department", "urgency"):
        model, tok, labels, vf1 = train_head(args.model, target, train, val, args.epochs, args.lr)
        for set_name, rows in eval_sets.items():
            rows = [r for r in rows if r.get(target)]
            preds = _predict(model, tok, [r["text_raw"] for r in rows], labels)
            gold = [r[target] for r in rows]
            acc = accuracy_score(gold, preds)
            f1 = f1_score(gold, preds, average="macro", labels=sorted(set(gold)), zero_division=0)
            print(f"[{target}] {set_name}: acc={acc:.4f} macro_f1={f1:.4f} (n={len(rows)})", flush=True)
            results.append({"model": args.model, "target": target, "eval_set": set_name,
                            "accuracy": f"{acc:.4f}", "macro_f1": f"{f1:.4f}", "n": len(rows),
                            "notes": f"fine-tuned end-to-end, {args.epochs} epochs, best val macro-F1={vf1}, "
                                     f"train={train_file.name}"})
    write_csv_rows(EVAL_DIR / "finetune_results.csv", results,
                   ["model", "target", "eval_set", "accuracy", "macro_f1", "n", "notes"])
    print("Wrote eval/finetune_results.csv", flush=True)


if __name__ == "__main__":
    main()
