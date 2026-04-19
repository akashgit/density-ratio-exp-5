#!/usr/bin/env python3
"""Evaluate NCE classifier — compare slope and correlation with CE baseline (Exp 4)."""

import json, sys, random
import numpy as np
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from scipy.stats import pearsonr, spearmanr, linregress

MODEL_NAME = "Qwen/Qwen2-1.5B-Instruct"
CHECKPOINT_DIR = Path.home() / "density-ratio-exp-5" / "checkpoints" / "best"
SRC_DATA_DIR = Path.home() / "density-ratio-exp-4" / "data"
RESULTS_DIR = Path.home() / "density-ratio-exp-5" / "results"
EXP4_RESULTS = Path.home() / "density-ratio-exp-4" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MAX_LENGTH = 2048
BATCH_SIZE = 8
LABEL_MAP = {"qwen3": 1, "gemma4": 0}
LABEL_NAMES = {1: "qwen3", 0: "gemma4"}


class NCETraceDataset(Dataset):
    def __init__(self, examples, tokenizer, max_length=MAX_LENGTH):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        enc = self.tokenizer(
            ex["trace"], truncation=True, max_length=self.max_length,
            padding="max_length", return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(LABEL_MAP[ex["model"]], dtype=torch.float32),
            "noise_logprob": torch.tensor(ex["cond_logprob_gemma4"], dtype=torch.float32),
            "true_ratio": torch.tensor(ex.get("true_log_density_ratio", 0.0), dtype=torch.float32),
        }


def evaluate_split(model, tokenizer, data, device, split_name):
    dataset = NCETraceDataset(data, tokenizer)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE)

    all_labels, all_preds = [], []
    all_nce_logits = []
    all_h_values = []
    all_true_ratios = []

    model.eval()
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"]
            noise_lp = batch["noise_logprob"]
            true_r = batch["true_ratio"]

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            h_x = outputs.logits.float().squeeze(-1).cpu()

            nce_logit = h_x - noise_lp
            preds = (nce_logit > 0).float()

            all_labels.extend(labels.numpy().tolist())
            all_preds.extend(preds.numpy().tolist())
            all_nce_logits.extend(nce_logit.numpy().tolist())
            all_h_values.extend(h_x.numpy().tolist())
            all_true_ratios.extend(true_r.numpy().tolist())

    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_nce_logits = np.array(all_nce_logits)
    all_true_ratios = np.array(all_true_ratios)

    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, zero_division=0)
    rec = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    cm = confusion_matrix(all_labels.astype(int), all_preds.astype(int), labels=[0, 1]).tolist()

    pr, pp = pearsonr(all_true_ratios, all_nce_logits)
    sr, sp = spearmanr(all_true_ratios, all_nce_logits)
    slope_res = linregress(all_true_ratios, all_nce_logits)

    agrees = np.mean(
        ((all_true_ratios > 0) & (all_nce_logits > 0)) |
        ((all_true_ratios < 0) & (all_nce_logits < 0))
    )

    metrics = {
        "split": split_name, "n_samples": len(all_labels),
        "accuracy": round(acc, 4), "precision": round(prec, 4),
        "recall": round(rec, 4), "f1": round(f1, 4),
        "confusion_matrix": cm,
        "density_ratio": {
            "pearson_r": round(float(pr), 4),
            "pearson_p": round(float(pp), 6),
            "spearman_r": round(float(sr), 4),
            "slope": round(float(slope_res.slope), 6),
            "intercept": round(float(slope_res.intercept), 2),
            "direction_agreement": round(float(agrees), 4),
        },
        "h_stats": {
            "mean": round(float(np.mean(all_h_values)), 2),
            "std": round(float(np.std(all_h_values)), 2),
            "min": round(float(np.min(all_h_values)), 2),
            "max": round(float(np.max(all_h_values)), 2),
        },
    }
    print(f"  {split_name}: acc={acc:.4f} f1={f1:.4f} r={pr:.4f} slope={slope_res.slope:.4f} "
          f"dir={agrees:.1%} cm={cm}")
    return metrics, all_labels, all_preds, all_nce_logits, all_true_ratios


def main():
    random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print("\n[1/4] Loading NCE model (num_labels=1)...")
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT_DIR, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=1, torch_dtype=torch.bfloat16, trust_remote_code=True)
    base.config.pad_token_id = tokenizer.pad_token_id
    model = PeftModel.from_pretrained(base, CHECKPOINT_DIR).to(device).eval()

    print("\n[2/4] Loading test data...")
    splits = {}

    with open(SRC_DATA_DIR / "test_math.jsonl") as f:
        splits["math"] = [json.loads(l) for l in f]

    with open(SRC_DATA_DIR / "test_coding.jsonl") as f:
        all_coding = [json.loads(l) for l in f]
    coding_problems = sorted(set(d["problem_id"] for d in all_coding))
    test_coding_probs = set(coding_problems[15:])
    splits["coding"] = [d for d in all_coding if d["problem_id"] in test_coding_probs]

    with open(SRC_DATA_DIR / "test_general.jsonl") as f:
        splits["general"] = [json.loads(l) for l in f]

    for sn, data in splits.items():
        data[:] = [d for d in data if not d["trace"].startswith("[ERROR") and d.get("cond_logprob_gemma4") is not None]
        print(f"  {sn}: {len(data)}")

    print(f"\n[3/4] Evaluating NCE classifier...")
    all_metrics = {}
    all_logits_combined = []
    all_ratios_combined = []

    for sn, data in splits.items():
        m, labels, preds, logits, ratios = evaluate_split(model, tokenizer, data, device, sn)
        all_metrics[sn] = m
        all_logits_combined.extend(logits.tolist())
        all_ratios_combined.extend(ratios.tolist())

    all_logits_combined = np.array(all_logits_combined)
    all_ratios_combined = np.array(all_ratios_combined)
    pr, pp = pearsonr(all_ratios_combined, all_logits_combined)
    sr, sp = spearmanr(all_ratios_combined, all_logits_combined)
    slope_res = linregress(all_ratios_combined, all_logits_combined)
    agrees = np.mean(
        ((all_ratios_combined > 0) & (all_logits_combined > 0)) |
        ((all_ratios_combined < 0) & (all_logits_combined < 0))
    )

    combined = {
        "pearson_r": round(float(pr), 4),
        "spearman_r": round(float(sr), 4),
        "slope": round(float(slope_res.slope), 6),
        "intercept": round(float(slope_res.intercept), 2),
        "direction_agreement": round(float(agrees), 4),
        "n": len(all_ratios_combined),
    }

    print(f"\n  COMBINED: r={pr:.4f} slope={slope_res.slope:.4f} dir={agrees:.1%} n={len(all_ratios_combined)}")

    print("\n[4/4] Saving results and comparison...")
    results = {
        "per_domain": all_metrics,
        "combined": combined,
        "loss_type": "NCE with Gemma4 as noise",
    }

    exp4_lp = EXP4_RESULTS / "logprob_validation.json"
    if exp4_lp.exists():
        with open(exp4_lp) as f:
            exp4 = json.load(f)
        exp4_tdr = exp4.get("true_density_ratio_correlation", {})
        results["comparison"] = {
            "exp4_ce": {
                "pearson_r": exp4_tdr.get("pearson_r"),
                "slope": 0.0136,
                "direction_agreement": exp4.get("classifier_agrees_with_true_ratio"),
            },
            "exp5_nce": {
                "pearson_r": combined["pearson_r"],
                "slope": combined["slope"],
                "direction_agreement": combined["direction_agreement"],
            },
        }

    with open(RESULTS_DIR / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    scatter = {
        "nce_logits": all_logits_combined.tolist(),
        "true_ratios": all_ratios_combined.tolist(),
    }
    with open(RESULTS_DIR / "scatter_data.json", "w") as f:
        json.dump(scatter, f, indent=2)

    lines = [
        "=" * 60,
        "DENSITY RATIO ESTIMATOR 5 — NCE LOSS + MULTI-DOMAIN",
        "Qwen3.5-4B vs Gemma-4-E4B-it",
        "Loss: NCE with Gemma4 as known noise distribution",
        "=" * 60, "",
        f"Model: {MODEL_NAME} + LoRA (rank=16, num_labels=1)", "",
        "--- Per-Domain Results ---",
    ]
    for sn, m in all_metrics.items():
        dr = m["density_ratio"]
        lines.append(f"  {sn}: acc={m['accuracy']:.4f} r={dr['pearson_r']:.4f} "
                     f"slope={dr['slope']:.4f} dir={dr['direction_agreement']:.1%} (n={m['n_samples']})")

    lines.append(f"\n--- COMBINED DENSITY RATIO (THE HEADLINE) ---")
    lines.append(f"  Pearson r  = {combined['pearson_r']:.4f}")
    lines.append(f"  Spearman r = {combined['spearman_r']:.4f}")
    lines.append(f"  Slope      = {combined['slope']:.4f}")
    lines.append(f"  Direction  = {combined['direction_agreement']:.1%}")
    lines.append(f"  n          = {combined['n']}")

    lines.append(f"\n--- COMPARISON: CE (Exp 4) vs NCE (Exp 5) ---")
    lines.append(f"  {'Metric':<25} {'Exp 4 (CE)':>12} {'Exp 5 (NCE)':>12}")
    if "comparison" in results:
        c = results["comparison"]
        lines.append(f"  {'Pearson r':<25} {c['exp4_ce'].get('pearson_r', 'N/A'):>12} {c['exp5_nce']['pearson_r']:>12.4f}")
        lines.append(f"  {'Slope':<25} {c['exp4_ce'].get('slope', 'N/A'):>12} {c['exp5_nce']['slope']:>12.4f}")
        lines.append(f"  {'Direction agreement':<25} {c['exp4_ce'].get('direction_agreement', 'N/A'):>12} {c['exp5_nce']['direction_agreement']:>12.4f}")

    lines.append(f"\n--- KEY QUESTION: Did NCE fix the slope? ---")
    if combined["slope"] > 0.1:
        lines.append(f"  YES: Slope improved from 0.0136 to {combined['slope']:.4f}")
    elif combined["slope"] > 0.05:
        lines.append(f"  PARTIAL: slope = {combined['slope']:.4f}")
    else:
        lines.append(f"  NO: Slope still compressed: {combined['slope']:.4f}")

    summary = "\n".join(lines)
    with open(RESULTS_DIR / "summary.txt", "w") as f:
        f.write(summary)
    print("\n" + summary)


if __name__ == "__main__":
    main()
