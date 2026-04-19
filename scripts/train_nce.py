#!/usr/bin/env python3
"""Train NCE classifier with Gemma4 as known noise distribution."""

import json, os, sys, random
import numpy as np
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, TaskType
from sklearn.metrics import accuracy_score

MODEL_NAME = "Qwen/Qwen2-1.5B-Instruct"
SRC_DATA_DIR = Path.home() / "density-ratio-exp-4" / "data"
CHECKPOINT_DIR = Path.home() / "density-ratio-exp-5" / "checkpoints" / "best"
RESULTS_DIR = Path.home() / "density-ratio-exp-5" / "results"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
MAX_LENGTH = 2048
BATCH_SIZE = 8
LEARNING_RATE = 2e-4
NUM_EPOCHS = 8
PATIENCE = 3
VAL_SPLIT = 0.2

LORA_RANK = 16
LORA_ALPHA = 32
LORA_TARGET_MODULES = ["q_proj", "v_proj", "k_proj", "o_proj"]

LABEL_MAP = {"qwen3": 1, "gemma4": 0}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class NCETraceDataset(Dataset):
    """
    Each sample returns:
      - input_ids, attention_mask (tokenized trace)
      - label (1 = qwen3/data, 0 = gemma4/noise)
      - noise_logprob (precomputed log p_gemma(trace | prompt))
    """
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
        }


def nce_loss(model_output, noise_logprob, labels):
    """
    NCE loss with known noise distribution.

    model_output: h(x) — scalar output from the model (num_labels=1)
    noise_logprob: log p_gemma(x|y) — precomputed, known
    labels: 1 for data (qwen3), 0 for noise (gemma4)

    NCE logit: h(x) - log p_gemma(x|y)
    At optimum: h(x) = log p_qwen(x|y), so logit = true density ratio
    """
    logit = model_output.squeeze(-1) - noise_logprob
    loss = nn.functional.binary_cross_entropy_with_logits(logit, labels)
    return loss, logit


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")

    print(f"\n[1/6] Loading data from {SRC_DATA_DIR}...")

    with open(SRC_DATA_DIR / "train.jsonl") as f:
        train_data = [json.loads(l) for l in f]

    with open(SRC_DATA_DIR / "test_coding.jsonl") as f:
        coding_data = [json.loads(l) for l in f]

    coding_problems = sorted(set(d["problem_id"] for d in coding_data))
    train_coding_probs = set(coding_problems[:15])
    coding_train = [d for d in coding_data if d["problem_id"] in train_coding_probs]
    print(f"  Adding {len(coding_train)} coding traces to training")
    train_data.extend(coding_train)

    train_data = [d for d in train_data if not d["trace"].startswith("[ERROR")
                  and d.get("cond_logprob_gemma4") is not None]
    print(f"  Total training traces: {len(train_data)}")

    random.shuffle(train_data)
    qwen_d = [d for d in train_data if d["model"] == "qwen3"]
    gemma_d = [d for d in train_data if d["model"] == "gemma4"]

    val_qwen = qwen_d[:int(len(qwen_d) * VAL_SPLIT)]
    train_qwen = qwen_d[int(len(qwen_d) * VAL_SPLIT):]
    val_gemma = gemma_d[:int(len(gemma_d) * VAL_SPLIT)]
    train_gemma = gemma_d[int(len(gemma_d) * VAL_SPLIT):]

    final_train = train_qwen + train_gemma
    final_val = val_qwen + val_gemma
    random.shuffle(final_train)
    random.shuffle(final_val)

    print(f"  Train: {len(final_train)} (qwen3={len(train_qwen)}, gemma4={len(train_gemma)})")
    print(f"  Val: {len(final_val)} (qwen3={len(val_qwen)}, gemma4={len(val_gemma)})")

    noise_lps = [d["cond_logprob_gemma4"] for d in final_train]
    print(f"  Noise logprob range: [{min(noise_lps):.0f}, {max(noise_lps):.0f}]")
    print(f"  Noise logprob mean: {sum(noise_lps)/len(noise_lps):.0f}")

    print("\n[2/6] Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=1, torch_dtype=torch.bfloat16, trust_remote_code=True,
    )
    model.config.pad_token_id = tokenizer.pad_token_id

    print("\n[3/6] Applying LoRA...")
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS, r=LORA_RANK, lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGET_MODULES, lora_dropout=0.05, bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    model = model.to(device)

    train_dataset = NCETraceDataset(final_train, tokenizer)
    val_dataset = NCETraceDataset(final_val, tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    total_steps = len(train_loader) * NUM_EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=total_steps // 10, num_training_steps=total_steps
    )

    print(f"\n[4/6] Training with NCE loss (noise = Gemma4)...")
    best_val_loss = float("inf")
    patience_counter = 0
    training_log = []

    for epoch in range(NUM_EPOCHS):
        model.train()
        total_loss = 0
        all_preds, all_labels = [], []

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            noise_lp = batch["noise_logprob"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            h_x = outputs.logits.float()

            loss, logit = nce_loss(h_x, noise_lp, labels)
            total_loss += loss.item()

            preds = (logit > 0).float()
            all_preds.extend(preds.detach().cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            if (step + 1) % 5 == 0:
                print(f"  Epoch {epoch+1}/{NUM_EPOCHS}, Step {step+1}/{len(train_loader)}, "
                      f"Loss: {loss.item():.4f}")

        train_loss = total_loss / len(train_loader)
        train_acc = accuracy_score(all_labels, all_preds)

        model.eval()
        val_loss = 0
        val_preds, val_labels = [], []
        val_logits, val_h_values, val_noise_lps = [], [], []
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels_b = batch["labels"].to(device)
                noise_lp = batch["noise_logprob"].to(device)

                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                h_x = outputs.logits.float()

                loss_b, logit = nce_loss(h_x, noise_lp, labels_b)
                val_loss += loss_b.item()

                preds = (logit > 0).float()
                val_preds.extend(preds.cpu().tolist())
                val_labels.extend(labels_b.cpu().tolist())
                val_logits.extend(logit.cpu().tolist())
                val_h_values.extend(h_x.squeeze(-1).cpu().tolist())
                val_noise_lps.extend(noise_lp.cpu().tolist())

        val_loss /= len(val_loader)
        val_acc = accuracy_score(val_labels, val_preds)

        h_mean = sum(val_h_values) / len(val_h_values) if val_h_values else 0
        logit_mean = sum(abs(l) for l in val_logits) / len(val_logits) if val_logits else 0

        epoch_log = {
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 4),
            "h_mean": round(h_mean, 2),
            "logit_abs_mean": round(logit_mean, 2),
        }
        training_log.append(epoch_log)
        print(f"\n  Epoch {epoch+1}: train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
              f"h_mean={h_mean:.1f} |logit|_mean={logit_mean:.1f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            print(f"  New best val_loss={val_loss:.4f}. Saving...")
            model.save_pretrained(CHECKPOINT_DIR)
            tokenizer.save_pretrained(CHECKPOINT_DIR)
        else:
            patience_counter += 1
            print(f"  No improvement. Patience: {patience_counter}/{PATIENCE}")
            if patience_counter >= PATIENCE:
                print(f"  Early stopping at epoch {epoch+1}.")
                break

    print("\n[5/6] Saving training results...")
    results = {
        "hyperparameters": {
            "model": MODEL_NAME, "max_length": MAX_LENGTH, "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE, "epochs": NUM_EPOCHS, "patience": PATIENCE,
            "lora_rank": LORA_RANK, "lora_alpha": LORA_ALPHA,
            "lora_targets": LORA_TARGET_MODULES, "seed": SEED,
            "train_size": len(final_train), "val_size": len(final_val),
            "task": "qwen3_vs_gemma4_nce",
            "loss": "NCE with Gemma4 as known noise",
            "num_labels": 1,
            "coding_in_training": True,
        },
        "training_log": training_log,
        "best_val_loss": round(best_val_loss, 4),
        "best_val_acc": max(e["val_acc"] for e in training_log),
        "timestamp": datetime.now().isoformat(),
    }
    with open(RESULTS_DIR / "training_curves.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n[6/6] Done! Best val_loss={best_val_loss:.4f}")


if __name__ == "__main__":
    main()
