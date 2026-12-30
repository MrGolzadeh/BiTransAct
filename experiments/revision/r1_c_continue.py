"""C: restartable full-64 fine-tuning from the original selected checkpoint.

This script deliberately performs no test-set evaluation. It selects a checkpoint
only from validation loss after the declared 20-epoch budget has finished.
"""
import csv
import hashlib
import importlib.util
import json
import os
import random
import traceback
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_score
from torch import nn, optim
from torch.utils.data import DataLoader

BASE = Path(__file__).resolve().parent
OUT = BASE / "r1_c_full64"
EPOCHS = 20
SEED = 20261130
BATCH_SIZE = 256
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
EXPECTED_ORIGINAL_SHA256 = "c32b72ab16ab3035f85111d0bb0676c68bfb1fc3ca0e75d850614eb58c2e108b"
EXPECTED_EPOCH0_AP = 0.8243708078445952
METRIC_FIELDS = ("val_loss", "AP", "accuracy", "precision", "recall", "specificity", "F1", "NPV", "tp", "tn", "fp", "fn")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_write_text(path, text):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def atomic_torch_save(path, object_to_save):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(object_to_save, temporary)
    os.replace(temporary, path)


def log(message):
    OUT.mkdir(exist_ok=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as stream:
        print(f"{datetime.now().isoformat(timespec='seconds')} {message}", file=stream, flush=True)


def load_original():
    source, = BASE.glob("*BiTransAct_Model.py")
    specification = importlib.util.spec_from_file_location("bitransact_original", source)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module, source


def validation_metrics(model, loader, criterion):
    model.eval()
    losses, probabilities, labels = [], [], []
    with torch.inference_mode():
        for batch in loader:
            output = model(*(batch[f"fea{index}"] for index in range(1, 5)))
            losses.append(criterion(output, batch["label"]).item())
            probabilities.extend(output[:, 1].tolist())
            labels.extend(batch["label"][:, 1].to(torch.int64).tolist())
    prediction = np.asarray(probabilities) > 0.5
    tn, fp, fn, tp = map(int, confusion_matrix(labels, prediction, labels=[0, 1]).ravel())
    return {
        "val_loss": float(np.mean(losses)), "AP": float(average_precision_score(labels, probabilities)),
        "accuracy": float(accuracy_score(labels, prediction)), "precision": float(precision_score(labels, prediction, zero_division=0)),
        "recall": tp / (tp + fn), "specificity": tn / (tn + fp), "F1": float(f1_score(labels, prediction)),
        "NPV": tn / (tn + fn), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def train_epoch(model, loader, optimizer, criterion):
    model.train()
    losses = []
    for batch in loader:
        output = model(*(batch[f"fea{index}"] for index in range(1, 5)))
        loss = criterion(output, batch["label"])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses))


def write_history(history):
    atomic_write_text(OUT / "history.json", json.dumps(history, indent=2))
    fieldnames = ("epoch", "train_loss", *METRIC_FIELDS, "is_best_by_val_loss")
    temporary = OUT / "history.csv.tmp"
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader(); writer.writerows(history)
    os.replace(temporary, OUT / "history.csv")


def plot_history(history):
    epochs = [row["epoch"] for row in history]
    train_loss = [np.nan if row["train_loss"] is None else row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    plt.figure(figsize=(7.2, 4.4))
    plt.plot(epochs, train_loss, marker="o", label="Training loss")
    plt.plot(epochs, val_loss, marker="o", label="Validation loss")
    plt.xlabel("Additional fine-tuning epoch"); plt.ylabel("Cross-entropy loss")
    plt.title("C: full-64 continuation learning curve"); plt.legend(); plt.tight_layout()
    plt.savefig(OUT / "loss_curve.png", dpi=220); plt.savefig(OUT / "loss_curve.pdf"); plt.close()
    plt.figure(figsize=(7.2, 4.4))
    for metric, label in (("precision", "Precision"), ("recall", "Recall"), ("specificity", "Specificity"), ("F1", "F1"), ("NPV", "NPV")):
        plt.plot(epochs, [row[metric] for row in history], marker="o", label=label)
    plt.ylim(0, 1.02); plt.xlabel("Additional fine-tuning epoch")
    plt.ylabel("Validation metric at probability threshold 0.5")
    plt.title("C: validation operating-point metrics"); plt.legend(ncol=2); plt.tight_layout()
    plt.savefig(OUT / "validation_metrics_curve.png", dpi=220); plt.savefig(OUT / "validation_metrics_curve.pdf"); plt.close()
    plt.figure(figsize=(7.2, 4.4))
    plt.plot(epochs, [row["AP"] for row in history], marker="o", color="#4C78A8")
    plt.ylim(0, 1.02); plt.xlabel("Additional fine-tuning epoch"); plt.ylabel("Average precision")
    plt.title("C: validation ranking metric (descriptive only)"); plt.tight_layout()
    plt.savefig(OUT / "validation_ap_curve.png", dpi=220); plt.savefig(OUT / "validation_ap_curve.pdf"); plt.close()


def recovery_payload(epoch, model, optimizer, train_generator, history, best_epoch, best_loss):
    return {"completed_epoch": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
            "train_generator_state": train_generator.get_state(), "torch_rng_state": torch.get_rng_state(),
            "numpy_rng_state": np.random.get_state(), "python_rng_state": random.getstate(), "history": history,
            "best_epoch": best_epoch, "best_loss": best_loss}


def run():
    OUT.mkdir(exist_ok=True)
    checkpoint = BASE / "best_model.pth"; data = BASE / "Data" / "miRAW_Train_Validation.txt"
    original, source = load_original()
    assert sha256(checkpoint) == EXPECTED_ORIGINAL_SHA256
    inputs = {str(path.relative_to(BASE)): sha256(path) for path in (checkpoint, data, source, BASE / "utils.py")}
    configuration = {"arm": "C_full64_continuation", "epochs": EPOCHS, "seed": SEED, "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY, "input_channels": "all 64 per branch active",
        "test_evaluation": "not performed by this script", "checkpoint_selection": "minimum validation loss among epochs 0..20",
        "original_checkpoint_sha256": EXPECTED_ORIGINAL_SHA256, "inputs_sha256": inputs}
    config_path = OUT / "config.json"
    if config_path.exists(): assert json.loads(config_path.read_text(encoding="utf-8")) == configuration
    else: atomic_write_text(config_path, json.dumps(configuration, indent=2))
    torch.set_num_threads(8)
    train, validation = original.read_data(data)
    train_generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(original.myDataset(train), batch_size=BATCH_SIZE, shuffle=True, generator=train_generator)
    validation_loader = DataLoader(original.myDataset(validation), batch_size=BATCH_SIZE, shuffle=False)
    model = original.BiTransformer(5, 64, 16, 8, 0.1, 2)
    criterion = nn.CrossEntropyLoss(); optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    resume_path = OUT / "resume_state.pth"
    if resume_path.exists():
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model_state"]); optimizer.load_state_dict(state["optimizer_state"])
        train_generator.set_state(state["train_generator_state"]); torch.set_rng_state(state["torch_rng_state"])
        np.random.set_state(state["numpy_rng_state"]); random.setstate(state["python_rng_state"])
        history = state["history"]; completed_epoch, best_epoch, best_loss = state["completed_epoch"], state["best_epoch"], state["best_loss"]
        log(f"RESUME: verified recovery state after epoch {completed_epoch}; continuing at epoch {completed_epoch + 1}.")
    else:
        random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        initial = validation_metrics(model, validation_loader, criterion)
        assert abs(initial["AP"] - EXPECTED_EPOCH0_AP) < 1e-10, initial
        history = [{"epoch": 0, "train_loss": None, **initial, "is_best_by_val_loss": 1}]
        completed_epoch, best_epoch, best_loss = 0, 0, initial["val_loss"]
        atomic_torch_save(OUT / "epoch_000_initial.pth", model.state_dict())
        atomic_torch_save(OUT / "best_by_val_loss.pth", model.state_dict())
        write_history(history); plot_history(history)
        atomic_torch_save(resume_path, recovery_payload(0, model, optimizer, train_generator, history, best_epoch, best_loss))
        log(f"START: 20-epoch full-64 fine-tuning; epoch 0 AP={initial['AP']:.10f}; val_loss={best_loss:.10f}.")
    for epoch in range(completed_epoch + 1, EPOCHS + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion)
        metrics = validation_metrics(model, validation_loader, criterion); is_best = metrics["val_loss"] < best_loss
        if is_best:
            best_loss, best_epoch = metrics["val_loss"], epoch
            atomic_torch_save(OUT / "best_by_val_loss.pth", model.state_dict())
        history.append({"epoch": epoch, "train_loss": train_loss, **metrics, "is_best_by_val_loss": int(is_best)})
        atomic_torch_save(OUT / f"epoch_{epoch:03d}.pth", model.state_dict())
        write_history(history); plot_history(history)
        atomic_torch_save(resume_path, recovery_payload(epoch, model, optimizer, train_generator, history, best_epoch, best_loss))
        log(f"epoch {epoch:02d}/{EPOCHS}: train_loss={train_loss:.8f}; val_loss={metrics['val_loss']:.8f}; precision={metrics['precision']:.8f}; recall={metrics['recall']:.8f}; specificity={metrics['specificity']:.8f}; F1={metrics['F1']:.8f}; NPV={metrics['NPV']:.8f}; AP={metrics['AP']:.8f}; best_epoch={best_epoch}")
    assert sha256(checkpoint) == EXPECTED_ORIGINAL_SHA256
    summary = {"best_epoch_by_validation_loss": best_epoch, "best_validation_loss": best_loss, "epoch_0": history[0],
        "best": next(row for row in history if row["epoch"] == best_epoch), "epoch_20": history[-1],
        "original_checkpoint_sha256_after": sha256(checkpoint),
        "test_evaluation": "not performed; test data were not read during checkpoint selection"}
    atomic_write_text(OUT / "report.json", json.dumps(summary, indent=2))
    log(f"COMPLETE: best epoch by validation loss={best_epoch}; original checkpoint SHA-256 unchanged; no test-set evaluation performed.")


if __name__ == "__main__":
    try: run()
    except BaseException:
        log(traceback.format_exc())
        raise
