import os
import csv
import json
import random
import platform
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from utils import (
    read_data,
    read_test,
    reverse_seq,
    get_embedding,
    get_interaction_map,
    get_interaction_map_for_test,
    get_interaction_map_for_test_short,
)


# ============================================================
# 1. SETTINGS
# ============================================================

SEEDS = [42, 2029, 2030, 3407]

TRAIN_VALIDATION_FILE = "Data/miRAW_Train_Validation.txt"
TEST_FILES = ["Data/miRAW_Test{}.txt".format(i) for i in range(10)]

OUTPUT_DIR = Path("r1_comment4_repeated_runs_4seeds")

BATCH_SIZE = 256
LEARNING_RATE = 1e-4
EPOCHS = 60
WEIGHT_DECAY = 1e-5
HIDDEN_SIZE = 64
NUM_LAYERS = 16
NUM_HEADS = 8
DROPOUT = 0.1
OUTPUT_SIZE = 2

TEST_WINDOW_SIZE = 40
TEST_STEP_SIZE = 5
TEST_INFERENCE_BATCH_SIZE = 512

# Set to None to let PyTorch choose the number of CPU threads.
CPU_THREADS = None


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # This project is intended to run on CPU.
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Request deterministic CPU behavior where supported.
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass


# ============================================================
# 3. DATASET
# ============================================================

class BiTransActDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        mirna, mrna, one_hot_label = self.data[index]

        reverse_mrna = reverse_seq(mrna)
        mirna = mirna + "X" * max(0, 30 - len(mirna))

        emb_m = get_embedding(reverse_mrna)
        emb_mi = get_embedding(mirna)
        pairing_m, pairing_mi = get_interaction_map(mirna, reverse_mrna)

        # read_data() returns labels as [1, 0] or [0, 1].
        # CrossEntropyLoss expects integer class indices for this setup.
        class_label = int(np.argmax(one_hot_label))

        return {
            "fea1": torch.tensor(emb_m, dtype=torch.long),
            "fea2": torch.tensor(emb_mi, dtype=torch.long),
            "fea3": torch.tensor(pairing_m, dtype=torch.long),
            "fea4": torch.tensor(pairing_mi, dtype=torch.long),
            "label": torch.tensor(class_label, dtype=torch.long),
        }


# ============================================================
# 4. MODEL
# ============================================================

class BiTransformer(nn.Module):
    def __init__(
        self,
        input_size=5,
        hidden_size=64,
        num_layers=16,
        num_heads=8,
        dropout=0.1,
        output_size=2,
    ):
        super(BiTransformer, self).__init__()

        self.embedding_m = nn.Embedding(input_size, hidden_size)
        self.position_encoding_m = nn.Parameter(
            torch.zeros(1, 100, hidden_size)
        )
        self.interaction_embedding_m = nn.Embedding(3, hidden_size)
        nn.init.normal_(self.position_encoding_m, mean=0, std=0.1)

        self.embedding_mi = nn.Embedding(input_size, hidden_size)
        self.position_encoding_mi = nn.Parameter(
            torch.zeros(1, 100, hidden_size)
        )
        self.interaction_embedding_mi = nn.Embedding(3, hidden_size)
        nn.init.normal_(self.position_encoding_mi, mean=0, std=0.1)

        encoder_layer_m = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size,
            dropout=dropout,
        )
        self.encoder_m = nn.TransformerEncoder(
            encoder_layer_m, num_layers=num_layers
        )

        encoder_layer_mi = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size,
            dropout=dropout,
        )
        self.encoder_mi = nn.TransformerEncoder(
            encoder_layer_mi, num_layers=num_layers
        )

        self.cross_attention_m_to_mi = nn.MultiheadAttention(
            hidden_size, num_heads
        )
        self.cross_attention_mi_to_m = nn.MultiheadAttention(
            hidden_size, num_heads
        )

        self.fusion = nn.Linear(hidden_size * 2, hidden_size)
        self.fc1 = nn.Linear(hidden_size, 12)
        self.fc2 = nn.Linear(12, output_size)

    def forward(self, emb_m, emb_mi, pairing_m, pairing_mi):
        m_emb = (
            self.embedding_m(emb_m)
            + self.position_encoding_m[:, :emb_m.size(1), :]
            + self.interaction_embedding_m(pairing_m)
        )

        mi_emb = (
            self.embedding_mi(emb_mi)
            + self.position_encoding_mi[:, :emb_mi.size(1), :]
            + self.interaction_embedding_mi(pairing_mi)
        )

        m_emb = m_emb.permute(1, 0, 2)
        mi_emb = mi_emb.permute(1, 0, 2)

        encoder_output_m = self.encoder_m(m_emb)
        encoder_output_mi = self.encoder_mi(mi_emb)

        attn_m_to_mi, _ = self.cross_attention_m_to_mi(
            encoder_output_m,
            encoder_output_mi,
            encoder_output_mi,
        )

        attn_mi_to_m, _ = self.cross_attention_mi_to_m(
            encoder_output_mi,
            encoder_output_m,
            encoder_output_m,
        )

        attn_m_to_mi = attn_m_to_mi.permute(1, 0, 2).mean(dim=1)
        attn_mi_to_m = attn_mi_to_m.permute(1, 0, 2).mean(dim=1)

        fused = torch.cat([attn_m_to_mi, attn_mi_to_m], dim=1)
        fused = self.fusion(fused)

        x = torch.relu(self.fc1(fused))

        # Return logits, not softmax probabilities.
        # CrossEntropyLoss applies log-softmax internally.
        return self.fc2(x)


# ============================================================
# 5. METRICS
# ============================================================

def calculate_metrics(y_true, y_pred, y_score):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    specificity = tn / float(tn + fp) if (tn + fp) else 0.0
    npv = tn / float(tn + fn) if (tn + fn) else 0.0

    # AP is calculated from continuous gene-level scores.
    # This is distinct from precision, which is calculated from labels.
    ap = average_precision_score(y_true, y_score)

    # Retain the legacy binary-score AP for transparent comparison
    # with code that previously passed hard labels to average_precision_score.
    ap_binary_legacy = average_precision_score(y_true, y_pred)

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "average_precision": float(ap),
        "average_precision_binary_legacy": float(ap_binary_legacy),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(specificity),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "npv": float(npv),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


# ============================================================
# 6. TRAINING AND VALIDATION
# ============================================================

def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0.0
    total_samples = 0

    for batch in loader:
        features1 = batch["fea1"]
        features2 = batch["fea2"]
        features3 = batch["fea3"]
        features4 = batch["fea4"]
        target = batch["label"]

        optimizer.zero_grad()

        logits = model(features1, features2, features3, features4)
        loss = criterion(logits, target)

        loss.backward()
        optimizer.step()

        batch_size = target.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / float(total_samples)


def validate_one_epoch(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_targets = []
    all_scores = []

    with torch.no_grad():
        for batch in loader:
            features1 = batch["fea1"]
            features2 = batch["fea2"]
            features3 = batch["fea3"]
            features4 = batch["fea4"]
            target = batch["label"]

            logits = model(features1, features2, features3, features4)
            loss = criterion(logits, target)

            batch_size = target.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            probabilities = torch.softmax(logits, dim=1)
            all_scores.extend(probabilities[:, 1].cpu().numpy().tolist())
            all_targets.extend(target.cpu().numpy().tolist())

    val_loss = total_loss / float(total_samples)
    val_pred = [1 if score > 0.5 else 0 for score in all_scores]
    metrics = calculate_metrics(all_targets, val_pred, all_scores)

    return val_loss, metrics


# ============================================================
# 7. PREPARE GENE-LEVEL TEST DATA ONCE
# ============================================================

def get_cts(rmrna, step_size):
    if len(rmrna) >= TEST_WINDOW_SIZE:
        return [
            rmrna[i:i + TEST_WINDOW_SIZE]
            for i in range(0, len(rmrna), step_size)
            if i + TEST_WINDOW_SIZE <= len(rmrna)
        ]
    return [rmrna + "X" * (TEST_WINDOW_SIZE - len(rmrna))]


def prepare_test_file(pathfile):
    """
    Prepare all segments once. The same prepared test data are reused
    for every seed, avoiding repeated sequence alignment/preprocessing.
    """
    test_data = read_test(pathfile)

    all_fea1 = []
    all_fea2 = []
    all_fea3 = []
    all_fea4 = []

    labels = []
    segment_counts = []

    for record in test_data:
        mirna = record[0].upper().replace("T", "U")
        mrna = record[1].upper().replace("T", "U")
        label = int(record[2])

        reverse_mrna = reverse_seq(mrna)
        kmers = get_cts(reverse_mrna, TEST_STEP_SIZE)

        labels.append(label)
        segment_counts.append(len(kmers))

        for kmer in kmers:
            padded_mirna = mirna + "X" * max(0, 30 - len(mirna))

            fea1 = get_embedding(kmer)
            fea2 = get_embedding(padded_mirna)

            if "X" in kmer:
                pair_m, pair_mi = get_interaction_map_for_test_short(
                    padded_mirna, kmer
                )
            else:
                pair_m, pair_mi = get_interaction_map_for_test(
                    padded_mirna, kmer
                )

            all_fea1.append(fea1)
            all_fea2.append(fea2)
            all_fea3.append(pair_m)
            all_fea4.append(pair_mi)

    if all_fea1:
        arrays = {
            "fea1": np.asarray(all_fea1, dtype=np.int64),
            "fea2": np.asarray(all_fea2, dtype=np.int64),
            "fea3": np.asarray(all_fea3, dtype=np.int64),
            "fea4": np.asarray(all_fea4, dtype=np.int64),
        }
    else:
        arrays = None

    return {
        "path": pathfile,
        "labels": labels,
        "segment_counts": segment_counts,
        "arrays": arrays,
    }


def evaluate_gene_level(model, prepared_test):
    """
    Reproduces the original gene-level decision:
    a gene is positive if at least one segment has P(positive) > 0.5.

    The continuous gene score is the maximum segment-level positive
    probability, which preserves the same threshold decision and also
    permits proper average-precision calculation.
    """
    model.eval()

    arrays = prepared_test["arrays"]
    labels = prepared_test["labels"]
    segment_counts = prepared_test["segment_counts"]

    if arrays is None:
        gene_scores = [0.0 for _ in labels]
    else:
        segment_scores = []

        number_of_segments = arrays["fea1"].shape[0]

        with torch.no_grad():
            for start in range(0, number_of_segments,
                               TEST_INFERENCE_BATCH_SIZE):
                end = min(
                    start + TEST_INFERENCE_BATCH_SIZE,
                    number_of_segments,
                )

                t1 = torch.tensor(
                    arrays["fea1"][start:end], dtype=torch.long
                )
                t2 = torch.tensor(
                    arrays["fea2"][start:end], dtype=torch.long
                )
                t3 = torch.tensor(
                    arrays["fea3"][start:end], dtype=torch.long
                )
                t4 = torch.tensor(
                    arrays["fea4"][start:end], dtype=torch.long
                )

                logits = model(t1, t2, t3, t4)
                probs = torch.softmax(logits, dim=1)[:, 1]
                segment_scores.extend(probs.cpu().numpy().tolist())

        gene_scores = []
        offset = 0

        for count in segment_counts:
            if count <= 0:
                gene_scores.append(0.0)
            else:
                current_scores = segment_scores[offset:offset + count]
                gene_scores.append(float(max(current_scores)))
                offset += count

    gene_predictions = [
        1 if score > 0.5 else 0 for score in gene_scores
    ]

    return calculate_metrics(labels, gene_predictions, gene_scores)


# ============================================================
# 8. ONE INDEPENDENT TRAINING RUN
# ============================================================

def run_one_seed(seed, train_data, val_data, prepared_tests):
    print("\n" + "=" * 70)
    print("STARTING RUN - SEED {}".format(seed))
    print("=" * 70)

    set_seed(seed)

    seed_dir = OUTPUT_DIR / "seed_{}".format(seed)
    seed_dir.mkdir(parents=True, exist_ok=True)

    train_generator = torch.Generator()
    train_generator.manual_seed(seed)

    train_loader = DataLoader(
        BiTransActDataset(train_data),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=train_generator,
    )

    val_loader = DataLoader(
        BiTransActDataset(val_data),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model = BiTransformer(
        input_size=5,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        num_heads=NUM_HEADS,
        dropout=DROPOUT,
        output_size=OUTPUT_SIZE,
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    best_val_loss = float("inf")
    best_epoch = 0
    history = []

    checkpoint_path = seed_dir / "best_model.pth"

    for epoch in range(EPOCHS):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion
        )

        val_loss, val_metrics = validate_one_epoch(
            model, val_loader, criterion
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_metrics["accuracy"],
            "val_average_precision": val_metrics["average_precision"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_specificity": val_metrics["specificity"],
            "val_f1": val_metrics["f1"],
            "val_npv": val_metrics["npv"],
        })

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            torch.save(model.state_dict(), str(checkpoint_path))

        print(
            "Seed {} | Epoch {}/{} | Train Loss: {:.6f} | "
            "Val Loss: {:.6f} | Best Epoch: {}".format(
                seed,
                epoch + 1,
                EPOCHS,
                train_loss,
                val_loss,
                best_epoch,
            )
        )

    # Save the complete training history.
    history_path = seed_dir / "training_history.csv"
    if history:
        with open(history_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

    # Load the selected checkpoint, not the final epoch.
    best_model = BiTransformer(
        input_size=5,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        num_heads=NUM_HEADS,
        dropout=DROPOUT,
        output_size=OUTPUT_SIZE,
    )

    best_model.load_state_dict(
        torch.load(str(checkpoint_path), map_location="cpu")
    )
    best_model.eval()

    run_test_results = []

    for test_index, prepared_test in enumerate(prepared_tests):
        metrics = evaluate_gene_level(best_model, prepared_test)

        row = {
            "seed": seed,
            "test_set": "Test{}".format(test_index),
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
        }
        row.update(metrics)
        run_test_results.append(row)

        print(
            "Seed {} | Test{} | Acc {:.4f} | AP {:.4f} | "
            "Precision {:.4f} | Recall {:.4f} | Spec {:.4f} | "
            "F1 {:.4f} | NPV {:.4f}".format(
                seed,
                test_index,
                metrics["accuracy"],
                metrics["average_precision"],
                metrics["precision"],
                metrics["recall"],
                metrics["specificity"],
                metrics["f1"],
                metrics["npv"],
            )
        )

    # Save this seed's test results.
    result_path = seed_dir / "test_metrics.csv"
    with open(result_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(run_test_results[0].keys())
        )
        writer.writeheader()
        writer.writerows(run_test_results)

    run_summary = {
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "checkpoint": str(checkpoint_path),
        "number_of_test_sets": len(run_test_results),
    }

    with open(seed_dir / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2)

    return run_test_results, run_summary


# ============================================================
# 9. AGGREGATION OF RESULTS
# ============================================================

METRIC_COLUMNS = [
    "accuracy",
    "precision",
    "average_precision",
    "average_precision_binary_legacy",
    "recall",
    "specificity",
    "f1",
    "npv",
]


def mean_std_rows(rows, group_key, output_path):
    groups = {}
    for row in rows:
        groups.setdefault(row[group_key], []).append(row)

    output_rows = []

    for group_value in sorted(groups.keys()):
        group_rows = groups[group_value]
        result = {
            group_key: group_value,
            "n_runs": len(group_rows),
        }

        for metric in METRIC_COLUMNS:
            values = np.asarray(
                [float(r[metric]) for r in group_rows],
                dtype=np.float64,
            )
            result[metric + "_mean"] = float(np.mean(values))
            result[metric + "_sd"] = (
                float(np.std(values, ddof=1))
                if len(values) > 1 else 0.0
            )

        output_rows.append(result)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(output_rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(output_rows)

    return output_rows


def create_seed_level_summary(all_test_rows, output_path):
    """
    First average the ten test-set results within each seed.
    Then report mean +/- SD across all independent seeds.
    This avoids treating the 100 seed-by-test observations as 100
    independent experimental units.
    """
    seeds = sorted(set(row["seed"] for row in all_test_rows))
    per_seed = []

    for seed in seeds:
        seed_rows = [
            row for row in all_test_rows if row["seed"] == seed
        ]
        result = {"seed": seed}

        for metric in METRIC_COLUMNS:
            result[metric] = float(
                np.mean([row[metric] for row in seed_rows])
            )

        per_seed.append(result)

    summary = {"number_of_independent_seeds": len(per_seed)}

    for metric in METRIC_COLUMNS:
        values = np.asarray(
            [row[metric] for row in per_seed],
            dtype=np.float64,
        )
        summary[metric + "_mean_across_seeds"] = float(np.mean(values))
        summary[metric + "_sd_across_seeds"] = (
            float(np.std(values, ddof=1))
            if len(values) > 1 else 0.0
        )

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(
        OUTPUT_DIR / "per_seed_mean_over_10_tests.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(per_seed[0].keys())
        )
        writer.writeheader()
        writer.writerows(per_seed)

    return summary


# ============================================================
# 10. MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if CPU_THREADS is not None:
        torch.set_num_threads(CPU_THREADS)

    print("Python version:", platform.python_version())
    print("PyTorch version:", torch.__version__)
    print("NumPy version:", np.__version__)
    print("Device: CPU")
    print("Seeds:", SEEDS)
    print("Output directory:", str(OUTPUT_DIR.resolve()))

    # Check all required files before starting expensive training.
    required_files = [TRAIN_VALIDATION_FILE] + TEST_FILES
    missing = [name for name in required_files if not Path(name).is_file()]

    if missing:
        raise FileNotFoundError(
            "Required file(s) not found in the current directory:\n"
            + "\n".join(missing)
            + "\nRun this script from the project folder containing "
              "utils.py and all miRAW data files."
        )

    print("\nReading training and validation data...")
    train_data, val_data = read_data(TRAIN_VALIDATION_FILE)

    print("\nPreparing the ten test sets once...")
    prepared_tests = []

    for test_file in TEST_FILES:
        prepared = prepare_test_file(test_file)
        prepared_tests.append(prepared)
        print(
            "{}: {} genes, {} segments".format(
                test_file,
                len(prepared["labels"]),
                sum(prepared["segment_counts"]),
            )
        )

    all_test_rows = []
    all_run_summaries = []

    for seed in SEEDS:
        run_rows, run_summary = run_one_seed(
            seed,
            train_data,
            val_data,
            prepared_tests,
        )
        all_test_rows.extend(run_rows)
        all_run_summaries.append(run_summary)

        # Update the master results after every completed seed.
        master_path = OUTPUT_DIR / "all_seed_test_metrics.csv"
        with open(master_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f, fieldnames=list(all_test_rows[0].keys())
            )
            writer.writeheader()
            writer.writerows(all_test_rows)

    # Summary by test set: mean +/- SD across independent training seeds.
    mean_std_rows(
        all_test_rows,
        "test_set",
        OUTPUT_DIR / "summary_by_test_set_mean_sd.csv",
    )

    # Summary by seed: average across ten test sets, then mean +/- SD
    # across independent seeds.
    overall_summary = create_seed_level_summary(
        all_test_rows,
        OUTPUT_DIR / "overall_summary_mean_sd.json",
    )

    with open(
        OUTPUT_DIR / "all_run_summaries.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(all_run_summaries, f, indent=2)

    settings = {
        "seeds": SEEDS,
        "training_validation_file": TRAIN_VALIDATION_FILE,
        "test_files": TEST_FILES,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "epochs": EPOCHS,
        "weight_decay": WEIGHT_DECAY,
        "hidden_size": HIDDEN_SIZE,
        "num_layers": NUM_LAYERS,
        "num_heads": NUM_HEADS,
        "dropout": DROPOUT,
        "test_window_size": TEST_WINDOW_SIZE,
        "test_step_size": TEST_STEP_SIZE,
        "test_inference_batch_size": TEST_INFERENCE_BATCH_SIZE,
        "checkpoint_selection": "minimum validation loss",
        "gene_level_rule": (
            "positive if at least one segment has positive probability > 0.5"
        ),
        "training_loss": (
            "CrossEntropyLoss applied to raw logits and integer class labels"
        ),
    }

    with open(
        OUTPUT_DIR / "experiment_settings.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(settings, f, indent=2)

    print("\n" + "=" * 70)
    print("ALL RUNS COMPLETED")
    print("=" * 70)
    print("Results folder:", str(OUTPUT_DIR.resolve()))
    print("Master results: all_seed_test_metrics.csv")
    print("Per-test summary: summary_by_test_set_mean_sd.csv")
    print("Overall summary: overall_summary_mean_sd.json")
    print("\nOverall mean +/- SD across independent seeds:")
    for metric in METRIC_COLUMNS:
        mean_value = overall_summary[metric + "_mean_across_seeds"]
        sd_value = overall_summary[metric + "_sd_across_seeds"]
        print("{}: {:.6f} +/- {:.6f}".format(metric, mean_value, sd_value))


if __name__ == "__main__":
    main()
