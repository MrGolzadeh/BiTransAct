"""D: restartable RF-masked 32-channel continuation experiment.

Python: 3.8
Design:
- Starts from the original selected checkpoint (best_model.pth).
- Uses the exact RF-selected 32 channels per branch from experiment B.
- Replaces the other 32 channels with fixed training-derived positional means.
- Keeps the mask and means fixed throughout 20 additional epochs.
- Saves every completed epoch and a full recovery state.
- Selects the checkpoint using validation loss only.
- Evaluates the selected checkpoint on the 10 gene-test folds after training.
- Writes only to r1_d_masked32; does not modify experiment C or B inputs.
"""

import csv
import hashlib
import importlib.util
import json
import os
import random
import sqlite3
import traceback
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
)
from torch import nn, optim
from torch.utils.data import DataLoader


# ---------------------------------------------------------------------
# Fixed configuration
# ---------------------------------------------------------------------

BASE = Path(__file__).resolve().parent
OUT = BASE / "r1_d_masked32"

SELECTION_DIR = BASE / "r1_comment2_input_selection"
REFERENCE_DIR = BASE / "gene_energy_audit01"

EPOCHS = 20
SEED = 20261130
BATCH_SIZE = 256
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5

EXPECTED_ORIGINAL_SHA256 = (
    "c32b72ab16ab3035f85111d0bb0676c68bfb1fc3ca0e75d850614eb58c2e108b"
)

METRIC_FIELDS = (
    "val_loss", "AP", "accuracy", "precision", "recall",
    "specificity", "F1", "NPV", "tp", "tn", "fp", "fn"
)


# ---------------------------------------------------------------------
# General utilities
# ---------------------------------------------------------------------

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_text(path, content):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(str(temporary), str(path))


def atomic_torch_save(path, object_to_save):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(object_to_save, str(temporary))
    os.replace(str(temporary), str(path))


def log(message):
    OUT.mkdir(exist_ok=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as stream:
        stream.write(
            "{} {}\n".format(
                datetime.now().isoformat(timespec="seconds"),
                message,
            )
        )
        stream.flush()


def read_rows(path, delimiter=","):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def pair_key(row):
    return row["mirna_id"], row["mrna_id"]


def load_original():
    sources = list(BASE.glob("*BiTransAct_Model.py"))
    assert len(sources) == 1, (
        "Expected exactly one *BiTransAct_Model.py file; found: {}".format(
            [str(path.name) for path in sources]
        )
    )
    source = sources[0]
    specification = importlib.util.spec_from_file_location(
        "bitransact_original_D", str(source)
    )
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module, source


# ---------------------------------------------------------------------
# Fixed positional replacement means: identical calculation to B
# ---------------------------------------------------------------------

def calculate_training_means(model, train, original):
    sums = {}

    loader = DataLoader(
        original.myDataset(train),
        batch_size=256,
        shuffle=False,
    )

    model.eval()
    with torch.no_grad():
        for batch in loader:
            for branch, seqkey, pairkey in (
                ("m", "fea1", "fea3"),
                ("mi", "fea2", "fea4"),
            ):
                sequence = batch[seqkey]
                embedded = (
                    getattr(model, "embedding_" + branch)(sequence)
                    + getattr(model, "position_encoding_" + branch)[
                        :, :sequence.shape[1]
                    ]
                    + getattr(model, "interaction_embedding_" + branch)(
                        batch[pairkey]
                    )
                )

                if branch not in sums:
                    sums[branch] = torch.zeros_like(
                        embedded.sum(0, dtype=torch.float64)
                    )

                sums[branch] += embedded.sum(0, dtype=torch.float64)

    means = {}
    for branch in ("m", "mi"):
        # Shape: [sequence_length, 1, 64], matching B's hook broadcasting.
        means[branch] = (
            (sums[branch] / len(train))
            .float()
            .unsqueeze(1)
        )
        assert means[branch].ndim == 3
        assert means[branch].shape[1] == 1
        assert means[branch].shape[2] == 64

    return means


def load_or_create_means(model, train, original):
    means_path = OUT / "training_means.npz"

    if means_path.exists():
        with np.load(str(means_path)) as archive:
            means = {
                branch: torch.from_numpy(archive[branch].copy())
                for branch in ("m", "mi")
            }
        log("Loaded fixed training replacement means from disk.")
    else:
        means = calculate_training_means(model, train, original)

        temporary = OUT / "training_means.tmp"
        with temporary.open("wb") as stream:
            np.savez(
                stream,
                **{
                    branch: means[branch].cpu().numpy()
                    for branch in ("m", "mi")
                }
            )
        os.replace(str(temporary), str(means_path))
        log("Calculated and saved fixed training replacement means.")

    for branch in ("m", "mi"):
        assert means[branch].ndim == 3
        assert means[branch].shape[1] == 1
        assert means[branch].shape[2] == 64

    return means


# ---------------------------------------------------------------------
# Exact RF mask from B
# ---------------------------------------------------------------------

def install_channel_masks(model, retained, means):
    masks = {}

    for branch in ("m", "mi"):
        selected = retained[branch]
        assert len(selected) == 32, (branch, len(selected))
        assert len(set(selected)) == 32, branch
        assert all(0 <= int(index) < 64 for index in selected), branch

        masks[branch] = torch.tensor(
            np.isin(np.arange(64), np.asarray(selected, dtype=int)),
            dtype=torch.bool,
        )

    def make_hook(branch):
        mask = masks[branch]
        mean = means[branch]

        def hook(module, inputs):
            masked_input = torch.where(mask, inputs[0], mean)
            return (masked_input,) + inputs[1:]

        return hook

    handles = []
    for branch in ("m", "mi"):
        handle = getattr(
            model, "encoder_" + branch
        ).register_forward_pre_hook(make_hook(branch))
        handles.append(handle)

    return handles


# ---------------------------------------------------------------------
# Validation and training
# ---------------------------------------------------------------------

def validation_metrics(model, loader, criterion):
    model.eval()
    losses = []
    probabilities = []
    labels = []

    with torch.no_grad():
        for batch in loader:
            output = model(
                *(batch["fea{}".format(index)] for index in range(1, 5))
            )
            losses.append(criterion(output, batch["label"]).item())
            probabilities.extend(output[:, 1].tolist())
            labels.extend(
                batch["label"][:, 1].to(torch.int64).tolist()
            )

    prediction = np.asarray(probabilities) > 0.5
    tn, fp, fn, tp = map(
        int,
        confusion_matrix(labels, prediction, labels=[0, 1]).ravel(),
    )

    return {
        "val_loss": float(np.mean(losses)),
        "AP": float(average_precision_score(labels, probabilities)),
        "accuracy": float(accuracy_score(labels, prediction)),
        "precision": float(
            precision_score(labels, prediction, zero_division=0)
        ),
        "recall": float(tp / (tp + fn)) if (tp + fn) else 0.0,
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "F1": float(f1_score(labels, prediction, zero_division=0)),
        "NPV": float(tn / (tn + fn)) if (tn + fn) else 0.0,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def validation_predictions(model, loader):
    model.eval()
    probabilities = []
    labels = []

    with torch.no_grad():
        for batch in loader:
            output = model(
                *(batch["fea{}".format(index)] for index in range(1, 5))
            )
            probabilities.extend(output[:, 1].tolist())
            labels.extend(
                batch["label"][:, 1].to(torch.int64).tolist()
            )

    return np.asarray(probabilities), np.asarray(labels)


def train_epoch(model, loader, optimizer, criterion):
    model.train()
    losses = []

    for batch in loader:
        output = model(
            *(batch["fea{}".format(index)] for index in range(1, 5))
        )
        loss = criterion(output, batch["label"])

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    return float(np.mean(losses))


# ---------------------------------------------------------------------
# History, plots, and recovery
# ---------------------------------------------------------------------

def write_history(history):
    atomic_write_text(
        OUT / "history.json",
        json.dumps(history, indent=2),
    )

    fieldnames = (
        "epoch",
        "train_loss",
        *METRIC_FIELDS,
        "is_best_by_val_loss",
    )

    temporary = OUT / "history.csv.tmp"
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)

    os.replace(str(temporary), str(OUT / "history.csv"))


def plot_history(history):
    epochs = [row["epoch"] for row in history]
    train_loss = [
        np.nan if row["train_loss"] is None else row["train_loss"]
        for row in history
    ]
    val_loss = [row["val_loss"] for row in history]

    plt.figure(figsize=(7.2, 4.4))
    plt.plot(epochs, train_loss, marker="o", label="Training loss")
    plt.plot(epochs, val_loss, marker="o", label="Validation loss")
    plt.xlabel("Additional fine-tuning epoch")
    plt.ylabel("Cross-entropy loss")
    plt.title("D: RF-masked 32-channel learning curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(str(OUT / "loss_curve.png"), dpi=220)
    plt.savefig(str(OUT / "loss_curve.pdf"))
    plt.close()

    plt.figure(figsize=(7.2, 4.4))
    for metric, label in (
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("specificity", "Specificity"),
        ("F1", "F1"),
        ("NPV", "NPV"),
    ):
        plt.plot(
            epochs,
            [row[metric] for row in history],
            marker="o",
            label=label,
        )
    plt.ylim(0, 1.02)
    plt.xlabel("Additional fine-tuning epoch")
    plt.ylabel("Validation metric at threshold 0.5")
    plt.title("D: validation operating-point metrics")
    plt.legend(ncol=2)
    plt.tight_layout()
    plt.savefig(str(OUT / "validation_metrics_curve.png"), dpi=220)
    plt.savefig(str(OUT / "validation_metrics_curve.pdf"))
    plt.close()

    plt.figure(figsize=(7.2, 4.4))
    plt.plot(
        epochs,
        [row["AP"] for row in history],
        marker="o",
    )
    plt.ylim(0, 1.02)
    plt.xlabel("Additional fine-tuning epoch")
    plt.ylabel("Average precision")
    plt.title("D: validation average precision")
    plt.tight_layout()
    plt.savefig(str(OUT / "validation_ap_curve.png"), dpi=220)
    plt.savefig(str(OUT / "validation_ap_curve.pdf"))
    plt.close()


def recovery_payload(
    epoch,
    model,
    optimizer,
    train_generator,
    history,
    best_epoch,
    best_loss,
):
    return {
        "completed_epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "train_generator_state": train_generator.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "numpy_rng_state": np.random.get_state(),
        "python_rng_state": random.getstate(),
        "history": history,
        "best_epoch": best_epoch,
        "best_loss": best_loss,
    }


# ---------------------------------------------------------------------
# Final test evaluation, after checkpoint selection only
# ---------------------------------------------------------------------

def score_gene_pair(model, original, mirna, target, expected_windows):
    padded = mirna.ljust(30, "X")
    windows = original.get_cts(original.reverse_seq(target), 5)

    assert len(windows) == expected_windows, (
        len(windows),
        expected_windows,
    )

    maximum = 0.0

    for offset in range(0, len(windows), 128):
        columns = [[], [], [], []]

        for window in windows[offset:offset + 128]:
            pairing_function = (
                original.get_interaction_map_for_test_short
                if "X" in window
                else original.get_interaction_map_for_test
            )
            pairing = pairing_function(padded, window)

            vectors = [
                original.get_embedding(window),
                original.get_embedding(padded),
                *pairing,
            ]

            for column, vector in zip(columns, vectors):
                column.append(vector)

        tensors = [
            torch.tensor(column, dtype=torch.long)
            for column in columns
        ]

        values = model(*tensors)[:, 1]
        assert torch.isfinite(values).all()
        maximum = max(maximum, values.max().item())

    return maximum


def evaluate_keys(keys, prior, d_scores):
    labels = [int(prior[ident]["label"]) for ident in keys]
    results = {}

    methods = (
        (
            "A_original",
            [float(prior[ident]["original"]) for ident in keys],
        ),
        (
            "D_masked32",
            [float(d_scores[ident]) for ident in keys],
        ),
    )

    for name, probabilities in methods:
        prediction = np.asarray(probabilities) > 0.5
        tn, fp, fn, tp = map(
            int,
            confusion_matrix(
                labels,
                prediction,
                labels=[0, 1],
            ).ravel(),
        )

        results[name] = {
            "AP": float(average_precision_score(labels, probabilities)),
            "accuracy": float(accuracy_score(labels, prediction)),
            "precision": float(
                precision_score(labels, prediction, zero_division=0)
            ),
            "recall": float(tp / (tp + fn)) if (tp + fn) else 0.0,
            "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
            "F1": float(f1_score(labels, prediction, zero_division=0)),
            "NPV": float(tn / (tn + fn)) if (tn + fn) else 0.0,
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
        }

    return results


def run_gene_tests(model, original, data_dir, dev_path):
    reference_rows = read_rows(
        REFERENCE_DIR / "pair_scores.csv"
    )
    prior = {
        pair_key(row): row
        for row in reference_rows
    }

    test_paths = [
        data_dir / "miRAW_Test{}.txt".format(index)
        for index in range(10)
    ]
    folds = [
        read_rows(path, delimiter="\t")
        for path in test_paths
    ]

    pairs = {}

    for fold in folds:
        for row in fold:
            ident = pair_key(row)
            normalized = tuple(
                row[name].upper().replace("T", "U")
                for name in ("mirna_seq", "mrna_seq")
            )

            if ident in pairs:
                assert pairs[ident] == normalized, (
                    "Sequence mismatch across test folds: {}".format(ident)
                )
            else:
                pairs[ident] = normalized

            assert ident in prior, "Missing reference pair: {}".format(ident)
            assert int(prior[ident]["label"]) == int(row["label"])

    assert set(pairs) == set(prior), (
        "Test pair IDs do not match reference pair IDs: {} vs {}".format(
            len(pairs), len(prior)
        )
    )

    database_path = OUT / "progress.sqlite"
    database = sqlite3.connect(str(database_path))
    database.execute(
        """
        CREATE TABLE IF NOT EXISTS scores (
            mi TEXT,
            gene TEXT,
            score REAL,
            PRIMARY KEY (mi, gene)
        )
        """
    )
    database.commit()

    saved = {
        (mi, gene): score
        for mi, gene, score in database.execute(
            "SELECT mi, gene, score FROM scores"
        )
    }

    model.eval()

    for ident, (mirna, target) in pairs.items():
        if ident in saved:
            continue

        score = score_gene_pair(
            model,
            original,
            mirna,
            target,
            int(prior[ident]["windows"]),
        )

        with database:
            database.execute(
                "INSERT INTO scores VALUES (?, ?, ?)",
                (ident[0], ident[1], score),
            )

        saved[ident] = score

        if len(saved) == 1 or len(saved) % 25 == 0:
            log(
                "Gene-test pairs scored: {} / {}".format(
                    len(saved), len(pairs)
                )
            )

    database.close()
    assert set(saved) == set(prior)

    reports = {}
    for path, fold in zip(test_paths, folds):
        keys = [pair_key(row) for row in fold]
        reports[path.stem] = evaluate_keys(keys, prior, saved)

    metric_names = (
        "AP", "accuracy", "precision", "recall",
        "specificity", "F1", "NPV",
    )

    reports["mean_10"] = {}
    for method in ("A_original", "D_masked32"):
        reports["mean_10"][method] = {
            metric: float(
                np.mean([
                    reports[path.stem][method][metric]
                    for path in test_paths
                ])
            )
            for metric in metric_names
        }

    development_rows = read_rows(dev_path, delimiter="\t")
    development = {
        pair_key(row)
        for row in development_rows
    }
    clean = set(pairs) - development

    # Pair-level unseen only; this is not a gene-level split.
    assert len(clean) == 5796, (
        "Unexpected number of development-unseen pairs: {}".format(
            len(clean)
        )
    )

    reports["unique_unseen_pairs"] = evaluate_keys(
        sorted(clean),
        prior,
        saved,
    )

    output_path = OUT / "test_pair_scores.csv"
    with output_path.open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "mirna_id",
            "mrna_id",
            "label",
            "seen_in_development",
            "windows",
            "A_original",
            "D_masked32",
        ])

        for ident, row in prior.items():
            writer.writerow([
                ident[0],
                ident[1],
                row["label"],
                int(ident in development),
                row["windows"],
                row["original"],
                saved[ident],
            ])

    atomic_write_text(
        OUT / "test_report.json",
        json.dumps(reports, indent=2),
    )
    log("Gene-test evaluation completed.")
    return reports


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def run():
    OUT.mkdir(exist_ok=True)

    checkpoint = BASE / "best_model.pth"
    data_path = BASE / "Data" / "miRAW_Train_Validation.txt"
    selection_report_path = SELECTION_DIR / "report.json"
    selection_predictions_path = (
        SELECTION_DIR / "validation_predictions.csv"
    )
    reference_manifest_path = REFERENCE_DIR / "manifest.json"
    reference_pair_scores_path = REFERENCE_DIR / "pair_scores.csv"

    test_paths = [
        BASE / "Data" / "miRAW_Test{}.txt".format(index)
        for index in range(10)
    ]

    required_paths = [
        checkpoint,
        data_path,
        selection_report_path,
        selection_predictions_path,
        reference_manifest_path,
        reference_pair_scores_path,
        BASE / "utils.py",
    ] + test_paths

    missing = [str(path) for path in required_paths if not path.exists()]
    assert not missing, "Missing required input files:\n{}".format(
        "\n".join(missing)
    )

    original, source = load_original()

    assert sha256(checkpoint) == EXPECTED_ORIGINAL_SHA256, (
        "best_model.pth hash does not match the expected original checkpoint."
    )

    reference_manifest = json.loads(
        reference_manifest_path.read_text(encoding="utf-8")
    )

    for path in [
        checkpoint,
        data_path,
        source,
        BASE / "utils.py",
    ] + test_paths:
        assert sha256(path) == reference_manifest[path.name], (
            "Input differs from the previously audited input: {}".format(path)
        )

    input_files = [
        checkpoint,
        data_path,
        source,
        BASE / "utils.py",
    ] + test_paths + [
        selection_report_path,
        selection_predictions_path,
        reference_manifest_path,
        reference_pair_scores_path,
        Path(__file__),
    ]

    input_hashes = {
        str(path.relative_to(BASE)): sha256(path)
        for path in input_files
    }

    configuration = {
        "arm": "D_RF_masked32_continuation",
        "epochs": EPOCHS,
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "architecture": "BiTransformer(5,64,16,8,0.1,2)",
        "retained_channels_per_branch": 32,
        "replacement": (
            "fixed positional means calculated from training data "
            "using the original checkpoint"
        ),
        "mask_source": "r1_comment2_input_selection/report.json",
        "checkpoint_selection": (
            "minimum validation loss among epochs 0..20"
        ),
        "test_evaluation": (
            "only after checkpoint selection; no test-based selection"
        ),
        "original_checkpoint_sha256": EXPECTED_ORIGINAL_SHA256,
        "inputs_sha256": input_hashes,
    }

    config_path = OUT / "config.json"
    if config_path.exists():
        existing_configuration = json.loads(
            config_path.read_text(encoding="utf-8")
        )
        assert existing_configuration == configuration, (
            "Existing D configuration/input hashes differ. "
            "Do not mix this run with different code or input files."
        )
    else:
        existing_run_files = [
            OUT / "resume_state.pth",
            OUT / "history.json",
            OUT / "progress.sqlite",
        ] + list(OUT.glob("epoch_*.pth"))

        assert not any(path.exists() for path in existing_run_files), (
            "D output files exist but config.json is missing. "
            "Stop and inspect r1_d_masked32; files will not be overwritten."
        )
        atomic_write_text(
            config_path,
            json.dumps(configuration, indent=2),
        )

    torch.set_num_threads(8)

    train, validation = original.read_data(data_path)
    assert len(validation) == 4329, len(validation)

    selection_report = json.loads(
        selection_report_path.read_text(encoding="utf-8")
    )
    retained = selection_report["retained_zero_based"]

    assert set(retained.keys()) == {"m", "mi"}
    assert len(retained["m"]) == 32
    assert len(retained["mi"]) == 32

    # Load the original checkpoint. It is read-only.
    model = original.BiTransformer(5, 64, 16, 8, 0.1, 2)
    model.load_state_dict(
        torch.load(
            str(checkpoint),
            map_location="cpu",
            weights_only=True,
        )
    )
    model.eval()

    # Means are computed once from the original checkpoint and training data.
    means = load_or_create_means(model, train, original)

    # Install the B-equivalent fixed masks.
    hook_handles = install_channel_masks(model, retained, means)

    train_generator = torch.Generator()
    train_generator.manual_seed(SEED)

    train_loader = DataLoader(
        original.myDataset(train),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=train_generator,
    )
    validation_loader = DataLoader(
        original.myDataset(validation),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # Before training, reproduce B's frozen RF-masked validation predictions.
    d_epoch0_scores, d_epoch0_labels = validation_predictions(
        model, validation_loader
    )
    b_reference = read_rows(selection_predictions_path)

    assert len(b_reference) == len(validation) == 4329

    for row, item in zip(b_reference, validation):
        mi, target, label = item
        assert (
            row["miRNA"],
            row["mRNA_site"],
            int(row["label"]),
        ) == (mi, target, label[1])

    np.testing.assert_allclose(
        d_epoch0_scores,
        [float(row["rf32"]) for row in b_reference],
        atol=1e-6,
        rtol=0,
    )

    expected_labels = np.asarray(
        [item[2][1] for item in validation]
    )
    assert np.array_equal(d_epoch0_labels, expected_labels)

    log(
        "Verified all 4329 Epoch-0 validation predictions against B. "
        "D implementation check passed."
    )

    resume_path = OUT / "resume_state.pth"

    if resume_path.exists():
        state = torch.load(
            str(resume_path),
            map_location="cpu",
            weights_only=False,
        )

        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        train_generator.set_state(state["train_generator_state"])
        torch.set_rng_state(state["torch_rng_state"])
        np.random.set_state(state["numpy_rng_state"])
        random.setstate(state["python_rng_state"])

        history = state["history"]
        completed_epoch = state["completed_epoch"]
        best_epoch = state["best_epoch"]
        best_loss = state["best_loss"]

        assert 0 <= completed_epoch <= EPOCHS
        assert len(history) == completed_epoch + 1
        assert history[-1]["epoch"] == completed_epoch

        log(
            "RESUME: recovered after epoch {}; next epoch is {}.".format(
                completed_epoch, completed_epoch + 1
            )
        )
    else:
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)

        initial = validation_metrics(
            model, validation_loader, criterion
        )

        history = [{
            "epoch": 0,
            "train_loss": None,
            **initial,
            "is_best_by_val_loss": 1,
        }]

        completed_epoch = 0
        best_epoch = 0
        best_loss = initial["val_loss"]

        atomic_torch_save(
            OUT / "epoch_000_initial.pth",
            model.state_dict(),
        )
        atomic_torch_save(
            OUT / "best_by_val_loss.pth",
            model.state_dict(),
        )

        write_history(history)
        plot_history(history)

        atomic_torch_save(
            resume_path,
            recovery_payload(
                0,
                model,
                optimizer,
                train_generator,
                history,
                best_epoch,
                best_loss,
            ),
        )

        log(
            "START: D 32-channel masked continuation; "
            "epoch 0 AP={:.10f}; validation loss={:.10f}.".format(
                initial["AP"], best_loss
            )
        )

    # Reconcile best checkpoint from the last committed recovery state.
    best_epoch_path = (
        OUT / "epoch_000_initial.pth"
        if best_epoch == 0
        else OUT / "epoch_{:03d}.pth".format(best_epoch)
    )
    assert best_epoch_path.exists(), best_epoch_path

    committed_best = torch.load(
        str(best_epoch_path),
        map_location="cpu",
        weights_only=True,
    )
    atomic_torch_save(
        OUT / "best_by_val_loss.pth",
        committed_best,
    )

    write_history(history)
    plot_history(history)

    # Train only the remaining epochs.
    for epoch in range(completed_epoch + 1, EPOCHS + 1):
        train_loss = train_epoch(
            model, train_loader, optimizer, criterion
        )
        metrics = validation_metrics(
            model, validation_loader, criterion
        )

        is_best = metrics["val_loss"] < best_loss
        if is_best:
            best_loss = metrics["val_loss"]
            best_epoch = epoch
            atomic_torch_save(
                OUT / "best_by_val_loss.pth",
                model.state_dict(),
            )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            **metrics,
            "is_best_by_val_loss": int(is_best),
        })

        # Save the completed epoch's weights.
        atomic_torch_save(
            OUT / "epoch_{:03d}.pth".format(epoch),
            model.state_dict(),
        )

        # Save history/plots, then the full recovery state.
        write_history(history)
        plot_history(history)

        atomic_torch_save(
            resume_path,
            recovery_payload(
                epoch,
                model,
                optimizer,
                train_generator,
                history,
                best_epoch,
                best_loss,
            ),
        )

        log(
            "epoch {:02d}/{:02d}: train_loss={:.8f}; "
            "val_loss={:.8f}; AP={:.8f}; precision={:.8f}; "
            "recall={:.8f}; specificity={:.8f}; F1={:.8f}; "
            "NPV={:.8f}; best_epoch={}.".format(
                epoch,
                EPOCHS,
                train_loss,
                metrics["val_loss"],
                metrics["AP"],
                metrics["precision"],
                metrics["recall"],
                metrics["specificity"],
                metrics["F1"],
                metrics["NPV"],
                best_epoch,
            )
        )

    # Load the selected checkpoint, not automatically epoch 20.
    best_state = torch.load(
        str(OUT / "best_by_val_loss.pth"),
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(best_state)
    model.eval()

    log(
        "TRAINING COMPLETE: selected epoch={}, best validation loss={:.10f}. "
        "Starting final gene-test evaluation.".format(
            best_epoch, best_loss
        )
    )

    # Test data are read only after checkpoint selection is complete.
    test_reports = run_gene_tests(
        model,
        original,
        BASE / "Data",
        data_path,
    )

    assert sha256(checkpoint) == EXPECTED_ORIGINAL_SHA256

    summary = {
        "experiment": "D_RF_masked32_continuation",
        "best_epoch_by_validation_loss": best_epoch,
        "best_validation_loss": best_loss,
        "epoch_0": history[0],
        "best_validation_metrics": next(
            row for row in history if row["epoch"] == best_epoch
        ),
        "epoch_20": history[-1],
        "original_checkpoint_sha256_after": sha256(checkpoint),
        "test_evaluation": (
            "Performed after checkpoint selection. Test data were not used "
            "for training or checkpoint selection."
        ),
        "test_reports": test_reports,
    }

    atomic_write_text(
        OUT / "report.json",
        json.dumps(summary, indent=2),
    )

    for handle in hook_handles:
        handle.remove()

    log(
        "COMPLETE: D selected epoch={}; original checkpoint unchanged; "
        "test evaluation completed.".format(best_epoch)
    )


if __name__ == "__main__":
    try:
        run()
    except BaseException:
        OUT.mkdir(exist_ok=True)
        log(traceback.format_exc())
        raise
