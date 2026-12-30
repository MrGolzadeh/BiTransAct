"""Site-level validation experiment with a frozen BiTransAct checkpoint."""
import argparse
import csv
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader


BASE = Path(__file__).resolve().parent
WORDS = list("ACGU") + ["".join(pair) for pair in itertools.product("ACGU", repeat=2)]


def descriptors(sequence):
    result = []
    for size in (1, 2):
        windows = [sequence[start:start + size] for start in range(len(sequence) - size + 1)]
        result.extend(windows.count(word) / max(len(windows), 1) for word in WORDS if len(word) == size)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=BASE / "best_model.pth")
    parser.add_argument("--data", type=Path, default=BASE / "Data" / "miRAW_Train_Validation.txt")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--duplex-energy", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    source, = BASE.glob("*BiTransAct_Model.py")
    spec = importlib.util.spec_from_file_location("original_bitransact", source)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    model = original.BiTransformer(5, 64, 16, 8, 0.1, 2)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    blocks = []
    handle = model.fc1.register_forward_pre_hook(lambda module, inputs: blocks.append(inputs[0].detach().numpy().copy()))
    metadata = {}
    energies = {}
    if args.duplex_energy:
        import RNA
        metadata["energy"] = dict(program="ViennaRNA duplexfold", version=RNA.__version__,
                                  temperature_C=RNA.cvar.temperature, unit="kcal/mol", orientation="both native 5'-3'")
    matrices = {}
    for split, rows in zip(("train", "val"), original.read_data(args.data)):
        blocks.clear()
        probabilities = []
        with torch.inference_mode():
            for batch in DataLoader(original.myDataset(rows), batch_size=128, shuffle=False):
                probabilities.extend(model(*(batch[f"fea{index}"] for index in range(1, 5)))[:, 1].tolist())
        composition = np.asarray([descriptors(mi) + descriptors(target) for mi, target, label in rows])
        labels = np.array([label[1] for mi, target, label in rows])
        if args.duplex_energy:
            values = []
            for mi, target, label in rows:
                if set(mi + target) - set("ACGU"):
                    raise ValueError("Noncanonical or padded RNA in raw data")
                value = RNA.duplexfold(mi, target).energy
                if not np.isfinite(value) or abs(value) > 1000:
                    raise ValueError("Invalid duplex energy")
                values.append(value)
            energies[split] = np.asarray(values)[:, None]
            metadata["energy"][split + "_range"] = [min(values), max(values)]
        matrices[split] = np.concatenate(blocks), composition, labels, np.asarray(probabilities)
        metadata[split] = {"n": len(rows), "positive": int(labels.sum())}
        print(f"Finished extracting {split}: {len(rows)} sites", flush=True)
        if split == "val":
            val_rows = rows
    handle.remove()
    hidden, composition, labels, _ = matrices["train"]
    val_hidden, val_composition, truth, original_prob = matrices["val"]
    forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=42, n_jobs=args.threads)
    forest.fit(composition, labels)
    selected = np.argsort(-forest.feature_importances_, kind="stable")[:10]
    names = [f"{strand}:{word}" for strand in ("miRNA", "mRNA") for word in WORDS]
    metadata["selected"] = [names[index] for index in selected]
    scores = {"original_checkpoint": original_prob}
    for name, columns in (("frozen_only", []), ("plus_all", list(range(len(names)))), ("plus_selected", selected)):
        head = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))
        head.fit(np.column_stack((hidden, composition[:, columns])), labels)
        scores[name] = head.predict_proba(np.column_stack((val_hidden, val_composition[:, columns])))[:, 1]
    metrics = {}
    if args.duplex_energy:
        for name, use_composition in (("plus_energy", False), ("plus_all_energy", True)):
            train_parts = [hidden, composition] if use_composition else [hidden]
            val_parts = [val_hidden, val_composition] if use_composition else [val_hidden]
            head = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))
            head.fit(np.column_stack(train_parts + [energies["train"]]), labels)
            scores[name] = head.predict_proba(np.column_stack(val_parts + [energies["val"]]))[:, 1]
    for name, probability in scores.items():
        predicted = probability > 0.5
        tn, fp, fn, tp = confusion_matrix(truth, predicted, labels=[0, 1]).ravel()
        metrics[name] = dict(AP=average_precision_score(truth, probability), F1=f1_score(truth, predicted),
                             recall=tp/(tp+fn), specificity=tn/(tn+fp), precision=precision_score(truth, predicted, zero_division=0))
    with (args.out / "paired_validation.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["miRNA", "mRNA_site", "label", *scores])
        for row, values in zip(val_rows, zip(truth, *scores.values())):
            writer.writerow([*row[:2], *values])
    metadata.update(checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                    dataset_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
                    torch_version=torch.__version__, sklearn_version=sklearn.__version__, metrics=metrics)
    (args.out / "report.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
