import argparse
import csv
import hashlib
import json
import os
import random
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset
import original
from models import ARMS, build

ROOT = Path(__file__).resolve().parent
KEYS = ("fea1", "fea2", "fea3", "fea4")


def metrics(labels, scores):
    predictions = np.asarray(scores) > 0.5
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel().tolist()
    def ratio(num, den):
        return num / den if den else None
    return dict(AP=float(average_precision_score(labels, scores)), recall=ratio(tp, tp+fn),
                specificity=ratio(tn, tn+fp), precision=ratio(tp, tp+fp), NPV=ratio(tn, tn+fn),
                accuracy=ratio(tp+tn, len(labels)), F1=float(f1_score(labels, predictions, zero_division=0)),
                tp=tp, fp=fp, tn=tn, fn=fn)


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cached_sites(path, cache):
    tag = fingerprint(path) + fingerprint(ROOT / "utils.py")[:8] + fingerprint(ROOT / "original.py")[:8]
    file = cache / (tag + ".pt")
    if not file.exists():
        from os import getpid
        splits = []
        for rows in original.read_data(path):
            batches = list(DataLoader(original.myDataset(rows), batch_size=256))
            splits.append([torch.cat([batch[key] for batch in batches]) for key in (*KEYS, "label")])
        temp = cache / f"{tag}.{getpid()}.tmp"
        torch.save(splits, temp)
        temp.replace(file)
    return [TensorDataset(*group) for group in torch.load(file, weights_only=True)]


def batch_score(model, arm, features, labels):
    output = model(*features)
    loss = torch.nn.functional.cross_entropy(output, labels)
    probs = output.softmax(1) if arm == "logistic" else output
    return loss, probs[:, 1]


@torch.inference_mode()
def gene_eval(model, arm, device, data, out):
    import sqlite3
    model.eval()
    results = {}
    with sqlite3.connect(out / "gene_cache.sqlite") as db:
        db.execute("create table if not exists cache(mi text, target text, score real, primary key(mi,target))")
        for index in range(10):
            stem = f"miRAW_Test{index}"
            labels, scores = [], []
            with (out / (stem + ".csv")).open("w", newline="") as dest, (data / (stem+".txt")).open() as src:
                writer = csv.writer(dest)
                writer.writerow(["mirna_id", "mrna_id", "label", "score"])
                for row in csv.DictReader(src, delimiter="\t"):
                    mi, target = [row[key].upper().replace("T","U") for key in ("mirna_seq","mrna_seq")]
                    hit = db.execute("select score from cache where mi=? and target=?", (mi,target)).fetchone()
                    if hit is None:
                        windows = original.get_cts(original.reverse_seq(target), 5)
                        padded = mi.ljust(30, "X")
                        score = 0.0
                        for start in range(0, len(windows), 128):
                            vectors = []
                            for win in windows[start:start+128]:
                                align = original.get_interaction_map_for_test_short if "X" in win else original.get_interaction_map_for_test
                                vectors.append((original.get_embedding(win), original.get_embedding(padded), *align(padded, win)))
                            values = model(*(torch.tensor(column, device=device) for column in zip(*vectors)))
                            probs = values.softmax(1) if arm == "logistic" else values
                            score = max(score, probs[:,1].max().item())
                        db.execute("insert into cache values(?,?,?)", (mi,target,score))
                    else:
                        score = hit[0]
                    labels.append(int(row["label"]))
                    scores.append(score)
                    writer.writerow([row["mirna_id"], row["mrna_id"], labels[-1], score])
                    if len(labels) % 100 == 0:
                        db.commit()
            db.commit()
            results[stem] = metrics(labels, scores)
            print(arm, stem, results[stem], flush=True)
    return results


def train(arm, args, splits, device):
    out = args.out / arm
    out.mkdir(parents=True, exist_ok=True)
    config = dict(arm=arm, seed=42, epochs=60, torch=str(torch.__version__), device=str(device),
                  batch_size=256, lr=0.0001, weight_decay=0.00001,
                  hashes={p.name:fingerprint(p) for p in [*sorted(args.data.glob("miRAW*.txt")), ROOT/"models.py", ROOT/"run.py", ROOT/"original.py", ROOT/"utils.py"]})
    manifest = out / "config.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise RuntimeError(f"Configuration changed; use a fresh output directory: {out}")
    manifest.write_text(json.dumps(config, indent=2))
    if (out/"report.json").exists():
        return
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    generator = torch.Generator().manual_seed(42)
    model = build(arm).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    history, best = [], float("inf")
    last = out / "latest.pt"
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history, best = state["history"], state["best"]
        generator.set_state(state["order"])
        torch.set_rng_state(state["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["gpu_rng"])
    for epoch in range(len(history)+1, 61):
        model.train()
        train_losses = []
        for *features, labels in DataLoader(splits[0], batch_size=256, shuffle=True, generator=generator):
            optimizer.zero_grad()
            loss, _ = batch_score(model, arm, [x.to(device) for x in features], labels.to(device))
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
        model.eval()
        losses, targets, scores = [], [], []
        with torch.inference_mode():
            for *features, labels in DataLoader(splits[1], batch_size=256):
                loss, probs = batch_score(model, arm, [x.to(device) for x in features], labels.to(device))
                losses.append(loss.item())
                targets.extend(labels[:,1].tolist())
                scores.extend(probs.tolist())
        val = float(np.mean(losses))
        history.append(dict(epoch=epoch, train_loss=float(np.mean(train_losses)), val_loss=val, **metrics(targets,scores)))
        if not np.isfinite(val):
            raise RuntimeError("Non-finite validation loss")
        if val < best:
            best = val
            save(out/"best.pt", model.state_dict())
        save(last, dict(model=model.state_dict(), optimizer=optimizer.state_dict(), history=history, best=best,
                        order=generator.get_state(), cpu_rng=torch.get_rng_state(),
                        gpu_rng=torch.cuda.get_rng_state() if device.type=="cuda" else None))
        (out/"history.json").write_text(json.dumps(history, indent=2))
        print(arm, epoch, history[-1], flush=True)
    model.load_state_dict(torch.load(out/"best.pt", map_location=device, weights_only=True))
    test = gene_eval(model, arm, device, args.data, out)
    report = dict(arm=arm, parameters=sum(p.numel() for p in model.parameters()),
                  validation=min(history,key=lambda row:row["val_loss"]), gene=test,
                  mean_gene={key:float(np.mean([row[key] for row in test.values()])) for key in ("AP","recall","specificity","F1","accuracy")})
    temp = out/"report.tmp"
    temp.write_text(json.dumps(report, indent=2))
    temp.replace(out/"report.json")


def main(default="all"):
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=(*ARMS,"all"), default=default)
    parser.add_argument("--data", type=Path, default=ROOT/"Data")
    parser.add_argument("--out", type=Path, default=ROOT/"runs")
    parser.add_argument("--device", choices=("auto","cpu","cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    splits = cached_sites(args.data/"miRAW_Train_Validation.txt", args.out)
    for arm in ARMS if args.arm=="all" else (args.arm,):
        train(arm, args, splits, device)


if __name__ == "__main__":
    main()
