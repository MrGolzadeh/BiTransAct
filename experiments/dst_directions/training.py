import csv
import hashlib
import json
import math

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from analyze import metrics
from torch.utils.data import DataLoader

from model import BiTransformer
from utils import records, site_dataset, features, windows


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def network(direction):
    return BiTransformer(5, 64, 16, 8, 0.1, 2, direction)


def output(logits, arm):
    evidence = F.softplus(logits)
    alpha = 1 + evidence
    strength = alpha.sum(1, keepdim=True)
    return alpha / strength, 2 / strength[:, 0]


def objective(logits, labels, arm, epoch):
    alpha = 1 + F.softplus(logits)
    true_alpha = alpha.gather(1, labels[:, None]).flatten()
    expected_ce = torch.digamma(alpha.sum(1)) - torch.digamma(true_alpha)
    masked = alpha.scatter(1, labels[:, None], 1.)
    prior = torch.distributions.Dirichlet(torch.ones_like(masked))
    penalty = torch.distributions.kl_divergence(torch.distributions.Dirichlet(masked), prior)
    return (expected_ce + min(epoch / 10., 1.) * penalty).mean()


def loader(data, args, shuffle=False):
    return DataLoader(data, batch_size=args.batch, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(args.seed))


@torch.inference_mode()
def validation(model, data, args):
    model.eval()
    probs, ignorance, losses = [], [], []
    for *inputs, labels in loader(data, args):
        logits = model(*(value.to(args.device) for value in inputs))
        probs_batch, mass = output(logits, args.arm)
        losses.extend((-probs_batch.gather(1, labels[:, None].to(args.device)).log()).cpu().flatten().tolist())
        probs.extend(probs_batch[:, 1].cpu().tolist())
        if mass is not None:
            ignorance.extend(mass.cpu().tolist())
    return float(np.mean(losses)), np.asarray(probs), ignorance


def train(args):
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.data / "miRAW_Train_Validation.txt"
    config = {**vars(args), "torch": str(torch.__version__), "train_file_sha256": digest(path)}
    (args.out / "config.json").write_text(json.dumps(config, default=str, indent=2))
    rows = list(records(path, True))
    train_data, val_data = [site_dataset([r for r in rows if r["split"] == split])
                            for split in ("train", "val")]
    model = network(args.direction).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    batches = loader(train_data, args, True)
    best = math.inf
    with (args.out / "history.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        names = ["accuracy","precision","recall","specificity","f1","npv","ap","roc_auc"]
        header = ["epoch",*names,"train_objective","val_predictive_nll","best_epoch","p_min","p_max","mean_u"]
        writer.writerow(header)
        labels_val = val_data.tensors[-1].numpy()
        print(" | ".join(header), flush=True)
        for epoch in range(1, args.epochs+1):
            model.train()
            total = 0.
            for *inputs, labels in batches:
                optimizer.zero_grad(set_to_none=True)
                logits = model(*(value.to(args.device) for value in inputs))
                loss = objective(logits, labels.to(args.device), args.arm, epoch)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                loss.backward()
                optimizer.step()
                total += loss.item() * len(labels)
            nll, probs, ignorance = validation(model, val_data, args)
            if not np.isfinite(nll):
                raise FloatingPointError("Nonfinite validation loss")
            if nll < best:
                best, best_epoch = nll, epoch
                torch.save({"weights":model.state_dict(),"epoch":epoch,"nll":nll,
                            "arm":args.arm}, args.out / "best.tmp")
                (args.out / "best.tmp").replace(args.out / "best.pt")
            scores = metrics(labels_val, probs)
            scores.update(ap=average_precision_score(labels_val,probs),roc_auc=roc_auc_score(labels_val,probs))
            record = [epoch,*(scores[key] for key in names),total / len(train_data),nll,best_epoch,
                      probs.min(),probs.max(),np.mean(ignorance)]
            writer.writerow(record)
            handle.flush()
            print(" | ".join(str(value) if isinstance(value,int) else f"{value:.4f}" for value in record),flush=True)

    (args.out / "trained").write_text(str(best_epoch))


@torch.inference_mode()
def predict(args):
    config = json.loads((args.out / "config.json").read_text())
    if not (args.out / "trained").exists() or config["train_file_sha256"] != digest(args.data / "miRAW_Train_Validation.txt"):
        raise ValueError("Incomplete training or changed site file")
    ckpt = torch.load(args.out / "best.pt", map_location="cpu", weights_only=True)
    if ckpt["arm"] != args.arm:
        raise ValueError("Wrong checkpoint arm")
    model = network(args.direction)
    model.load_state_dict(ckpt["weights"])
    model.to(args.device).eval()
    rows = [r for r in records(args.data / "miRAW_Train_Validation.txt", True) if r["split"]=="val"]
    _, probs, masses = validation(model, site_dataset(rows), args)
    fields = ["level","set","row_id","mirna_id","mrna_id","label","windows","rule","p","u"]
    with (args.out / "predictions.tmp").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        def emit(row, level, subset, count, rule, prob, mass):
            identity = {key:row[key] for key in ("row_id","mirna_id","mrna_id","label")}
            writer.writerow(dict(identity,level=level,set=subset,windows=count,rule=rule,p=prob,u=mass))
        for idx, row in enumerate(rows):
            emit(row,"site","validation",1,"site",probs[idx],masses[idx] if masses else "")
        test_hashes = {}
        for subset in range(10):
            path = args.data / f"miRAW_Test{subset}.txt"
            test_hashes[path.name] = digest(path)
            for row in records(path):
                sites = list(windows(row["mrna_seq"]))
                scores, uncertainties = [], []
                test_batch = args.test_inference_batch_size
                for start in range(0, len(sites), test_batch):
                    batch = [features(row["mirna_seq"],seq,short) for seq,short in sites[start:start+test_batch]]
                    logits = model(*(torch.stack(col).to(args.device) for col in zip(*batch)))
                    prob, mass = output(logits, args.arm)
                    scores.extend(prob[:,1].cpu().tolist())
                    if mass is not None:
                        uncertainties.extend(mass.cpu().tolist())
                if not np.isfinite(scores).all() or not np.isfinite(uncertainties).all():
                    raise FloatingPointError("Nonfinite window output")
                order = np.argsort(-np.asarray(scores),kind="stable")
                for rule, indices in [("mean",order),("max",order[:1]),("top3",order[:3])]:
                    emit(row,"gene",subset,len(sites),rule,np.mean(np.asarray(scores)[indices]),
                         np.mean(np.asarray(uncertainties)[indices]) if uncertainties else "")
            print(f"Finished test set {subset}",flush=True)
    (args.out / "test_hashes.json").write_text(json.dumps(test_hashes))
    (args.out / "predictions.tmp").replace(args.out / "predictions.csv")
