"""Run the two DST ablations sequentially in isolated CPU processes."""
import argparse
import os
import random
import csv
import json
from datetime import datetime, timezone, timedelta
from time import perf_counter
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results_dst256_seed42"
BATCH_SIZE = 256
TEST_INFERENCE_BATCH_SIZE = 512
SEED = 42
EPOCHS = 60
THREADS = str(min(8, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1))
os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = THREADS
MODES = ("bidirectional", "oneway")


def experiment(mode):
    started = datetime.now(timezone.utc)
    clock = perf_counter()
    import numpy as np
    import torch
    import analyze
    import audit
    import report
    import training as run

    folder = RESULTS / mode
    data = ROOT / "data"
    if run.digest(data / "miRAW_Train_Validation.txt") != "56a0827a5dac5124237c156d0f6a0b04024b396e8f873f92eb8fade7a63d3ea8":
        raise ValueError("Unexpected training data")
    for index in range(10):
        if not (data / f"miRAW_Test{index}.txt").is_file():
            raise FileNotFoundError(f"Missing test set {index}")
    folder.mkdir(parents=True, exist_ok=True)
    timing_path = folder / "timing.json"
    previous = json.loads(timing_path.read_text()) if timing_path.exists() else {}
    timing = {"direction": mode, "started_utc": started.isoformat(), "status": "running"}

    def save_time():
        temporary = timing_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(timing,indent=2))
        temporary.replace(timing_path)

    def timed(stage, function, *arguments):
        timing["status"] = stage
        save_time()
        before = perf_counter()
        try:
            function(*arguments)
        except BaseException:
            timing["status"] = "interrupted: " + stage
            save_time()
            raise
        timing[stage+"_seconds"] = round(perf_counter()-before,3)
        save_time()

    if (folder/"dst"/"trained").exists():
        saved = json.loads((folder/"dst"/"config.json").read_text())
        if saved.get("test_inference_batch_size") != TEST_INFERENCE_BATCH_SIZE:
            raise ValueError(f"Different test batch size in {folder}; use a fresh results directory")
    if previous.get("status") == "complete" and (folder/"report"/"BiTransAct_DST_results.docx").exists():
        print(f"{mode} already complete; retaining original timing.",flush=True)
        return
    timing["reused_training"] = (folder/"dst"/"trained").exists()
    timing["reused_predictions"] = (folder/"dst"/"predictions.csv").exists()
    for stage in ("training","predictions"):
        if timing["reused_"+stage]:
            timing[stage+"_seconds"] = previous.get(stage+"_seconds")
    args = argparse.Namespace(stage="train", arm="dst", data=data, out=folder/"dst",
                              epochs=EPOCHS, patience=0, seed=SEED, batch=BATCH_SIZE, device="cpu",
                              test_inference_batch_size=TEST_INFERENCE_BATCH_SIZE,
                              direction=mode, threads=THREADS)
    print(f"DST {mode} | CPU | seed {SEED} | train/val batch {BATCH_SIZE} | "
          f"test batch {TEST_INFERENCE_BATCH_SIZE} | {EPOCHS} epochs", flush=True)
    if not (args.out/"trained").exists():
        if args.out.exists():
            raise RuntimeError(f"Incomplete training in {args.out}; archive this directory before restarting")
        audit.audit(data,folder/"audit")
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        timed("training",run.train,args)
    config = json.loads((args.out/"config.json").read_text())
    for key in ("direction","seed","epochs","batch","patience","device","arm"):
        if config[key] != getattr(args,key):
            raise ValueError(f"Unexpected {key} in {args.out}")
    if not (args.out/"predictions.csv").exists():
        timed("predictions",run.predict,args)
    hashes = json.loads((args.out/"test_hashes.json").read_text())
    if hashes != {f"miRAW_Test{index}.txt":run.digest(data/f"miRAW_Test{index}.txt") for index in range(10)}:
        raise ValueError("Test data changed")
    timed("analysis",analyze.analyze,args.out,folder/"comparison")
    timed("report",report.build,folder,data)
    path = folder/"report"/"BiTransAct_DST_results.docx"
    document = report.Document(path)
    document.paragraphs[0].text = f"DST | {mode} | Train/val batch {BATCH_SIZE} | Test batch {TEST_INFERENCE_BATCH_SIZE}"
    document.paragraphs[1].text = "Seed 42 | 60 epochs | CPU | Selected by minimum validation NLL"
    document.save(path)
    timing.update(status="complete",finished_utc=datetime.now(timezone.utc).isoformat(),
                  elapsed_seconds=round(perf_counter()-clock,3))
    timing["elapsed_hms"] = str(timedelta(seconds=round(timing["elapsed_seconds"])))
    save_time()
    print(f"Finished {mode} | elapsed {timing['elapsed_hms']}",flush=True)


def compare():
    import pandas as pd
    frames = []
    fingerprints = []
    for mode in MODES:
        folder = RESULTS / mode / "dst"
        config = json.loads((folder / "config.json").read_text())
        if (config["batch"], config.get("test_inference_batch_size"), config["seed"],
            config["epochs"], config["direction"]) != (BATCH_SIZE, TEST_INFERENCE_BATCH_SIZE, SEED, EPOCHS, mode):
            raise ValueError(f"Protocol mismatch: {mode}")
        fingerprints.append((config["train_file_sha256"], json.loads((folder / "test_hashes.json").read_text())))
        frame = pd.read_csv(RESULTS/mode/"comparison"/"metrics.csv",dtype={"subset":str})
        frames.append(frame.set_index(["level","subset","rule","score"],verify_integrity=True).sort_index())
    both, single = frames
    if fingerprints[0] != fingerprints[1] or not both["n"].equals(single["n"]):
        raise ValueError("Mismatched evaluation groups")
    columns = ["accuracy","precision","recall","specificity","f1","npv","ap","roc_auc",
               "brier","nll","ece","error_auc","aurc"]
    paired = pd.concat({"bidirectional":both[columns],"oneway":single[columns],
                        "oneway_minus_bidirectional":single[columns]-both[columns]},axis=1)
    paired.columns = ["_".join(parts) for parts in paired.columns]
    paired.to_csv(RESULTS/"paired_by_set.csv")
    paired.loc["gene"].groupby(level=["rule","score"]).mean().to_csv(RESULTS/"paired_gene_means.csv")
    paths = [RESULTS/mode/"timing.json" for mode in MODES]
    if all(path.exists() for path in paths):
        rows = [json.loads(path.read_text()) for path in paths]
        with (RESULTS/"timing_summary.csv").open("w",newline="") as handle:
            writer = csv.DictWriter(handle,fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
            writer.writeheader()
            writer.writerows(rows)
    print("Complete:",RESULTS/"paired_gene_means.csv",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",nargs="?",choices=(*MODES,"both","compare"),default="both")
    mode = parser.parse_args().mode
    if mode=="both":
        for direction in MODES:
            subprocess.run([sys.executable,"-u",str(Path(__file__).resolve()),direction],check=True)
        compare()
    elif mode=="compare":
        compare()
    else:
        experiment(mode)
