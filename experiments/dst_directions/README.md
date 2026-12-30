# BiTransAct-DST: cross-attention ablation

CPU experiment comparing two directions against one direction. The only entry point is dst_batch256.py. Both runs train from scratch using batch size 256, seed 42 and 60 epochs without early stopping. Test predictions use the checkpoint minimizing validation predictive NLL. The final partial minibatch is retained.

## Setup and use

Use Linux, Python 3.10–3.13 and a CPU build of PyTorch supporting weights_only. Place miRAW_Train_Validation.txt and miRAW_Test0.txt through miRAW_Test9.txt in data/ beside this file. Preserve original line endings. Data and trained weights are not part of the repository.

    python3 -m venv .venv
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python -m pip freeze > environment.txt
    .venv/bin/python -u dst_batch256.py both

Both variants run sequentially in separate processes. The individual modes are bidirectional and oneway. Use compare to rebuild comparisons after both finish. Use a fresh checkout for an independent repeat. Completed runs are skipped. An interrupted training directory must be archived before restarting. Training does not resume from an intermediate epoch.

## Interpretation

Both architectures initialize the same layers in the same order. The one-way model then removes reverse attention, preserves the fusion dimensions with a zero branch, and retains miRNA queries with mRNA keys and values. The hidden width is 64. Removing a direction also reduces the active parameter count.

Training and validation use batches of 256. Test inference processes up to 512 windows per pair per forward pass (40 nucleotides, stride 5). Both batch sizes are recorded in each run's dst/config.json.

Each direction under results_dst256_seed42/ has its own timing.json, checkpoint, validation history, predictions, Word report, plots and CSV tables for mean, max and top-three aggregation. Times are elapsed seconds; training includes feature preparation and validation. The combined timing_summary.csv covers both processes. paired_by_set.csv and paired_gene_means.csv report one-way minus bidirectional differences. Repeated test pairs and a single seed limit statistical interpretation.
