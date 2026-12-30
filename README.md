# BiTransAct

**A Bidirectional Cross-Attention Transformer with Evidential Uncertainty Estimation for MicroRNA–mRNA Target Prediction**

BiTransAct encodes miRNA and candidate mRNA sites separately, applies cross-attention in both directions and classifies their fused representations. The DST direction experiment compares bidirectional and one-way cross-attention with an evidential head. Gene-level evaluation aggregates predictions across sliding windows.

## Repository layout

```text
src/                         Baseline implementation and shared utilities
data/site_level/             Training and validation pairs
data/gene_level_test_sets/   Ten gene-level test sets
checkpoints/
  best_model.pth             Released 16-layer baseline
  depth/                     8-, 12- and 20-layer checkpoints
  architecture_ablation/    Best checkpoints for six architecture arms
  dst_directions/           Bidirectional and one-way DST checkpoints
  repeated_runs_4seeds/     Best checkpoint for each of four training seeds
  revision/                 Original and selected fine-tuned checkpoints
  manifest.json             Checkpoint sizes and SHA-256 digests
experiments/
  architecture_ablation/     Controlled architecture comparisons
  dst_directions/            DST attention-direction comparison
  revision/                  Analysis and fine-tuning scripts
  depth_*/                   Encoder-depth experiments
results/                     Selected experiment summaries and paired metrics
scripts/                    Evaluation and experiment preparation
```

## Installation and evaluation

Use Python 3.10 or later in a virtual environment.

```bash
git clone https://github.com/MrGolzadeh/BiTransAct.git
cd BiTransAct
python -m pip install -r requirements.txt
python scripts/evaluate.py
```

The evaluation runs on CPU and scans all ten test sets. Use `--checkpoint PATH` to select another compatible 16-layer baseline checkpoint. Local Smith–Waterman alignment can make evaluation slow.

## Four-seed repeated runs

The experiment in `experiments/repeated_runs_4seeds/` trains BiTransAct with seeds 42, 2029, 2030 and 3407. It uses 60 epochs, batch size 256 and the shared benchmark splits.

Install the dependencies from `requirements.txt`. From the repository root, prepare the input directory and run the script in PowerShell:

```powershell
New-Item -ItemType Directory -Force experiments/repeated_runs_4seeds/Data | Out-Null
Copy-Item data/site_level/miRAW_Train_Validation.txt experiments/repeated_runs_4seeds/Data/
Copy-Item data/gene_level_test_sets/miRAW_Test*.txt experiments/repeated_runs_4seeds/Data/
Set-Location experiments/repeated_runs_4seeds
python repeated_bitransact_seed_runs.py
```

The four runs measure variation across training seeds on fixed splits. The ten test sets share identifiers.

The script writes outputs to `r1_comment4_repeated_runs_4seeds/` in the working directory. The selected weights are provided under `checkpoints/repeated_runs_4seeds/seed_<seed>.pth`. Generated reports are not included.

## Experiments

Install the additional dependencies and prepare the working directories used by the experiment scripts.

```bash
python -m pip install -r requirements-experiments.txt
python scripts/prepare_experiments.py
python experiments/architecture_ablation/preflight.py
python experiments/architecture_ablation/run.py --device auto
python experiments/dst_directions/dst_batch256.py both
```

Preparation copies shared data into the legacy working directories without overwriting existing files. Experiment scripts may write checkpoints and reports to their own output folders. Consult each experiment README before running. Revision scripts may require additional outputs from earlier revision steps and ViennaRNA. Depth-specific scripts require the matching architecture and checkpoint. Training can take substantial time.

The checkpoint collection includes selected best weights. Intermediate epoch snapshots, optimizer states, temporary feature caches and environment directories are excluded. The experiment scripts retain their original module names where imports depend on them.

## Data

The public Mimosa benchmark is used as released. Please cite the original benchmark and follow its terms of use. Training and validation pairs are in `miRAW_Train_Validation.txt`. The ten gene-level test sets each contain 548 positive and 548 negative pairs. Negative pairs are shared across sets, so the sets are not independent replications.

## Results

**BiTransAct, gene level** (mean ± SD over the ten test sets; benchmark results of the other methods are those reported in the Mimosa study):

| Model | Accuracy | Precision† | Recall | Specificity | F1 | NPV |
|---|---|---|---|---|---|---|
| deepTarget | 0.65 | 0.83 | 0.34 | 0.93 | 0.49 | 0.60 |
| miRAW | 0.70 | 0.67 | 0.79 | 0.61 | 0.72 | 0.74 |
| TargetNet | 0.72 | 0.65 | 0.94 | 0.50 | 0.77 | 0.89 |
| Mimosa | 0.75 | 0.67 | 0.92 | 0.58 | 0.79 | 0.89 |
| **BiTransAct** | 0.7528 ± 0.0059 | 0.6731 ± 0.0047 | 0.9382 ± 0.0118 | 0.5675 ± 0.0000 | 0.7914 ± 0.0060 | 0.9020 ± 0.0169 |

Compared with Mimosa, recall and NPV are higher by 0.0088 and 0.0100, accuracy and F1 are essentially unchanged, and specificity is lower. None of these differences is statistically significant (paired t-test over ten test sets: recall *p* = 0.236, NPV *p* = 0.318), so they should be read as descriptive differences. Precision definitions for the benchmark methods could not be verified as equivalent, so precision was excluded from paired inference. The specificity has no spread because the negative pairs are identical in every test set. The ten sets share identifiers and should not be treated as independent biological replications.

**Effect of encoder depth** (BiTransAct, mean over the ten test sets; this is Table S1, Additional file 1 of the paper). "Best epoch" is the epoch of minimum validation loss.

| Depth | Best epoch | Accuracy | Recall | Specificity | F1 |
|---|---:|---:|---:|---:|---:|
| 8 layers | 22 | 0.748 | 0.920 | 0.577 | 0.785 |
| 12 layers | 8 | 0.6890 | 0.9400 | 0.4380 | 0.7514 |
| **16 layers** | 24 | 0.75283 | 0.93814 | 0.56752 | 0.79144 |
| 20 layers | 44 | 0.7330 | 0.9588 | 0.5073 | 0.7822 |
| 26 layers | 57 | 0.692 | 0.945 | 0.438 | 0.754 |

The 16-layer model had the highest accuracy and F1 among these depths. The 20-layer model had the highest recall. Each checkpoint was selected by minimum validation loss within its depth. The depth comparison is exploratory because test results were examined across depths.

† Precision is computed with scikit-learn's `average_precision_score` on the hard class predictions, as in the evaluation code of this repository. It is not identical to TP / (TP + FP).

## Limitations
- The published baseline comparison does not isolate bidirectionality. Additional controlled experiments are provided under experiments/architecture_ablation and experiments/dst_directions; their scope and limitations are documented separately.
- The DST direction comparison uses a single training seed and overlapping test sets.
- The benchmark covers experimentally supported human interactions only; other species are untested.
- The model uses linear sequence and local-alignment pairing signals; it does not use tertiary structure, protein cofactors or tissue-specific expression.
- Annotation noise and class imbalance in the source databases may influence the metrics.

## Citation

If you use this code, please cite the paper (details will be updated after publication):

```bibtex
@unpublished{babagolzadeh2026bitransact,
  title  = {BiTransAct: A Bidirectional Cross-Attention Transformer with Evidential Uncertainty Estimation for MicroRNA--mRNA Target Prediction},
  author = {Babagolzadeh, Saeed and Mirzarezaee, Mitra and Sadeghi, Mehdi},
  note   = {Submitted to BMC Research Notes},
  year   = {2026}
}
```

## References

1. Bi Y, Li F, Wang C, *et al.* Advancing microRNA target site prediction with transformer and base-pairing patterns (Mimosa). *Nucleic Acids Res.* 2024;52(19):11455–11465. doi:10.1093/nar/gkae782
2. Pla A, Zhong X, Rayner S. miRAW: A deep learning-based approach to predict microRNA targets by analyzing whole microRNA transcripts. *PLoS Comput Biol.* 2018;14(7):e1006185. doi:10.1371/journal.pcbi.1006185
3. Min S, Lee B, Yoon S. TargetNet: functional microRNA target prediction with deep neural networks. *Bioinformatics.* 2022;38(3):671–677. doi:10.1093/bioinformatics/btab733
4. Lee B, Baek J, Park S, Yoon S. deepTarget: End-to-end learning framework for microRNA target prediction using deep recurrent neural networks. *ACM-BCB* 2016:434–442. doi:10.1145/2975167.2975212
5. Sensoy M, Kaplan L, Kandemir M. Evidential deep learning to quantify classification uncertainty. *NeurIPS* 2018;31.
6. Vaswani A, *et al.* Attention is all you need. *NeurIPS* 2017;30:5998–6008.

## Acknowledgements

Computational resources were provided by the Institute for Research in Fundamental Sciences (IPM). We thank Hamed Jamshidi Moghadam for technical advice on parts of the implementation.

## License

The code is released under the [MIT License](LICENSE). The data files originate from the Mimosa benchmark and remain subject to its terms.

## Contact

Saeed Babagolzadeh: [GitHub @MrGolzadeh](https://github.com/MrGolzadeh) · Corresponding author: Mitra Mirzarezaee (mirzarezaee@iau.ac.ir)
