# BiTransAct — controlled architecture comparison

Run on an allocated IPM compute node with Python 3.10+, PyTorch 2.6+ (CPU or a CUDA build compatible with the node), NumPy and scikit-learn. No pretrained weights or network access are required after installing dependencies. Data and the original model implementation are bundled.

From this directory:

    python preflight.py
    python -u run.py --device auto

The second command performs six separate training runs sequentially. On separate allocated devices, run each folder's train.py independently, e.g. python -u 01_one_way/train.py --device cuda. Use --device cpu if needed. Only one process per arm and output directory. Reuse the same command to resume at the last completed epoch. Keep the runs directory on persistent storage.

| Folder | Question |
|---|---|
| 00_full | Reference: original 16-layer dual encoders and both cross-attention directions. |
| 01_one_way | Keep miRNA queries over mRNA keys/values only. Pool the mRNA encoder directly for the second vector so the fusion width remains fixed. |
| 02_no_cross | Remove both cross-attention directions; concatenate the two mean-pooled encoder outputs and use the shared nonlinear classifier. |
| 03_independent | Encode each strand separately, classify each pooled representation separately, average the two logits, then apply softmax. No joint nonlinear classifier. Both strands retain their original pairing annotations. |
| 04_shallow | Two instead of sixteen transformer layers per branch; bidirectional cross-attention retained. |
| 05_logistic | Classical multinomial logistic regression on flattened position-specific one-hot nucleotides and pairing states, using 60 full mini-batch passes. No transformer or learned embeddings. |

All six start from scratch, seed 42, same train/validation split and epoch-level batch order, 60 epochs, batch size 256, Adam, lr 0.0001, weight decay 0.00001. The paired inputs and padding are unchanged. The neural runs intentionally retain the published implementation's softmax followed by CrossEntropyLoss (not equivalent to cross-entropy on raw logits); the classical model uses the standard logistic objective on logits. Compare performance, not absolute loss values across the two objectives. Select minimum validation loss within each arm; evaluate only this checkpoint on ten matched gene-level sets. Use maximum positive-class probability across 40-nt windows with stride 5, and a strict >0.5 decision threshold.

For each arm runs/<arm>/report.json separates site-validation metrics from individual test sets and gene-level means; miRAW_Test*.csv retain paired predictions. Interpret AP alongside recall, specificity and F1. Do not interpret overlapping benchmark sets as independent replications. The single matched seed controls the comparison but does not measure variation across training seeds. Parameter counts may differ across arms. No statement about the DST component follows from these runs.
