import random
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    recall_score,
    f1_score,
)

from utils import (
    read_test,
    reverse_seq,
    get_embedding,
    get_interaction_map_for_test,
    get_interaction_map_for_test_short,
    decision_for_whole,
    specificity_score,
    NPV,
)

# ============================================================
# BiTransAct 20-layer: TEST ONLY
# This script does NOT train the model.
# It loads best_model_20layers.pth and evaluates Test0-Test9.
# ============================================================

SEED = 42
BATCH_SIZE = 256  # retained as model configuration metadata
STEP_SIZE = 5
DEVICE = torch.device("cpu")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_model_20layers.pth"
REPORT_PATH = BASE_DIR / "BiTransAct_20Layer_Test_Report.docx"


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Dataset class retained for compatibility with the original implementation.
class myDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        mirna, mrna, label = self.data[index]
        reverse_mrna = reverse_seq(mrna)
        mirna = mirna + "X" * (30 - len(mirna))
        emb_m = get_embedding(reverse_mrna)
        emb_mi = get_embedding(mirna)
        pairing_m, pairing_mi = get_interaction_map(mirna, reverse_mrna)

        return {
            "fea1": torch.tensor(emb_m),
            "fea2": torch.tensor(emb_mi),
            "fea3": torch.tensor(pairing_m),
            "fea4": torch.tensor(pairing_mi),
            "label": torch.tensor(label, dtype=torch.float),
        }


class BiTransformer(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size,
        num_layers,
        num_heads,
        dropout,
        output_size,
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
            hidden_size, num_heads, hidden_size, dropout
        )
        self.encoder_m = nn.TransformerEncoder(
            encoder_layer_m, num_layers
        )

        encoder_layer_mi = nn.TransformerEncoderLayer(
            hidden_size, num_heads, hidden_size, dropout
        )
        self.encoder_mi = nn.TransformerEncoder(
            encoder_layer_mi, num_layers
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

        x = self.fc1(fused)
        x = torch.relu(x)
        x = self.fc2(x)

        return torch.softmax(x, dim=1)


def get_cts(rmrna, stepsize):
    if len(rmrna) >= 40:
        return [
            rmrna[i:i + 40]
            for i in range(0, len(rmrna), stepsize)
            if i + 40 <= len(rmrna)
        ]
    return [rmrna + "X" * (40 - len(rmrna))]


def kmers_predict(kmers, mirna, model):
    mirna = mirna + "X" * (30 - len(mirna))

    fea1, fea2, fea3, fea4 = [], [], [], []

    for kmer in kmers:
        fea1.append(get_embedding(kmer))
        fea2.append(get_embedding(mirna))

        if "X" in kmer:
            p_m, p_mi = get_interaction_map_for_test_short(
                mirna, kmer
            )
        else:
            p_m, p_mi = get_interaction_map_for_test(
                mirna, kmer
            )

        fea3.append(p_m)
        fea4.append(p_mi)

    t1 = torch.tensor(fea1, dtype=torch.long, device=DEVICE)
    t2 = torch.tensor(fea2, dtype=torch.long, device=DEVICE)
    t3 = torch.tensor(fea3, dtype=torch.long, device=DEVICE)
    t4 = torch.tensor(fea4, dtype=torch.long, device=DEVICE)

    with torch.no_grad():
        outputs = model(t1, t2, t3, t4).cpu().numpy().tolist()

    return decision_for_whole(outputs)


def load_best_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"\nModel checkpoint was not found:\n{MODEL_PATH}\n"
            "Place best_model_20layers.pth in the same folder as this script."
        )

    model = BiTransformer(
        input_size=5,
        hidden_size=64,
        num_layers=20,
        num_heads=8,
        dropout=0.1,
        output_size=2,
    )

    # weights_only is supported by current PyTorch versions.
    try:
        checkpoint = torch.load(
            str(MODEL_PATH),
            map_location=DEVICE,
            weights_only=True,
        )
    except TypeError:
        checkpoint = torch.load(
            str(MODEL_PATH),
            map_location=DEVICE,
        )

    model.load_state_dict(checkpoint)
    model.to(DEVICE)
    model.eval()

    print(f"Checkpoint loaded: {MODEL_PATH}")
    return model


def perform_test(pathfile, model):
    test = read_test(str(pathfile))

    y_true = []
    y_pred = []

    print(f"\nTesting: {Path(pathfile).name}")
    print(f"Number of samples: {len(test)}")

    for fasta in test:
        mirna = fasta[0].upper().replace("T", "U")
        mrna = fasta[1].upper().replace("T", "U")

        reverse_mrna = reverse_seq(mrna)
        y_true.append(fasta[2])

        kmers = get_cts(reverse_mrna, STEP_SIZE)

        if not kmers:
            y_pred.append(0)
        else:
            pred = kmers_predict(kmers, mirna, model)
            y_pred.append(pred)

    acc = accuracy_score(y_true, y_pred)

    # Kept consistent with the original code:
    # average_precision_score is AP, not conventional precision.
    ap = average_precision_score(y_true, y_pred)

    recall = recall_score(y_true, y_pred, zero_division=0)
    spec = specificity_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    npv = NPV(y_true, y_pred)

    result = {
        "Dataset": Path(pathfile).stem,
        "Samples": len(test),
        "Accuracy": float(acc),
        "AP": float(ap),
        "Recall": float(recall),
        "Specificity": float(spec),
        "F1-score": float(f1),
        "NPV": float(npv),
    }

    print(
        f"Accuracy: {acc:.4f}, AP: {ap:.4f}, "
        f"Recall: {recall:.4f}, Specificity: {spec:.4f}, "
        f"F1: {f1:.4f}, NPV: {npv:.4f}"
    )

    return result


def create_word_report(test_results):
    try:
        from docx import Document
        from docx.shared import Inches, Pt
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
    except ImportError as exc:
        raise ImportError(
            "python-docx is required to create the Word report.\n"
            "Install it with:\n"
            'python -m pip install python-docx'
        ) from exc

    doc = Document()

    section = doc.sections[0]
    section.top_margin = Inches(0.6)
    section.bottom_margin = Inches(0.6)
    section.left_margin = Inches(0.5)
    section.right_margin = Inches(0.5)

    doc.styles["Normal"].font.name = "Arial"
    doc.styles["Normal"].font.size = Pt(9)

    title = doc.add_heading(
        "BiTransAct 20-Layer Model - Test Report",
        level=0,
    )
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    subtitle = doc.add_paragraph(
        "Test-only evaluation using the previously saved checkpoint"
    )
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_paragraph(
        f"Checkpoint: {MODEL_PATH.name}\n"
        "Architecture: 20 layers | Hidden size: 64 | Heads: 8 | "
        "Dropout: 0.1\n"
        f"Device: CPU | K-mer step size: {STEP_SIZE}\n"
        f"Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )

    doc.add_heading("1. Previous Training and Validation Summary", level=1)
    doc.add_paragraph(
        "These training values are transcribed from the training log "
        "provided by the user. No training was run by this test-only script."
    )

    train_table = doc.add_table(rows=1, cols=3)
    train_table.style = "Table Grid"
    train_table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for cell, value in zip(
        train_table.rows[0].cells,
        ["Metric", "Value", "Description"],
    ):
        cell.text = value

    training_rows = [
        ("Training epochs completed", "60", "Previous run"),
        ("Best epoch", "44", "Minimum validation loss"),
        ("Training loss", "0.3643", "Epoch 44"),
        ("Validation loss", "0.5407", "Best validation loss"),
        ("Accuracy", "0.7662", "Validation, Epoch 44"),
        ("AP", "0.7055", "Original log labels this precision; computed using average_precision_score"),
        ("Recall", "0.7912", "Validation, Epoch 44"),
        ("Specificity", "0.7406", "Validation, Epoch 44"),
        ("F1-score", "0.7740", "Validation, Epoch 44"),
        ("NPV", "0.7755", "Validation, Epoch 44"),
    ]

    for row in training_rows:
        cells = train_table.add_row().cells
        for cell, value in zip(cells, row):
            cell.text = value

    doc.add_heading("2. Test Results", level=1)
    doc.add_paragraph(
        "The saved checkpoint was evaluated on the available test files "
        "miRAW_Test0.txt through miRAW_Test9.txt."
    )

    headers = [
        "Dataset", "Samples", "Accuracy", "AP",
        "Recall", "Specificity", "F1-score", "NPV",
    ]

    test_table = doc.add_table(rows=1, cols=len(headers))
    test_table.style = "Table Grid"
    test_table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for cell, value in zip(test_table.rows[0].cells, headers):
        cell.text = value

    for result in test_results:
        values = [
            result["Dataset"],
            str(result["Samples"]),
            f'{result["Accuracy"]:.4f}',
            f'{result["AP"]:.4f}',
            f'{result["Recall"]:.4f}',
            f'{result["Specificity"]:.4f}',
            f'{result["F1-score"]:.4f}',
            f'{result["NPV"]:.4f}',
        ]
        cells = test_table.add_row().cells
        for cell, value in zip(cells, values):
            cell.text = value

    doc.add_heading("3. Mean Across Available Test Sets", level=1)

    metric_names = [
        "Accuracy", "AP", "Recall",
        "Specificity", "F1-score", "NPV",
    ]

    mean_table = doc.add_table(rows=1, cols=2)
    mean_table.style = "Table Grid"
    mean_table.rows[0].cells[0].text = "Metric"
    mean_table.rows[0].cells[1].text = "Unweighted mean across test sets"

    for metric in metric_names:
        mean_value = np.mean([row[metric] for row in test_results])
        cells = mean_table.add_row().cells
        cells[0].text = metric
        cells[1].text = f"{mean_value:.4f}"

    doc.add_paragraph(
        "Metric note: AP is Average Precision calculated from the binary "
        "predictions in the original implementation. It is not the same "
        "as threshold-based precision. The prediction and metric procedures "
        "were retained for consistency with the supplied code."
    )

    doc.add_paragraph(
        "Checkpoint note: The report identifies Epoch 44 as the best epoch "
        "based on the supplied training log. The script loads the existing "
        "checkpoint file; it does not independently verify which epoch "
        "was saved inside that file."
    )

    # Format table cells.
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                for paragraph in cell.paragraphs:
                    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    for run in paragraph.runs:
                        run.font.name = "Arial"
                        run.font.size = Pt(7.5)

    doc.save(REPORT_PATH)
    print(f"\nWord report saved: {REPORT_PATH}")


def main():
    set_seed()

    print("=" * 65)
    print("BiTransAct 20-Layer - TEST ONLY")
    print("Training is disabled. No optimizer or training loop will run.")
    print("=" * 65)

    model = load_best_model()
    test_results = []

    for i in range(10):
        test_file = BASE_DIR / f"miRAW_Test{i}.txt"

        if not test_file.is_file():
            print(f"\nWARNING: Test file not found; skipped: {test_file.name}")
            continue

        result = perform_test(test_file, model)
        test_results.append(result)

    if not test_results:
        raise RuntimeError(
            "No test datasets were found. Check that miRAW_Test0.txt "
            "through miRAW_Test9.txt are in the script folder."
        )

    create_word_report(test_results)

    print("\n" + "=" * 65)
    print(f"Testing completed. Datasets evaluated: {len(test_results)}")
    print("Training was NOT performed.")
    print(f"Word report: {REPORT_PATH}")
    print("=" * 65)


if __name__ == "__main__":
    main()
