"""Build the reviewer report after analyze.py; never update model weights."""
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt
from docx.oxml import OxmlElement
from sklearn.metrics import average_precision_score, precision_recall_curve

from analyze import metrics, auc


ARMS = ("dst",)
METRICS = ["accuracy", "precision", "recall", "specificity", "npv", "f1", "ap", "roc_auc"]


def train_scores(results, data):
    import torch
    from training import digest, network, validation
    from utils import records, site_dataset
    site_file = data / "miRAW_Train_Validation.txt"
    signature = digest(site_file)
    rows = [row for row in records(site_file, True) if row["split"] == "train"]
    dataset = site_dataset(rows)
    labels = np.array([row["label"] for row in rows])
    scores = []
    for arm in ARMS:
        root = results / arm
        config = json.loads((root / "config.json").read_text())
        if config["train_file_sha256"] != signature:
            raise ValueError("Training data changed")
        checkpoint = torch.load(root / "best.pt", map_location="cpu", weights_only=True)
        if checkpoint["arm"] != arm or checkpoint["epoch"] != int((root/"trained").read_text()):
            raise ValueError("Mismatched checkpoint")
        model = network(config["direction"])
        model.load_state_dict(checkpoint["weights"])
        print(f"Scoring training sites: {arm}, epoch {checkpoint['epoch']}", flush=True)
        args = SimpleNamespace(arm=arm, device="cpu", seed=config["seed"], batch=config["batch"])
        _, prob, _ = validation(model, dataset, args)
        scores.append(dict(arm=arm, **metrics(labels, prob), ap=average_precision_score(labels, prob),
                           roc_auc=auc(labels, prob)))
    return pd.DataFrame(scores)


def table(doc, frame):
    tab = doc.add_table(rows=0, cols=len(frame.columns))
    tab.style = "Light Shading Accent 1"
    tab.autofit = False
    for col in tab.columns:
        col.width = Inches(6.5 / len(frame.columns))
    for idx, values in enumerate([frame.columns, *frame.itertuples(index=False, name=None)]):
        row = tab.add_row()
        if not idx:
            row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        for cell, value in zip(row.cells, values):
            cell.width = Inches(6.5 / len(frame.columns))
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_after = Pt(2)
            label = "NA" if pd.isna(value) else f"{value:.3f}" if isinstance(value, (float,np.floating)) else str(value)
            run = paragraph.add_run(label)
            run.bold = idx == 0
            run.font.size = Pt(9)


def build(results, data):
    comparison = results/"comparison"
    out = results/"report"
    figs = out/"figures"
    figs.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(comparison/"metrics.csv")
    data_rows = raw[raw.arm.isin(ARMS) & raw.score.eq("margin")]
    gene = data_rows.query("level=='gene' and rule=='mean'")
    if any(set(gene.loc[gene.arm==arm,"subset"].astype(str)) != set(map(str, range(10))) for arm in ARMS):
        raise ValueError("Expected ten complete gene test sets for DST")
    site = data_rows.query("level=='site'")
    train = train_scores(results, data)
    train.to_csv(out/"train_metrics.csv",index=False)
    doc = Document()
    section = doc.sections[0]
    section.page_height, section.page_width = Inches(11), Inches(8.5)
    section.top_margin = section.bottom_margin = section.left_margin = section.right_margin = Inches(1)
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(11)
    section.footer.paragraphs[0].text = "BiTransAct-DST   /   Uncertainty evaluation"
    doc.add_heading("BiTransAct-DST", 0)
    doc.add_paragraph("Site-level training and validation • Gene-level evaluation across ten matched sets")
    history = {arm:pd.read_csv(results/arm/"history.csv") for arm in ARMS}
    doc.add_heading("Training and checkpoint selection",1)
    checkpoint_rows = []
    for arm, frame in history.items():
        chosen = int((results/arm/"trained").read_text())
        best = frame[frame.epoch==chosen].iloc[0]
        checkpoint_rows.append([arm,len(frame),chosen,best.train_objective,best.val_predictive_nll])
    table(doc,pd.DataFrame(checkpoint_rows,columns=["Model","Epochs run","Best epoch","Train objective","Val NLL"]))
    doc.add_paragraph("Checkpoint selected by minimum validation predictive NLL. The training objective and validation predictive NLL measure different quantities.")
    site_table = pd.concat([train.assign(split="Train"),site.assign(split="Validation")],ignore_index=True)
    for title, cols in [("Classification at p > 0.5",["n","accuracy","precision","recall","specificity"]),
                        ("Ranking and predictive values",["ap","roc_auc","f1","npv"])]:
        doc.add_heading(title,2)
        table(doc,site_table[["split","arm",*cols]])
    doc.add_paragraph("Train metrics are in-sample scores at the selected checkpoint; validation also informed selection. AP uses continuous positive-class scores.")

    for arm in ARMS:
        doc.add_page_break()
        doc.add_heading(f"Gene test sets: {arm.upper()}",1)
        doc.add_paragraph("Each row is one matched test set. Mean pooling, p > 0.5. The final two rows summarize sets with equal weight; SD is the sample standard deviation.")
        per_set = gene[gene.arm==arm].set_index("subset").sort_index()
        for cols in [["accuracy","precision","recall","specificity","f1","npv","ap","roc_auc"]]:
            frame = per_set[cols].copy()
            frame.loc["Mean"] = per_set[cols].mean()
            frame.loc["SD"] = per_set[cols].std()
            table(doc,frame.reset_index())
            doc.add_paragraph()
    doc.add_page_break()
    doc.add_heading("Validation metrics at every training epoch",1)
    doc.add_paragraph("Classification metrics use validation sites; train loss is the optimization objective. Val loss is predictive NLL. Best is the epoch with the lowest validation loss so far.")
    history_frame = history["dst"]
    epoch_columns = ["epoch","accuracy","precision","recall","specificity","f1","npv","ap","roc_auc","train_objective","val_predictive_nll","best_epoch"]
    if set(epoch_columns).issubset(history_frame):
        display = history_frame[epoch_columns].copy()
        display.columns = ["Ep","Acc","Prec","Rec","Spec","F1","NPV","AP","AUC","Train loss","Val loss","Best"]
        table(doc,display)
    else:
        doc.add_paragraph("Per-epoch classification scores were not recorded in this legacy run.")
    doc.add_page_break()
    doc.add_heading("Added value of uncertainty",1)
    pairs = pd.read_csv(comparison/"paired.csv")
    pairs = pairs[pairs.rule.eq("mean") & pairs.metric.isin(["aurc","error_auc","brier","ece","ap"])]
    table(doc,pairs[["reference","metric","n_sets","difference","ci_low","ci_high","p_sign_flip_unadjusted"]].rename(columns={"p_sign_flip_unadjusted":"p (raw)"}))
    doc.add_paragraph("Differences compare ignorance with the probability margin of the same DST checkpoint. Lower AURC and higher error-detection AUROC are favorable. These comparisons do not establish superiority over a separately trained model. Intervals are nominal 95% paired intervals; overlapping test sets limit inference.")
    uncertainties = raw.query("level=='gene' and rule=='mean' and arm=='dst'")
    table(doc,uncertainties.groupby(["arm","score"])[["aurc","error_auc","score_right","score_wrong"]].mean().reset_index())
    doc.add_paragraph("Scores are averaged across sets; undefined entries are omitted. A smaller ignorance value alone does not establish better screening.")

    def save(fig, filename, title, caption):
        fig.tight_layout()
        path = figs/(filename+".png")
        fig.savefig(path,dpi=300,bbox_inches="tight")
        plt.close(fig)
        doc.add_page_break()
        doc.add_heading(title,1)
        doc.add_picture(str(path),width=Inches(6.35))
        doc.add_paragraph(caption)

    fig, axes = plt.subplots(1,2,figsize=(9,4))
    for arm, frame in history.items():
        for axis, col in zip(axes,["train_objective","val_predictive_nll"]):
            axis.plot(frame.epoch,frame[col],label=arm)
            axis.set_xlabel("Epoch")
        selected = frame[frame.epoch==int((results/arm/"trained").read_text())].iloc[0]
        axes[1].scatter(selected.epoch,selected.val_predictive_nll,color=axes[1].lines[-1].get_color())
    axes[0].set_ylabel("Training objective")
    axes[1].set_ylabel("Validation NLL")
    axes[0].legend()
    save(fig,"01_training","Learning curves","Dots indicate the checkpoints used for all final scores.")
    fig, axes = plt.subplots(1,1,figsize=(7,4),squeeze=False); axes = axes.ravel()
    for ax, arm in zip(axes,ARMS):
        pred = pd.read_csv(results/arm/"predictions.csv")
        for subset, frame in pred.query("level=='gene' and rule=='mean'").groupby("set"):
            prec, rec, _ = precision_recall_curve(frame.label,frame.p)
            ax.step(rec,prec,where="post",alpha=.65,label=str(subset))
        ax.set(title=arm,xlabel="Recall",xlim=(0,1),ylim=(0,1.02))
    axes[0].set_ylabel("Precision")
    axes[0].legend(title="Set",fontsize=7,ncol=2)
    save(fig,"02_precision_recall","Precision–recall curves","Each curve uses continuous gene scores from one test set; AP for each curve appears in the test tables.")
    reliability = pd.read_csv(comparison/"reliability.csv").query("level=='gene' and rule=='mean'")
    fig, axes = plt.subplots(1,1,figsize=(7,4),squeeze=False); axes = axes.ravel()
    for ax, arm in zip(axes,ARMS):
        for _, group in reliability[reliability.arm==arm].groupby("subset"):
            ax.plot(group.forecast,group.observed,".-",alpha=.5)
        ax.plot([0,1],[0,1],"k--")
        ax.set(xlabel="Mean forecast probability",title=arm,xlim=(0,1),ylim=(0,1))
    axes[0].set_ylabel("Observed positive fraction")
    save(fig,"03_calibration","Calibration by test set","The dashed line denotes ideal calibration. Only occupied bins are drawn. Bin counts are available in reliability.csv.")
    coverage = pd.read_csv(comparison/"coverage.csv").query("level=='gene' and rule=='mean' and arm=='dst'")
    fig, ax = plt.subplots(figsize=(7,4))
    for (arm,score), frame in coverage.groupby(["arm","score"]):
        curve = frame.groupby("target")[["coverage","risk"]].mean()
        ax.plot(curve.coverage,curve.risk,"o-",label=f"{arm}: {score}")
    ax.set(xlabel="Retained fraction",ylabel="Error rate among retained pairs")
    ax.legend()
    save(fig,"04_selective","Risk versus coverage","Means across ten sets at prespecified coverage targets. Lower error at equal coverage indicates better selection.")
    fig, axes = plt.subplots(1,1,figsize=(7,4),squeeze=False); axes = axes.ravel()
    for ax, arm in zip(axes,ARMS):
        pooled = data_rows.query("level=='gene' and arm==@arm").groupby("rule")[["recall","specificity","ap"]].mean()
        pooled.plot.bar(ax=ax,rot=0,ylim=(0,1.05))
        ax.set(title=arm,xlabel="Window aggregation")
    axes[0].set_ylabel("Mean across sets")
    save(fig,"05_aggregation","Window aggregation trade-offs","Recall and specificity use p > 0.5; AP summarizes ranking across thresholds.")
    doc.save(out/"BiTransAct_DST_results.docx")
    print(f"Report saved in {out}",flush=True)
