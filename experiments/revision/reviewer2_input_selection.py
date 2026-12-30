"""Reviewer 1, comment 2: input-channel masking with a training-only RF ranking."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader

base = Path(__file__).resolve().parent
out = base / "r1_comment2_input_selection"
out.mkdir(exist_ok=False)
spec = importlib.util.spec_from_file_location("original", next(base.glob("*BiTransAct_Model.py")))
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
torch.set_num_threads(8)
model = original.BiTransformer(5,64,16,8,.1,2)
checkpoint = base / "best_model.pth"
dataset = base / "Data/miRAW_Train_Validation.txt"
reference_dir = base / "revision_r1_energy01"
prior = json.loads((reference_dir/"report.json").read_text())
for path, key in [(checkpoint,"checkpoint_sha256"),(dataset,"dataset_sha256")]:
    assert hashlib.sha256(path.read_bytes()).hexdigest() == prior[key]
model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
model.eval()
train, validation = original.read_data(dataset)
branches = ("m","mi")
summaries = []
sums = {}
with torch.inference_mode():
    for batch in DataLoader(original.myDataset(train),batch_size=256):
        parts = []
        for branch, seqkey, pairkey in [("m","fea1","fea3"),("mi","fea2","fea4")]:
            seq = batch[seqkey]
            embedded = (getattr(model,"embedding_"+branch)(seq)
                        + getattr(model,"position_encoding_"+branch)[:,:seq.shape[1]]
                        + getattr(model,"interaction_embedding_"+branch)(batch[pairkey]))
            sums[branch] = sums.get(branch,0) + embedded.sum(0,dtype=torch.float64)
            parts.append(embedded.mean(1).numpy())
        summaries.append(np.column_stack(parts))
    means = {branch:(sums[branch]/len(train)).float().unsqueeze(1) for branch in branches}
    forest = RandomForestClassifier(n_estimators=128,min_samples_leaf=5,n_jobs=8,random_state=42)
    forest.fit(np.concatenate(summaries),[row[2][1] for row in train])
    importance = forest.feature_importances_.reshape(2,64)
    retained = np.argsort(-importance,axis=1,kind="stable")[:,:32]
    print("Training-only channel ranking completed",flush=True)
    masks = {branch:torch.tensor(np.isin(np.arange(64),retained[index])) for index,branch in enumerate(branches)}
    def replace(branch):
        def hook(module, inputs):
            return (torch.where(masks[branch],inputs[0],means[branch]),)+inputs[1:]
        return hook
    scores = {}
    for method in ("original","rf32"):
        handles = [getattr(model,"encoder_"+b).register_forward_pre_hook(replace(b)) for b in branches] if method=="rf32" else []
        values = []
        for batch in DataLoader(original.myDataset(validation),batch_size=128):
            values.extend(model(*(batch["fea"+str(index)] for index in range(1,5)))[:,1].tolist())
        scores[method] = values
        for handle in handles:handle.remove()
with (reference_dir/"paired_validation.csv").open() as stream:
    reference = list(csv.DictReader(stream))
assert all((row["miRNA"],row["mRNA_site"],int(row["label"]))==(mi,target,label[1]) for row,(mi,target,label) in zip(reference,validation,strict=True))
np.testing.assert_allclose(scores["original"],[float(row["original_checkpoint"]) for row in reference],atol=1e-6,rtol=0)
truth=np.array([row[2][1] for row in validation])
metrics={}
for method,values in scores.items():
    predicted=np.asarray(values)>.5
    tn,fp,fn,tp=map(int,confusion_matrix(truth,predicted).ravel())
    metrics[method]=dict(AP=average_precision_score(truth,values),F1=f1_score(truth,predicted),recall=tp/(tp+fn),specificity=tn/(tn+fp),tp=tp,fp=fp,tn=tn,fn=fn)
with (out/"validation_predictions.csv").open("w",newline="") as stream:
    writer=csv.writer(stream);writer.writerow(["miRNA","mRNA_site","label",*scores])
    for row,values in zip(validation,zip(truth,*scores.values())):writer.writerow([*row[:2],*values])
(out/"report.json").write_text(json.dumps(dict(train=len(train),validation=len(validation),metrics=metrics,retained_zero_based=dict(zip(branches,retained.tolist()))),indent=2))
print(metrics,flush=True)
