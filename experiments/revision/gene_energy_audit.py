"""Locked comparison: no fitting, selection or threshold tuning on gene tests."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
from collections import defaultdict
import joblib
import numpy as np
import RNA
import torch
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score
from torch.utils.data import DataLoader

base = Path(__file__).resolve().parent
out = base / 'gene_energy_audit01'
out.mkdir(exist_ok=True)
data = base / 'Data'
dev = data / 'miRAW_Train_Validation.txt'
source, = base.glob('*BiTransAct_Model.py')
spec = importlib.util.spec_from_file_location('original', source)
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
checkpoint = base / 'best_model.pth'
torch.set_num_threads(8)
model = original.BiTransformer(5, 64, 16, 8, .1, 2)
model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
model.eval()
blocks = []
model.fc1.register_forward_pre_hook(lambda mod, inputs: blocks.append(inputs[0].detach().numpy().copy()))
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter='\t'))
def energy(first, second):
    value = RNA.duplexfold(first,second).energy
    if not np.isfinite(value) or abs(value)>1000:
        raise ValueError(('undefined duplex energy',first,second,value))
    return value
def array(hidden, values=None):
    return np.column_stack([hidden, np.empty((len(hidden),0)) if values is None else values])

tests = [data / f'miRAW_Test{number}.txt' for number in range(10)]
manifest = {path.name:digest(path) for path in [dev,checkpoint,source,base/'utils.py',Path(__file__),*tests]}
previous = json.loads((base/'revision_r1_energy01/report.json').read_text())
assert manifest[dev.name]==previous['dataset_sha256'] and manifest[checkpoint.name]==previous['checkpoint_sha256']
manifest.update(torch=torch.__version__, vienna=RNA.__version__,temp=RNA.cvar.temperature)
manifest_file=out/'manifest.json'
if manifest_file.exists():
    assert json.loads(manifest_file.read_text())==manifest
else:
    manifest_file.write_text(json.dumps(manifest,indent=2))
def fitted():
    stored=out/'verified_heads.joblib'
    if stored.exists():
        return joblib.load(stored)
    heads=[]
    for split, rows in zip(('train','val'),original.read_data(dev)):
        blocks.clear()
        for batch in DataLoader(original.myDataset(rows),batch_size=128,shuffle=False):
            model(*(batch[f'fea{index}'] for index in range(1,5)))
        hidden=np.concatenate(blocks)
        values=np.array([energy(mi,target) for mi,target,label in rows])
        for index, features in enumerate((array(hidden),array(hidden,values))):
            if split=='train':
                head=make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,C=1.0))
                heads.append(head.fit(features,[label[1] for mi,target,label in rows]))
            else:
                with (base/'revision_r1_energy01/paired_validation.csv').open() as stream:
                    ref=list(csv.DictReader(stream))
                assert all((r['miRNA'],r['mRNA_site'],int(r['label']))==(mi,target,label[1]) for r,(mi,target,label) in zip(ref,rows,strict=True))
                np.testing.assert_allclose(heads[index].predict_proba(features)[:,1],[float(r[('frozen_only','plus_energy')[index]]) for r in ref],atol=1e-6,rtol=0)
    joblib.dump(heads,stored)
    print('All 4329 validation scores reproduced for each head.',flush=True)
    return heads

def predict(mi,target,heads):
    windows=original.get_cts(original.reverse_seq(target),5)
    mirna=mi.ljust(30,'X')
    best=np.zeros(3)
    for offset in range(0,len(windows),128):
        chunk=windows[offset:offset+128]
        inputs=[[],[],[],[]]; values=[]
        for window in chunk:
            pairing=(original.get_interaction_map_for_test_short if 'X' in window else original.get_interaction_map_for_test)(mirna,window)
            for column,vector in zip(inputs,[original.get_embedding(window),original.get_embedding(mirna),*pairing]):
                column.append(vector)
            values.append(energy(mi,window.rstrip('X')[::-1]))
        blocks.clear()
        native=model(*(torch.tensor(column,dtype=torch.long) for column in inputs))[:,1].numpy()
        hidden=blocks.pop()
        scores=[native.max(),heads[0].predict_proba(array(hidden))[:,1].max(),heads[1].predict_proba(array(hidden,values))[:,1].max()]
        best=np.maximum(best,scores)
    return [len(windows),*best]

def summary(rows):
    result={}
    truth=np.array([int(row['label']) for row in rows])
    for name in ('original','baseline','energy'):
        scores=np.array([float(row[name]) for row in rows]); pred=scores>.5
        tn,fp,fn,tp=map(int,confusion_matrix(truth,pred,labels=[0,1]).ravel())
        result[name]=dict(n=len(rows),positive=int(truth.sum()),tp=tp,tn=tn,fp=fp,fn=fn,AP=average_precision_score(truth,scores),recall=tp/(tp+fn),specificity=tn/(tn+fp),F1=f1_score(truth,pred),precision=precision_score(truth,pred,zero_division=0),accuracy=(tp+tn)/len(rows),NPV=tn/(tn+fn) if tn+fn else None)
    return result

def run():
    heads=fitted()
    key=lambda row:(row['mirna_id'],row['mrna_id'])
    development={key(row) for row in read(dev)}
    folds=[read(path) for path in tests]; pairs={}
    for fold in folds:
        for row in fold:
            value=(row['mirna_seq'].upper().replace('T','U'),row['mrna_seq'].upper().replace('T','U'),int(row['label']))
            assert pairs.setdefault(key(row),value)==value
    csvfile=out/'pair_scores.csv'
    saved={}
    if csvfile.exists():
        with csvfile.open() as stream:
            saved={key(row):row for row in csv.DictReader(stream)}
    with csvfile.open('a',newline='') as stream:
        fields=['mirna_id','mrna_id','label','seen_in_development','windows','original','baseline','energy']
        writer=csv.DictWriter(stream,fieldnames=fields)
        if not stream.tell():writer.writeheader()
        for ident,(mi,target,label) in pairs.items():
            if ident in saved:continue
            values=predict(mi,target,heads)
            row=dict(zip(fields,[*ident,label,int(ident in development),*values]))
            writer.writerow(row);stream.flush();saved[ident]=row
            if len(saved)%50==0 or len(saved)==1: print('Pairs saved:',len(saved),'/',len(pairs),flush=True)
    assert saved.keys()==pairs.keys()
    reports={path.stem:summary([saved[key(row)] for row in fold]) for path,fold in zip(tests,folds)}
    reports['macro_mean_10']={name:{metric:float(np.mean([reports[path.stem][name][metric] for path in tests])) for metric in ('AP','recall','specificity','F1','precision','accuracy')} for name in ('original','baseline','energy')}
    reports['unique_unseen_pairs']=summary([row for ident,row in saved.items() if ident not in development])
    (out/'report.json').write_text(json.dumps(reports,indent=2))
    print('Completed; full metrics in report.json',flush=True)
if __name__=='__main__':
    with torch.inference_mode():run()
