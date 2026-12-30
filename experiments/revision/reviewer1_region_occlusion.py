"""Site-level nucleotide-identity occlusion; no training or checkpoint writes."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
from datetime import datetime
import sys
import numpy as np
import sklearn
from sklearn.metrics import average_precision_score
import torch
from torch.utils.data import DataLoader

base=Path(__file__).resolve().parent
out=base/'r1_comment3_occlusion01'
out.mkdir(exist_ok=False)
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def log(message):
    line=f'{datetime.now().isoformat(timespec="seconds")} | {message}'
    print(line,flush=True)
    with (out/'run.log').open('a',encoding='utf-8') as stream:
        print(line,file=stream)
checkpoint=base/'best_model.pth'
source,=base.glob('*BiTransAct_Model.py')
dataset=base/'Data/miRAW_Train_Validation.txt'
refdir=base/'revision_r1_energy01'
reference=refdir/'paired_validation.csv'
files=[checkpoint,source,base/'utils.py',dataset,reference,Path(__file__)]
before=digest(checkpoint)
prior=json.loads((refdir/'report.json').read_text())
assert before==prior['checkpoint_sha256'] and digest(dataset)==prior['dataset_sha256']
spec=importlib.util.spec_from_file_location('original',source)
original=importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
torch.set_num_threads(8)
manifest=dict(inputs_sha256={p.name:digest(p) for p in files},python=sys.version,torch=torch.__version__,numpy=np.__version__,sklearn=sklearn.__version__,threads=8,method='Disjoint complete four-nt blocks, native 5-prime coordinates. Replace only nucleotide identity embeddings with the unweighted mean of the learned A,C,G,U vectors; position, alignment and other strand fixed. No padding masked. Primary: mean absolute paired change in positive probability.')
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
log('START; read-only checkpoint SHA-256 '+before)
def run():
    model=original.BiTransformer(5,64,16,8,.1,2)
    with checkpoint.open('rb') as stream:
        model.load_state_dict(torch.load(stream,map_location='cpu',weights_only=True))
    model.eval()
    _,sites=original.read_data(dataset)
    with reference.open() as stream:
        refs=list(csv.DictReader(stream))
    assert all((mi,target,label[1])==(r['miRNA'],r['mRNA_site'],int(r['label'])) for (mi,target,label),r in zip(sites,refs,strict=True))
    labels=np.array([label[1] for mi,target,label in sites])
    assert all(len(target)==40 and set(mi+target)<=set('ACGU') for mi,target,label in sites)
    batches=list(DataLoader(original.myDataset(sites),batch_size=128,shuffle=False))
    def forward():
        return np.concatenate([model(*(batch['fea'+str(i)] for i in range(1,5)))[:,1].numpy() for batch in batches]).astype(float)
    baseline=forward()
    error=float(np.max(np.abs(baseline-np.array([float(r['original_checkpoint']) for r in refs]))))
    assert error<=1e-6
    log(f'Baseline verified: n={len(sites)}, max error={error:.3g}, AP={average_precision_score(labels,baseline):.6f}')
    summaries=[]
    with (out/'paired_scores.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['validation_row_1based','label','strand','start_1based','end_inclusive','baseline','occluded','baseline_minus_occluded'])
        for strand,layer,lengths in [('miRNA',model.embedding_mi,np.array([len(mi) for mi,target,label in sites])),('mRNA',model.embedding_m,np.full(len(sites),40))]:
            for start in range(0,int(lengths.max())-3,4):
                stop=start+4
                indices=np.flatnonzero(lengths>=stop)
                lo,hi=(start,stop) if strand=='miRNA' else (40-stop,40-start)
                def mask(module,inputs,embedded):
                    changed=embedded.clone()
                    changed[:,lo:hi]=module.weight[:4].mean(0)
                    return changed
                hook=layer.register_forward_hook(mask)
                try: scores=forward()[indices]
                finally: hook.remove()
                deltas=baseline[indices]-scores
                assert np.isfinite(deltas).all()
                for index,score,delta in zip(indices,scores,deltas):
                    writer.writerow([index+1,labels[index],strand,start+1,stop,baseline[index],score,delta])
                stream.flush()
                summaries.append(dict(strand=strand,start=start+1,end=stop,n=len(indices),positive=int(labels[indices].sum()),mean_abs=float(np.abs(deltas).mean()),mean_signed=float(deltas.mean()),positive_mean_signed=float(deltas[labels[indices]==1].mean()) if any(labels[indices]==1) else None,negative_mean_signed=float(deltas[labels[indices]==0].mean()) if any(labels[indices]==0) else None))
                log(f'{strand} {start+1}-{stop}: n={len(indices)}, mean |delta|={np.abs(deltas).mean():.5f}')
    with (out/'region_summary.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(summaries[0]));writer.writeheader();writer.writerows(summaries)
    assert digest(checkpoint)==before
    log('COMPLETE; checkpoint SHA-256 unchanged: '+before)
try:
    with torch.inference_mode():run()
except BaseException:
    import traceback
    log(traceback.format_exc())
    raise
