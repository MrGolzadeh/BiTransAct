"""Evaluate frozen RF-masked checkpoint B; SQLite commits each pair for restart."""
import csv
import hashlib
import importlib.util
import json
import sqlite3
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score

base=Path(__file__).resolve().parent
out=base/'r1_b_gene01'
out.mkdir(exist_ok=True)
def log(message):
    with (out/'run.log').open('a') as stream:
        print(datetime.now().isoformat(timespec='seconds'), message,file=stream)
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path, delimiter=','):
    with path.open() as stream:
        return list(csv.DictReader(stream,delimiter=delimiter))
def key(row):
    return row['mirna_id'],row['mrna_id']
def run():
    data=base/'Data'; dev=data/'miRAW_Train_Validation.txt'; weights=base/'best_model.pth'
    selection=base/'r1_comment2_input_selection'; original_run=base/'gene_energy_audit01'
    original_files=json.loads((original_run/'manifest.json').read_text())
    tests=[data/f'miRAW_Test{index}.txt' for index in range(10)]
    source,=base.glob('*BiTransAct_Model.py')
    files=[weights,dev,source,base/'utils.py',*tests]
    assert all(digest(path)==original_files[path.name] for path in files)
    files.extend([selection/'report.json',selection/'validation_predictions.csv',original_run/'pair_scores.csv',Path(__file__)])
    provenance={str(path.relative_to(base)):digest(path) for path in files}
    stamp=out/'inputs.json'
    if stamp.exists(): assert json.loads(stamp.read_text())==provenance
    else: stamp.write_text(json.dumps(provenance,indent=2))
    spec=importlib.util.spec_from_file_location('original',source)
    original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
    torch.set_num_threads(8)
    model=original.BiTransformer(5,64,16,8,.1,2)
    with weights.open('rb') as stream:model.load_state_dict(torch.load(stream,map_location='cpu',weights_only=True))
    model.eval()
    train,val=original.read_data(dev)
    retained=json.loads((selection/'report.json').read_text())['retained_zero_based']
    means_file=out/'training_means.npz'
    if not means_file.exists():
        sums={}
        for batch in DataLoader(original.myDataset(train),batch_size=256):
            for branch,seqkey,pairkey in [('m','fea1','fea3'),('mi','fea2','fea4')]:
                seq=batch[seqkey]
                emb=getattr(model,'embedding_'+branch)(seq)+getattr(model,'position_encoding_'+branch)[:,:seq.shape[1]]+getattr(model,'interaction_embedding_'+branch)(batch[pairkey])
                sums[branch]=sums.get(branch,0)+emb.sum(0,dtype=torch.float64)
        with (out/'means.tmp').open('wb') as stream:
            np.savez(stream,**{name:(value/len(train)).float().unsqueeze(1).numpy() for name,value in sums.items()})
        (out/'means.tmp').replace(means_file)
    with np.load(means_file) as archive:
        for branch in ('m','mi'):
            mask=torch.tensor(np.isin(np.arange(64),retained[branch]))
            mean=torch.tensor(archive[branch])
            getattr(model,'encoder_'+branch).register_forward_pre_hook(lambda module,args,mask=mask,mean=mean:(torch.where(mask,args[0],mean),)+args[1:])
    scores=[]
    for batch in DataLoader(original.myDataset(val),batch_size=128):
        scores.extend(model(*(batch['fea'+str(n)] for n in range(1,5)))[:,1].tolist())
    ref=read(selection/'validation_predictions.csv')
    assert all((row['miRNA'],row['mRNA_site'],int(row['label']))==(mi,target,label[1]) for row,(mi,target,label) in zip(ref,val,strict=True))
    np.testing.assert_allclose(scores,[float(row['rf32']) for row in ref],atol=1e-6,rtol=0)
    log('Verified all 4329 B site-validation scores; starting gene test.')
    prior={key(row):row for row in read(original_run/'pair_scores.csv')}
    folds=[read(path,'\t') for path in tests]
    pairs={}
    for fold in folds:
        for row in fold:
            normalized=tuple(row[name].upper().replace('T','U') for name in ('mirna_seq','mrna_seq'))
            assert pairs.setdefault(key(row),normalized)==normalized and prior[key(row)]['label']==row['label']
    assert set(pairs)==set(prior)
    db=sqlite3.connect(out/'progress.sqlite')
    db.execute('create table if not exists scores (mi text,gene text,score real,primary key(mi,gene))')
    saved={(mi,gene):score for mi,gene,score in db.execute('select * from scores')}
    for ident,(mi,target) in pairs.items():
        if ident in saved:continue
        padded=mi.ljust(30,'X'); windows=original.get_cts(original.reverse_seq(target),5)
        assert len(windows)==int(prior[ident]['windows'])
        maximum=0.
        for offset in range(0,len(windows),128):
            columns=[[],[],[],[]]
            for window in windows[offset:offset+128]:
                pairing=(original.get_interaction_map_for_test_short if 'X' in window else original.get_interaction_map_for_test)(padded,window)
                for col,vec in zip(columns,[original.get_embedding(window),original.get_embedding(padded),*pairing]):col.append(vec)
            values=model(*(torch.tensor(col,dtype=torch.long) for col in columns))[:,1]
            assert torch.isfinite(values).all()
            maximum=max(maximum,values.max().item())
        with db:db.execute('insert into scores values (?,?,?)',(*ident,maximum))
        saved[ident]=maximum
        if len(saved)==1 or len(saved)%25==0:log(f'{len(saved)} / {len(pairs)} pairs saved')
    assert set(saved)==set(prior)
    def evaluate(keys):
        labels=[int(prior[ident]['label']) for ident in keys]
        result={}
        for name,probs in [('A',[float(prior[ident]['original']) for ident in keys]),('B',[saved[ident] for ident in keys])]:
            predicted=np.array(probs)>.5
            tn,fp,fn,tp=map(int,confusion_matrix(labels,predicted,labels=[0,1]).ravel())
            result[name]=dict(AP=average_precision_score(labels,probs),recall=tp/(tp+fn),specificity=tn/(tn+fp),F1=f1_score(labels,predicted),tp=tp,tn=tn,fp=fp,fn=fn)
        return result
    reports={path.stem:evaluate([key(row) for row in fold]) for path,fold in zip(tests,folds)}
    reports['mean_10']={name:{metric:np.mean([reports[path.stem][name][metric] for path in tests]) for metric in ('AP','recall','specificity','F1')} for name in ('A','B')}
    development={key(row) for row in read(dev,'\t')}
    clean=set(pairs)-development
    assert len(clean)==5796
    reports['unique_unseen']=evaluate(sorted(clean))
    with (out/'pair_scores.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['mirna_id','mrna_id','label','seen_in_development','windows','A','B'])
        for ident,row in prior.items():writer.writerow([*ident,row['label'],int(ident in development),row['windows'],row['original'],saved[ident]])
    assert digest(weights)==original_files[weights.name]
    (out/'report.json').write_text(json.dumps(reports,indent=2))
    log('COMPLETE; original checkpoint SHA-256 unchanged.')
if __name__=='__main__':
    try:
        log('START / RESUME: inference only, checkpoint opened read-only.')
        with torch.inference_mode():run()
    except BaseException:
        import traceback
        log(traceback.format_exc())
        raise
