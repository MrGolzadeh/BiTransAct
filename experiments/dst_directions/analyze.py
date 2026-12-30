import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.metrics import roc_auc_score, average_precision_score


def ratio(num, den):
    return num / den if den else np.nan


def metrics(y, p, cutoff=.5):
    pred = p > cutoff
    tp, tn = sum(pred & (y==1)), sum(~pred & (y==0))
    fp, fn = sum(pred & (y==0)), sum(~pred & (y==1))
    return dict(n=len(y),tp=tp,tn=tn,fp=fp,fn=fn,accuracy=ratio(tp+tn,len(y)),
                precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),specificity=ratio(tn,tn+fp),
                npv=ratio(tn,tn+fn),f1=ratio(2*tp,2*tp+fp+fn))


def auc(y, score):
    return roc_auc_score(y,score) if len(np.unique(y))==2 else np.nan


def coverage_curve(error, score):
    order = np.argsort(score,kind="stable")
    values, first, counts = np.unique(score[order],return_index=True,return_counts=True)
    tie_errors = np.add.reduceat(error[order].astype(float),first)/counts
    return np.cumsum(np.repeat(tie_errors,counts))/np.arange(1,len(error)+1)


def analyze(dst, out):
    frames = {"dst": pd.read_csv(dst/"predictions.csv",dtype={"set":str})}
    out.mkdir(parents=True,exist_ok=True)
    tables = {key:[] for key in ("metrics","reliability","decision_thresholds","uncertainty_thresholds","coverage","paired")}
    for arm, frame in frames.items():
        for (level,subset,rule), group in frame.groupby(["level","set","rule"]):
            meta = dict(arm=arm,level=level,subset=subset,rule=rule)
            y, p = group.label.to_numpy(), group.p.to_numpy()
            error = (p>.5)!=y
            bins = np.minimum((10*p).astype(int),9)
            ece = 0.
            for idx in range(10):
                mask = bins==idx
                if mask.any():
                    observed, forecast = y[mask].mean(), p[mask].mean()
                    ece += mask.mean()*abs(observed-forecast)
                    tables["reliability"].append(dict(**meta,bin=idx,n=mask.sum(),observed=observed,forecast=forecast))
            raw = metrics(y,p)
            raw.update(brier=np.mean((p-y)**2),nll=-np.mean(np.log(np.clip(np.where(y==1,p,1-p),1e-15,1))),
                       ece=ece,roc_auc=auc(y,p),ap=average_precision_score(y,p) if y.any() else np.nan)
            for threshold in (.1,.2,.3,.4,.5,.6,.7,.8,.9):
                tables["decision_thresholds"].append(dict(**meta,threshold=threshold,**metrics(y,p,threshold)))
            scoring = {"margin":1-np.abs(2*p-1)}
            if arm=="dst":
                scoring["ignorance"] = group.u.to_numpy()
            for name, score in scoring.items():
                risk = coverage_curve(error,score)
                core = dict(**meta,score=name)
                tables["metrics"].append(dict(**core,**raw,aurc=risk.mean(),error_auc=auc(error,score),
                    avg_score=score.mean(),score_wrong=score[error].mean() if error.any() else np.nan,
                    score_right=score[~error].mean() if (~error).any() else np.nan))
                for target in (.25,.5,.75,.8,.9,1.):
                    kept = max(1,int(np.ceil(target*len(y))))
                    tables["coverage"].append(dict(**core,target=target,coverage=kept/len(y),risk=risk[kept-1]))
                for tau in (0,.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,1.):
                    keep = score<=tau
                    tables["uncertainty_thresholds"].append(dict(**core,tau=tau,coverage=keep.mean(),
                        deferred_positive=int(sum(y[~keep])),deferred_negative=int(sum(1-y[~keep])),
                        **metrics(y[keep],p[keep])))
    summary = pd.DataFrame(tables["metrics"])
    for rule in ("mean","max","top3"):
        group = summary[(summary.level=="gene") & (summary.rule==rule)]
        for ref in ("dst",):
            left = group[(group.arm==ref)&(group.score=="margin")].set_index("subset")
            right = group[(group.arm=="dst")&(group.score=="ignorance")].set_index("subset")
            for name in ("aurc","error_auc"):
                delta = (right[name]-left[name]).dropna().to_numpy()
                if len(delta)<2:
                    continue
                diff = delta.mean()
                half = t.ppf(.975,len(delta)-1)*delta.std(ddof=1)/np.sqrt(len(delta))
                signs = np.array(list(itertools.product((-1,1),repeat=len(delta))))
                pv = np.mean(abs((signs*delta).mean(axis=1))>=abs(diff)-1e-14)
                tables["paired"].append(dict(rule=rule,reference=ref+"_margin",contrast="dst_ignorance_minus_reference",
                    metric=name,n_sets=len(delta),difference=diff,ci_low=diff-half,ci_high=diff+half,
                    p_sign_flip_unadjusted=pv))
    for key, rows in tables.items():
        pd.DataFrame(rows).to_csv(out/(key+".csv"),index=False)
