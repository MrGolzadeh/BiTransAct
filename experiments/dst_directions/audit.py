import itertools
from pathlib import Path

import pandas as pd
from utils import records


def audit(data, out):
    sites = list(records(data/"miRAW_Train_Validation.txt",True))
    groups = {part:[row for row in sites if row["split"]==part] for part in ("train","val")}
    for number in range(10):
        groups[f"test{number}"] = list(records(data/f"miRAW_Test{number}.txt"))
    indexes = {}
    counts = []
    for name, rows in groups.items():
        indexes[name] = {key:{row[key] for row in rows} for key in
                         ("mirna_id","mrna_id","mirna_seq","mrna_seq")}
        indexes[name]["id_pair"] = {(row["mirna_id"],row["mrna_id"]) for row in rows}
        counts.append(dict(split=name,n=len(rows),positive=sum(row["label"] for row in rows),
                           negative=sum(1-row["label"] for row in rows),
                           **{key:len(values) for key,values in indexes[name].items()}))
    overlap = []
    for left,right in itertools.combinations(groups,2):
        overlap.append(dict(left=left,right=right,**{key:len(indexes[left][key]&indexes[right][key])
                            for key in indexes[left]}))
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(counts).to_csv(out/"split_counts.csv",index=False)
    pd.DataFrame(overlap).to_csv(out/"exact_overlap.csv",index=False)
