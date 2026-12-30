from pathlib import Path
import csv
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

base=Path(__file__).resolve().parent
out=base/'r1_comment3_occlusion01'
def read(name):
    with (out/name).open() as stream:
        return list(csv.DictReader(stream))
summary=read('region_summary.csv')
rows=read('paired_scores.csv')
manifest=json.loads((out/'manifest.json').read_text())
assert hashlib.sha256((base/'best_model.pth').read_bytes()).hexdigest()==manifest['inputs_sha256']['best_model.pth']
assert 'COMPLETE;' in (out/'run.log').read_text()
assert len(rows)==sum(int(row['n']) for row in summary)
figure,axes=plt.subplots(2,1,figsize=(9.2,6.6),layout='constrained',sharey=True)
common=[]
for axis,strand,color in zip(axes,['miRNA','mRNA'],['#13776d','#365a92']):
    selected=[row for row in summary if row['strand']==strand]
    values=[]; names=[]
    for entry in selected:
        matched=[row for row in rows if row['strand']==strand and row['start_1based']==entry['start']]
        assert len({row['validation_row_1based'] for row in matched})==int(entry['n'])
        delta=[abs(float(row['baseline'])-float(row['occluded'])) for row in matched]
        assert abs(np.mean(delta)-float(entry['mean_abs']))<1e-10
        values.append(float(entry['mean_abs'])*100)
        names.append(f"{entry['start']}–{entry['end']}\nn={int(entry['n']):,}")
    axis.bar(range(len(names)),values,color=color)
    axis.set_xticks(range(len(names)),names,fontsize=8)
    axis.set_title(strand+' | native 5′ to 3′ positions',loc='left')
    axis.set_ylabel('Mean |score change|\n(percentage points)')
    axis.spines[['top','right']].set_visible(False)
    common.extend([entry for entry in selected if int(entry['n'])==4329])
figure.savefig(out/'region_occlusion.png',dpi=300)
figure.savefig(out/'region_occlusion.pdf')
def best(strand):
    return max([entry for entry in common if entry['strand']==strand],key=lambda entry:float(entry['mean_abs']))
mi=best('miRNA'); target=best('mRNA')
def description(entry):
    return f"{entry['strand']} positions {entry['start']}–{entry['end']} ({100*float(entry['mean_abs']):.2f} percentage points)"
with (out/'response_to_reviewer.md').open('w',encoding='utf-8') as stream:
    stream.write(f"""# Reviewer 1 — Major comment 3

> No SHAP or comparable interpretability analysis provided; AMP-RNNpro/DHUpredET's feature-importance visualization would clarify which sequence regions drive predictions.

**Response.** Thank you for suggesting a regional interpretation of the model. We performed a four-nucleotide block occlusion analysis on the original BiTransAct checkpoint using all 4,329 site-level validation pairs (2,193 positive; 2,136 negative). Unperturbed scores matched the previously stored predictions for every pair; baseline average precision was 0.8244. We separately obscured nucleotide identity in each strand by replacing the learned identity vectors for one block at a time with the mean of the four canonical nucleotide embeddings. Positional and alignment-derived pairing inputs and the opposite strand remained unchanged. The plotted quantity is the mean absolute within-site change in predicted positive probability. Among blocks evaluable on all 4,329 pairs, the largest mean absolute changes within each strand occurred at {description(mi)} and {description(target)}. The figure also reports coverage for the later miRNA blocks, which are available only for longer sequences.

These results measure the model's conditional sensitivity to nucleotide identity; they are neither SHAP values nor evidence that a region is biologically causal. We did not perturb or recompute the pairing channel. Blocks are non-overlapping, coordinates are 1-based in each original 5′–3′ sequence, and mRNA positions are local to the 40-nt candidate site. Only complete blocks were analysed: padded coordinates and incomplete terminal blocks were excluded. Scores are probabilities of the positive class; absolute changes do not distinguish increases from decreases. Signed changes, including separate values for positive and negative sites, are provided in the regional summary. Results are descriptive, from the validation split, and were not used to tune the model.

**Figure legend.** Sensitivity of predicted site-level target probability to four-nucleotide identity occlusion. Each bar is the mean absolute change in percentage points for the indicated block, relative to the unaltered input in the same pair. Sample counts appear beneath the bars. Blocks supported by different numbers of sites should not be ranked as if they were paired on the same cohort.

**Audit files.** Inference: ../reviewer1_region_occlusion.py. Figure and verification: ../report_region_occlusion.py. Input file hashes, software versions and protocol: manifest.json. Execution log and checkpoint verification: run.log. Site-level paired scores: paired_scores.csv (row numbers refer to data rows, excluding the header, in ../revision_r1_energy01/paired_validation.csv). Regional and class-stratified summaries: region_summary.csv. Figure: region_occlusion.png and region_occlusion.pdf. No training, gene-level evaluation or checkpoint writes were performed.
""")
print('Paired comparisons:',len(rows),'; full-coverage regional maxima:',description(mi),description(target))
