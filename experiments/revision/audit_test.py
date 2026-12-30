
import csv
from pathlib import Path
from collections import Counter

base = Path(__file__).resolve().parent
data = base / "Data"

def read_pairs(path):
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))

    return {
        (r["mirna_id"], r["mrna_id"], int(r["label"]))
        for r in rows
    }

folds = {
    f"Test{i}": read_pairs(data / f"miRAW_Test{i}.txt")
    for i in range(10)
}

dev = read_pairs(data / "miRAW_Train_Validation.txt")

print("=== TEST FILE AUDIT ===")

for name, pairs in folds.items():
    print(
        name,
        "total:", len(pairs),
        "positive:", sum(x[2] == 1 for x in pairs),
        "negative:", sum(x[2] == 0 for x in pairs)
    )

print("\n=== PAIR OVERLAP ===")

for i in range(10):
    for j in range(i + 1, 10):
        common = folds[f"Test{i}"] & folds[f"Test{j}"]
        if common:
            print(f"Test{i} vs Test{j}: {len(common)} shared pairs")

union = set.union(*folds.values())

print("\n=== UNIQUE TEST PAIRS ===")
print("Total unique:", len(union))
print("Seen in development:", len(union & dev))
print("Unseen:", len(union - dev))

print("\n=== UNSEEN BY CLASS ===")
unseen = union - dev
print("Positive:", sum(x[2] == 1 for x in unseen))
print("Negative:", sum(x[2] == 0 for x in unseen))
