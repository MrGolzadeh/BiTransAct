"""Copy shared data into the working directories expected by experiment scripts.

Existing files are left untouched. Run from any directory after cloning.
"""
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data/site_level/miRAW_Train_Validation.txt"
TESTS = sorted((ROOT / "data/gene_level_test_sets").glob("miRAW_Test*.txt"))


def install(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        shutil.copy2(source, destination)


def main():
    if len(TESTS) != 10:
        raise SystemExit("Expected ten gene-level test files.")
    experiments = ROOT / "experiments"
    for folder in ("dst_directions/data", "architecture_ablation/Data",
                   "revision/Data", "depth_8", "depth_12", "depth_20"):
        destination = experiments / folder
        for source in [TRAIN, *TESTS]:
            install(source, destination / source.name)
    install(ROOT / "checkpoints/revision/original.pth", experiments / "revision/best_model.pth")
    for depth in (8, 12, 20):
        install(ROOT / f"checkpoints/depth/{depth}_layers.pth",
                experiments / f"depth_{depth}/best_model.pth")
    for name in ("revision_r1_energy01", "revision_r1_run01"):
        source = ROOT / f"results/revision/{name}"
        if source.exists():
            for file in source.iterdir():
                if file.is_file():
                    install(file, experiments / "revision" / name / file.name)
    print("Experiment inputs prepared. Existing files were preserved.")


if __name__ == "__main__":
    main()
