import torch
from pathlib import Path

base = Path(__file__).resolve().parent

files = {
    "A": base / "best_model.pth",
    "C_epoch0": base / "r1_c_full64" / "epoch_000_initial.pth",
    "C_best": base / "r1_c_full64" / "best_by_val_loss.pth",
}

states = {}

for name, path in files.items():
    if not path.exists():
        raise FileNotFoundError(f"{name} checkpoint not found: {path}")

    print(f"Loading {name}: {path}")
    states[name] = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

def compare(a, b):
    if states[a].keys() != states[b].keys():
        return False

    return all(
        torch.equal(states[a][key], states[b][key])
        for key in states[a]
    )

print("\n========== CHECKPOINT COMPARISON ==========")

print("A == C Epoch 0:", compare("A", "C_epoch0"))
print("A == C Best:", compare("A", "C_best"))
print("C Epoch 0 == C Best:", compare("C_epoch0", "C_best"))

print("===========================================")
