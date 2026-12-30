from pathlib import Path
import tempfile
import torch
from torch.utils.data import DataLoader
from run import ARMS, ROOT, batch_score, build, gene_eval, original


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    rows, _ = original.read_data(ROOT/"Data/miRAW_Train_Validation.txt")
    batch = next(iter(DataLoader(original.myDataset([rows[0], rows[-1]]), batch_size=2)))
    features = [batch[f"fea{index}"] for index in range(1,5)]
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        data = Path(folder)
        header = "mirna_id\tmirna_seq\tmrna_id\tmrna_seq\tlabel\n"
        for index in range(10):
            (data/f"miRAW_Test{index}.txt").write_text(header + "".join(
                f"mi{i}\t{mi}\tg{i}\t{target}\t{label[1]}\n" for i,(mi,target,label) in enumerate((rows[0],rows[-1]))))
        for arm in ARMS:
            model = build(arm)
            values, scores = batch_score(model, arm, features, batch["label"])
            values.backward()
            assert scores.shape == (2,) and all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
            if arm == "full":
                reference = original.BiTransformer(5,64,16,8,0.1,2)
                reference.load_state_dict(model.state_dict())
                torch.testing.assert_close(model.eval()(*features), reference.eval()(*features))
            out = data/arm
            out.mkdir()
            report = gene_eval(model, arm, torch.device("cpu"), data, out)
            assert len(report) == 10 and all(sum(row[key] for key in ("tn","tp","fp","fn")) == 2 for row in report.values())
    print("PASS: six architectures, gradients, full-model equivalence, gene aggregation and output.")


if __name__ == "__main__":
    main()
