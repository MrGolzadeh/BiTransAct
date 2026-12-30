import torch
from torch import nn
from torch.nn import functional as F
from original import BiTransformer

ARMS = ("full", "one_way", "no_cross", "independent", "shallow", "logistic")


class Ablation(BiTransformer):
    def __init__(self, arm):
        super().__init__(5, 64, 2 if arm == "shallow" else 16, 8, 0.1, 2)
        self.arm = arm
        if arm in ("one_way", "no_cross", "independent"):
            del self.cross_attention_m_to_mi
        if arm in ("no_cross", "independent"):
            del self.cross_attention_mi_to_m
        if arm == "independent":
            del self.fusion, self.fc1, self.fc2
            self.heads = nn.ModuleList(nn.Sequential(nn.Linear(64, 12), nn.ReLU(), nn.Linear(12, 2)) for _ in range(2))

    def forward(self, target, mirna, target_pair, mirna_pair):
        if self.arm in ("full", "shallow"):
            return super().forward(target, mirna, target_pair, mirna_pair)
        branches = []
        for suffix, seq, pair in (("m", target, target_pair), ("mi", mirna, mirna_pair)):
            emb = (getattr(self, "embedding_" + suffix)(seq)
                   + getattr(self, "position_encoding_" + suffix)[:, :seq.size(1)]
                   + getattr(self, "interaction_embedding_" + suffix)(pair))
            branches.append(getattr(self, "encoder_" + suffix)(emb.transpose(0, 1)))
        target_states, mirna_states = branches
        if self.arm == "one_way":
            mirna_states, _ = self.cross_attention_mi_to_m(mirna_states, target_states, target_states)
        pooled = [target_states.mean(0), mirna_states.mean(0)]
        if self.arm == "independent":
            logits = sum(head(features) for head, features in zip(self.heads, pooled)) / 2
        else:
            logits = self.fc2(self.fc1(self.fusion(torch.cat(pooled, 1))).relu())
        return logits.softmax(1)


class Logistic(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear((40 + 30) * (5 + 3), 2)

    def forward(self, *columns):
        features = [F.one_hot(col, width).flatten(1) for col, width in zip(columns, (5, 5, 3, 3))]
        return self.linear(torch.cat(features, 1).float())


def build(arm):
    return Logistic() if arm == "logistic" else Ablation(arm)
