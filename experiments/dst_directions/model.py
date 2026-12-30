import torch
from torch import nn

class BiTransformer(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_heads, dropout, output_size, direction):
        super(BiTransformer, self).__init__()
        self.embedding_m = nn.Embedding(input_size, hidden_size)
        self.position_encoding_m = nn.Parameter(torch.zeros(1, 100, hidden_size))
        self.interaction_embedding_m = nn.Embedding(3, hidden_size)
        nn.init.normal_(self.position_encoding_m, mean=0, std=0.1)

        self.embedding_mi = nn.Embedding(input_size, hidden_size)
        self.position_encoding_mi = nn.Parameter(torch.zeros(1, 100, hidden_size))
        self.interaction_embedding_mi = nn.Embedding(3, hidden_size)
        nn.init.normal_(self.position_encoding_mi, mean=0, std=0.1)

        encoder_layer_m = nn.TransformerEncoderLayer(hidden_size, num_heads, hidden_size, dropout)
        self.encoder_m = nn.TransformerEncoder(encoder_layer_m, num_layers)

        encoder_layer_mi = nn.TransformerEncoderLayer(hidden_size, num_heads, hidden_size, dropout)
        self.encoder_mi = nn.TransformerEncoder(encoder_layer_mi, num_layers)

        self.cross_attention_m_to_mi = nn.MultiheadAttention(hidden_size, num_heads)
        self.cross_attention_mi_to_m = nn.MultiheadAttention(hidden_size, num_heads)

        self.fusion = nn.Linear(hidden_size * 2, hidden_size)
        self.fc1 = nn.Linear(hidden_size, 12)
        self.fc2 = nn.Linear(12, output_size)
        if direction == "oneway":
            self.cross_attention_m_to_mi = None
        elif direction != "bidirectional":
            raise ValueError(direction)

    def forward(self, emb_m, emb_mi, pairing_m, pairing_mi):
        m_emb = self.embedding_m(emb_m) + self.position_encoding_m[:, :emb_m.size(1), :] + self.interaction_embedding_m(pairing_m)
        mi_emb = self.embedding_mi(emb_mi) + self.position_encoding_mi[:, :emb_mi.size(1), :] + self.interaction_embedding_mi(pairing_mi)

        m_emb = m_emb.permute(1, 0, 2)
        mi_emb = mi_emb.permute(1, 0, 2)

        encoder_output_m = self.encoder_m(m_emb)
        encoder_output_mi = self.encoder_mi(mi_emb)

        if self.cross_attention_m_to_mi is None:
            attn_m_to_mi = torch.zeros_like(encoder_output_m)
        else:
            attn_m_to_mi, _ = self.cross_attention_m_to_mi(encoder_output_m, encoder_output_mi, encoder_output_mi)
        attn_mi_to_m, _ = self.cross_attention_mi_to_m(encoder_output_mi, encoder_output_m, encoder_output_m)

        attn_m_to_mi = attn_m_to_mi.permute(1, 0, 2).mean(dim=1)
        attn_mi_to_m = attn_mi_to_m.permute(1, 0, 2).mean(dim=1)

        fused = torch.cat([attn_m_to_mi, attn_mi_to_m], dim=1)
        fused = self.fusion(fused)

        x = self.fc1(fused)
        x = torch.relu(x)
        x = self.fc2(x)
        return x
