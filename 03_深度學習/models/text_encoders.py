# -*- coding: utf-8 -*-
"""
text_encoders.py
------------------
選項 A（純文本深度學習）之三種候選文本編碼器：TextCNN、BiLSTM、Transformer Encoder。

三者共用相同介面：
    encoder = XxxEncoder(vocab_size, num_classes, **hparams)
    logits, pooled = encoder(input_ids)
        logits: (batch, num_classes)      用於階段一之獨立分類
        pooled: (batch, hidden_dim)       文本表徵向量，供階段二融合模型使用

正式研究以預訓練語言模型（如 bert-base-chinese、Lawformer）取代 TransformerEncoder
之隨機初始化 embedding 層時，僅需替換 embedding 與前向傳播之前段，
分類頭與 pooled 表徵輸出介面保持一致，不影響階段二融合模型之接線。
"""

import torch
import torch.nn as nn


class TextCNNEncoder(nn.Module):
    def __init__(self, vocab_size, num_classes, embed_dim=100,
                 kernel_sizes=(3, 4, 5), num_filters=64, dropout=0.4, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, num_filters, kernel_size=k, padding=k // 2)
            for k in kernel_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        hidden_dim = num_filters * len(kernel_sizes)
        self.hidden_dim = hidden_dim
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, input_ids):
        x = self.embedding(input_ids).transpose(1, 2)          # (B, E, L)
        conv_outs = [torch.relu(conv(x)) for conv in self.convs]
        pooled_list = [torch.max(c, dim=2).values for c in conv_outs]
        pooled = torch.cat(pooled_list, dim=1)                  # (B, hidden_dim)
        pooled = self.dropout(pooled)
        logits = self.fc(pooled)
        return logits, pooled


class BiLSTMEncoder(nn.Module):
    def __init__(self, vocab_size, num_classes, embed_dim=100,
                 hidden_dim=64, num_layers=1, dropout=0.4, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers,
                             batch_first=True, bidirectional=True,
                             dropout=dropout if num_layers > 1 else 0.0)
        self.attn = nn.Linear(hidden_dim * 2, 1)
        self.dropout = nn.Dropout(dropout)
        self.hidden_dim = hidden_dim * 2
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, input_ids):
        x = self.embedding(input_ids)                           # (B, L, E)
        outputs, _ = self.lstm(x)                                # (B, L, 2H)
        attn_weights = torch.softmax(self.attn(outputs).squeeze(-1), dim=1)  # (B, L)
        pooled = torch.bmm(attn_weights.unsqueeze(1), outputs).squeeze(1)    # (B, 2H)
        pooled = self.dropout(pooled)
        logits = self.fc(pooled)
        return logits, pooled


class TransformerEncoderModel(nn.Module):
    def __init__(self, vocab_size, num_classes, embed_dim=128,
                 num_layers=2, num_heads=4, dropout=0.2, max_len=200, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.pos_embedding = nn.Embedding(max_len, embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim * 2,
            dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        self.hidden_dim = embed_dim
        self.fc = nn.Linear(embed_dim, num_classes)
        self.pad_idx = pad_idx

    def forward(self, input_ids):
        positions = torch.arange(input_ids.size(1), device=input_ids.device).unsqueeze(0)
        x = self.embedding(input_ids) + self.pos_embedding(positions)
        pad_mask = (input_ids == self.pad_idx)
        encoded = self.encoder(x, src_key_padding_mask=pad_mask)  # (B, L, E)
        mask = (~pad_mask).unsqueeze(-1).float()
        pooled = (encoded * mask).sum(1) / mask.sum(1).clamp(min=1e-6)  # mean pooling
        pooled = self.dropout(pooled)
        logits = self.fc(pooled)
        return logits, pooled


ENCODER_REGISTRY = {
    "cnn": TextCNNEncoder,
    "lstm": BiLSTMEncoder,
    "transformer": TransformerEncoderModel,
}
