# -*- coding: utf-8 -*-
"""
fusion_model.py（修訂版）
------------------
選項 C：結構化特徵（F1~F8，已改採 one-hot／序位混合編碼，共 20 維）與文本
深度表徵之融合模型。

與原版的差異：
    原版對每個特徵各自套用 nn.Embedding(3, embed_dim) 後串接，此設計假設
    全部 8 個特徵皆為三分類且彼此獨立學習表徵，隱含地允許模型為任意類別
    學出非線性的「距離」關係。
    修訂版之結構化特徵已於前處理階段（見 build_features.py）完成 one-hot
    ／序位編碼，欄位本身即為語意明確的 0/1 或標準化後之序位數值，因此不
    再需要、也不宜再套用 embedding 層，改以線性層直接處理攤平後的 20 維
    浮點向量。

架構對應簡報中之流程圖：
    判決書全文 → 文本編碼器（階段一最佳者） → 文本表徵向量 ─┐
                                                              ├─ 串接 → 分類層 → 三分類
    F1~F8 結構化特徵（20 維 one-hot／序位）→ 線性層 → 結構化表徵向量 ─┘
"""

import torch
import torch.nn as nn


class StructuredFeatureEncoder(nn.Module):
    """將已完成 one-hot／序位編碼之結構化特徵向量，經線性層轉換為結構化表徵向量。

    輸入之 20 維向量中，F1、F6、F7 為標準化至 [0,1] 之序位純量，F5 為二元
    純量，F2、F3、F4、F8 為 one-hot 展開後之 0/1 向量；因所有欄位皆已是
    語意明確之數值，此處不再使用 nn.Embedding，避免為 one-hot 欄位學出不
    存在的排序或距離關係。
    """

    def __init__(self, input_dim=20, hidden_dim=32, dropout=0.3):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.hidden_dim = hidden_dim
        self.input_dim = input_dim

    def forward(self, structured_feats):
        # structured_feats: (B, input_dim), float32，已於前處理階段完成編碼
        return self.fc(structured_feats.float())


class FusionModel(nn.Module):
    """
    早期融合（feature-level fusion）：將文本表徵向量與結構化表徵向量於分類層前串接。
    text_encoder 應為 text_encoders.py 中三者之一，取階段一表現最佳者傳入。
    """

    def __init__(self, text_encoder: nn.Module, num_classes=3,
                 num_structured_features=20, structured_hidden_dim=32,
                 fusion_dropout=0.4):
        super().__init__()
        self.text_encoder = text_encoder
        self.structured_encoder = StructuredFeatureEncoder(
            input_dim=num_structured_features, hidden_dim=structured_hidden_dim)
        fused_dim = text_encoder.hidden_dim + structured_hidden_dim
        self.classifier = nn.Sequential(
            nn.Dropout(fusion_dropout),
            nn.Linear(fused_dim, fused_dim // 2),
            nn.ReLU(),
            nn.Dropout(fusion_dropout),
            nn.Linear(fused_dim // 2, num_classes),
        )

    def forward(self, input_ids, structured_feats):
        _, text_repr = self.text_encoder(input_ids)
        struct_repr = self.structured_encoder(structured_feats)
        fused = torch.cat([text_repr, struct_repr], dim=1)
        logits = self.classifier(fused)
        return logits
