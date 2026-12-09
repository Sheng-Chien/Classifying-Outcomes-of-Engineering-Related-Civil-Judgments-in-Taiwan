# -*- coding: utf-8 -*-
"""
text_processing.py
--------------------
中文判決書文字前處理模組。

管線驗證階段採用「字元級（character-level）切分」，原因：
1. 不依賴外部斷詞模型（如 CKIP Transformers）之權重下載，避免環境相依性問題
2. 法律文書用字精確、單字本身即承載語意（如「駁回」「准許」「過失」），
   字元級切分在中文短文本分類任務上已被證實為可行之基準做法

正式研究於 Cursor 本機環境執行時，建議改用 CKIP Transformers 或
jieba 進行詞級切分，並改用預訓練詞向量或預訓練語言模型（如 bert-base-chinese）
之 tokenizer，以取得更佳的語意表徵品質；本模組保留相同介面（Vocabulary /
encode_texts），置換前處理方式時無需更動下游模型程式碼。
"""

from collections import Counter
import numpy as np

PAD, UNK = "<pad>", "<unk>"


class Vocabulary:
    def __init__(self, min_freq: int = 1):
        self.min_freq = min_freq
        self.itos = [PAD, UNK]
        self.stoi = {PAD: 0, UNK: 1}

    def build(self, texts):
        counter = Counter()
        for t in texts:
            counter.update(list(t))
        for ch, freq in counter.items():
            if freq >= self.min_freq and ch not in self.stoi:
                self.stoi[ch] = len(self.itos)
                self.itos.append(ch)
        return self

    def __len__(self):
        return len(self.itos)

    def encode(self, text, max_len: int):
        ids = [self.stoi.get(ch, self.stoi[UNK]) for ch in text[:max_len]]
        if len(ids) < max_len:
            ids += [self.stoi[PAD]] * (max_len - len(ids))
        return ids


def encode_texts(texts, vocab: Vocabulary, max_len: int = 200):
    return np.array([vocab.encode(t, max_len) for t in texts], dtype=np.int64)


if __name__ == "__main__":
    sample = ["原告之訴為無理由，應予駁回。", "被告應賠償原告所受損害。"]
    vocab = Vocabulary().build(sample)
    print(f"詞彙表大小: {len(vocab)}")
    encoded = encode_texts(sample, vocab, max_len=20)
    print("編碼結果 shape:", encoded.shape)
    print(encoded[0])
