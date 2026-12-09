"""
model_summary.py
----------------
以 torchinfo 列出融合模型（文本卷積網路分支＋結構化分支）各層之輸出維度與參數量，
供論文圖 3.6 與表 3.9 使用。詞彙表與主分析相同：以 90 筆原始文本建立字元級詞彙表（min_freq=1）。

執行：python model_summary.py --csv-path engineering_judgments_300_v3_refetched2.csv
輸出：model_summary.txt、model_summary.json
"""
import sys, json, argparse
sys.path.insert(0, ".")
import torch
from torchinfo import summary
from data.synthetic_data import load_real_dataset
from data.text_processing import Vocabulary
from models.text_encoders import ENCODER_REGISTRY
from models.fusion_model import FusionModel

MAX_LEN = 800
p = argparse.ArgumentParser()
p.add_argument("--csv-path", default="engineering_judgments_300_v3_refetched2.csv")
p.add_argument("--feature-set", default="pre_filing")
a = p.parse_args()

texts, X, y = load_real_dataset(csv_path=a.csv_path, stage="s5_merits", feature_set=a.feature_set, text_variant="raw")
vocab = Vocabulary(min_freq=1).build(texts)
V, D = len(vocab), X.shape[1]
enc = ENCODER_REGISTRY["cnn"](vocab_size=V, num_classes=3)
model = FusionModel(enc, num_classes=3, num_structured_features=D)
ids = torch.zeros(1, MAX_LEN, dtype=torch.long)
st = torch.zeros(1, D)
s = summary(model, input_data=[ids, st], depth=4, verbose=0,
            col_names=("input_size", "output_size", "num_params"))
txt = str(s)
open("model_summary.txt", "w", encoding="utf8").write(txt)
json.dump({"vocab_size": V, "struct_dim": D, "max_len": MAX_LEN,
           "total_params": int(s.total_params), "trainable_params": int(s.trainable_params)},
          open("model_summary.json", "w", encoding="utf8"), ensure_ascii=False, indent=2)
print(txt)
