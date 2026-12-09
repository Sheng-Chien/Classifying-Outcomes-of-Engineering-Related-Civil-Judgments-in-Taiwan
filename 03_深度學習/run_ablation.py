# -*- coding: utf-8 -*-
"""
run_ablation.py（v6）
------------------
指導教授審查意見第 6 項（文本結論句遮蔽）與第 9 項（融合策略消融）之實驗，一次執行。

文本版本（--text-variants，預設三種皆跑）：
    raw       原分析文本（爬蟲「依據_判決理由」欄位，部分樣本含主文與結論句）
    masked    刪除主文段與含結論用語之句子（data/text_mask.py）
    plaintiff 判決全文之「原告主張」段落，並遮蔽結論用語

模型（每種文本版本各跑一次；結構化特徵一律為嚴格訴前特徵集）：
    text_cnn      純文本 TextCNN
    fusion_early  早期融合（原論文之融合模型：文本表徵與結構化表徵串接後分類）
    fusion_late   晚期融合（text_cnn 與 struct_mlp 之預測機率平均，不另外訓練）
    struct_mlp    純結構化之神經網路（與融合模型之結構化分支相同，僅跑一次）
    structured_rf 純結構化隨機森林（同 run_experiment.py 階段三）

全部模型使用相同之隨機種子與折疊切分（3 種子 × 5 折 × 2 次重複），樣本外預測可逐筆配對比較。

執行（Colab GPU，約 20–30 分鐘）：
    python run_ablation.py --csv-path engineering_judgments_300_v3_refetched2.csv
快速檢查：
    python run_ablation.py --csv-path engineering_judgments_300_v3_refetched2.csv --quick
輸出：outputs/ablation_v6_（時間戳）.json，請傳回。
"""
import sys, json, argparse, functools
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, ".")
from data.synthetic_data import load_real_dataset
from data.text_processing import Vocabulary, encode_texts
from models.text_encoders import ENCODER_REGISTRY
from models.fusion_model import FusionModel, StructuredFeatureEncoder
from run_experiment import run_over_seeds, stage3_structured_rf, MAX_LEN
from train_eval import compute_metrics, summarize


class StructOnlyMLP(nn.Module):
    """純結構化神經網路：與融合模型之結構化分支與分類層相同，但不接文本（文本輸入被忽略）。"""

    def __init__(self, num_structured_features, hidden=32, num_classes=3, dropout=0.4):
        super().__init__()
        self.enc = StructuredFeatureEncoder(input_dim=num_structured_features, hidden_dim=hidden)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, hidden // 2), nn.ReLU(),
                                        nn.Dropout(dropout), nn.Linear(hidden // 2, num_classes))

    def forward(self, input_ids, structured_feats):
        return self.classifier(self.enc(structured_feats))


def late_fusion(text_res, struct_res, y):
    """以兩模型逐筆之樣本外預測機率取平均；兩者折疊切分相同，故可直接逐筆相加。"""
    per_seed, folds = {}, []
    for seed in text_res["per_seed"]:
        pt = np.array(text_res["per_seed"][seed]["oof_proba"])
        ps = np.array(struct_res["per_seed"][seed]["oof_proba"])
        proba = (pt + ps) / 2
        pred = proba.argmax(-1)
        per_seed[seed] = {"oof_pred": pred.tolist(), "oof_proba": np.round(proba, 5).tolist(),
                          "fold_metrics": [compute_metrics(y, p) for p in pred]}
        folds += per_seed[seed]["fold_metrics"]
    return {"per_seed": per_seed, "pooled_summary": summarize(folds),
            "note": "fold_metrics 為每次重複之整體指標（非逐折）"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv-path", default="engineering_judgments_300_v3_refetched2.csv")
    ap.add_argument("--text-variants", nargs="+", default=["raw", "masked", "plaintiff"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    seeds, n_splits, n_repeats, epochs = (([42], 3, 1, 4) if args.quick else (args.seeds, 5, 2, 25))

    out = {"run_metadata": {"seeds": seeds, "n_splits": n_splits, "n_repeats": n_repeats, "epochs": epochs,
                            "max_len": MAX_LEN, "feature_set": "pre_filing", "quick": args.quick,
                            "device": str(torch.device("cuda" if torch.cuda.is_available() else "cpu"))},
           "variants": {}}
    struct_done = None
    for tv in args.text_variants:
        texts, X_struct, y = load_real_dataset(csv_path=args.csv_path, feature_set="pre_filing", text_variant=tv)
        out["oof_y_true"] = y.tolist()
        lens = [len(t) for t in texts]
        vocab = Vocabulary(min_freq=1).build(texts)
        X_ids = encode_texts(texts, vocab, max_len=MAX_LEN)
        cnn = functools.partial(ENCODER_REGISTRY["cnn"], vocab_size=len(vocab), num_classes=3)
        res = {"text_len_median": float(np.median(lens)), "text_len_mean": float(np.mean(lens))}
        res["text_cnn"] = run_over_seeds(f"[{tv}] 純文本 TextCNN", cnn, X_ids, y, None, seeds,
                                         n_splits, n_repeats, False, epochs)
        fusion = lambda: FusionModel(cnn(), num_classes=3, num_structured_features=X_struct.shape[1])
        res["fusion_early"] = run_over_seeds(f"[{tv}] 早期融合", fusion, X_ids, y, X_struct, seeds,
                                             n_splits, n_repeats, True, epochs)
        if struct_done is None:
            mlp = lambda: StructOnlyMLP(X_struct.shape[1])
            struct_done = {"struct_mlp": run_over_seeds("純結構化 MLP", mlp, X_ids, y, X_struct, seeds,
                                                        n_splits, n_repeats, True, epochs),
                           "structured_rf": stage3_structured_rf(X_struct, y, seeds, n_splits, n_repeats)}
            out["structured"] = struct_done
        res["fusion_late"] = late_fusion(res["text_cnn"], struct_done["struct_mlp"], y)
        out["variants"][tv] = res
        print(f"\n[{tv}] 文本長度中位數 {res['text_len_median']:.0f}；"
              + "  ".join(f"{k}: acc={res[k]['pooled_summary']['accuracy'][0]:.3f}"
                          for k in ["text_cnn", "fusion_early", "fusion_late"]))
    for k in ["struct_mlp", "structured_rf"]:
        print(f"{k}: acc={struct_done[k]['pooled_summary']['accuracy'][0]:.3f}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    import os; os.makedirs("outputs", exist_ok=True)
    path = f"outputs/ablation_v6_{'quick_' if args.quick else ''}{ts}.json"
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"\n結果已存至 {path}，請傳回。" + ("（--quick 僅檢查程式，結果不可引用）" if args.quick else ""))


if __name__ == "__main__":
    main()
