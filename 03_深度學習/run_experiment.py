# -*- coding: utf-8 -*-
"""
run_experiment.py（修訂版：重複五折分層交叉驗證 × 多組隨機種子）
------------------
三階段實驗：
    階段一：CNN／LSTM／Transformer 純文本模型比較
    階段二：取階段一最佳者，建構結構化＋文本融合模型
    階段三：純結構化基準線（隨機森林，固定超參數，未做調參，故無調參洩漏問題）

與前一版之差異：
    * 交叉驗證：RepeatedStratifiedKFold（預設 5 折 × 2 次重複）
    * 重複訓練：預設 3 組隨機種子（42, 43, 44），並確實固定 torch／numpy 隨機性
    * 同一 seed 下，三個階段之折疊切分完全一致（供配對檢定）
    * 階段一最佳編碼器：預設依「跨種子平均 Macro-F1」選出（可用 --select-by 改為 accuracy）
      注意：此選擇與評估使用同一份交叉驗證結果，屬輕微之選擇偏誤，論文中應如實註明。

執行範例：
    快速驗證管線（不產出正式數據）：
        python run_experiment.py --mode fast_check --data real
    正式：
        python run_experiment.py --mode full_protocol --data real --seeds 42 43 44 --n-repeats 2
"""

import sys
import json
import functools
from datetime import datetime

import numpy as np

sys.path.insert(0, ".")
from data.synthetic_data import build_synthetic_dataset, load_real_dataset
from data.text_processing import Vocabulary, encode_texts
from models.text_encoders import ENCODER_REGISTRY
from models.fusion_model import FusionModel
from train_eval import (repeated_cv_run, summarize, print_summary, compute_metrics,
                         set_seed, SUMMARY_KEYS)

MAX_LEN = 800


def aggregate_over_seeds(per_seed):
    """per_seed: {seed: {"fold_metrics": [...], ...}} → 合併所有折之彙總，並附跨種子變異。"""
    all_folds = [m for s in per_seed.values() for m in s["fold_metrics"]]
    pooled = summarize(all_folds)
    seed_means = {k: [float(np.mean([m[k] for m in s["fold_metrics"]])) for s in per_seed.values()]
                  for k in SUMMARY_KEYS}
    seed_level = {k: (float(np.mean(v)), float(np.std(v))) for k, v in seed_means.items()}
    return pooled, seed_level


def pack(per_seed_raw):
    """把 numpy 結果轉成可存 JSON 之結構。"""
    out = {}
    for seed, (fm, oof_pred, oof_proba, _) in per_seed_raw.items():
        out[str(seed)] = {
            "fold_metrics": fm,
            "oof_pred": oof_pred.tolist(),
            "oof_proba": np.round(oof_proba, 5).tolist(),
        }
    return out


def run_over_seeds(name, model_fn, X_ids, y, structured, seeds, n_splits, n_repeats,
                    is_fusion, epochs):
    print("\n" + "-" * 60)
    print(f"{name}：{len(seeds)} 組種子 × {n_repeats} 次重複 × {n_splits} 折")
    print("-" * 60)
    raw = {}
    for seed in seeds:
        fm, oof_pred, oof_proba, oof_true = repeated_cv_run(
            model_fn, X_ids, y, structured_feats=structured, n_splits=n_splits,
            n_repeats=n_repeats, is_fusion=is_fusion, seed=seed,
            epochs=epochs, lr=1e-3, batch_size=16, patience=6)
        raw[seed] = (fm, oof_pred, oof_proba, oof_true)
        s = summarize(fm)
        print(f"  seed={seed}: acc={s['accuracy'][0]:.4f}  macroF1={s['macro_f1'][0]:.4f}  "
              f"balAcc={s['balanced_accuracy'][0]:.4f}")
    packed = pack(raw)
    pooled, seed_level = aggregate_over_seeds(packed)
    print_summary(f"{name}（合併全部折）", pooled)
    return {"per_seed": packed, "pooled_summary": pooled, "seed_level": seed_level}


def stage3_structured_rf(struct_feats, y, seeds, n_splits, n_repeats):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import RepeatedStratifiedKFold
    print("\n" + "-" * 60)
    print("階段三：純結構化基準線（RandomForest n_estimators=200，未調參）")
    print("-" * 60)
    N = len(y)
    raw = {}
    for seed in seeds:
        rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
        fm = []
        oof_pred = np.full((n_repeats, N), -1, dtype=np.int64)
        oof_proba = np.zeros((n_repeats, N, 3), dtype=np.float32)
        for fold_idx, (tr, va) in enumerate(rskf.split(np.zeros(N), y)):
            rep = fold_idx // n_splits
            clf = RandomForestClassifier(n_estimators=200, random_state=seed,
                                          class_weight="balanced", n_jobs=-1)
            clf.fit(struct_feats[tr], y[tr])
            pred = clf.predict(struct_feats[va])
            proba = np.zeros((len(va), 3), dtype=np.float32)
            proba[:, clf.classes_] = clf.predict_proba(struct_feats[va])
            m = compute_metrics(y[va], pred)
            m["fold"], m["repeat"] = fold_idx, rep
            fm.append(m)
            oof_pred[rep, va] = pred
            oof_proba[rep, va] = proba
        raw[seed] = (fm, oof_pred, oof_proba, y)
        s = summarize(fm)
        print(f"  seed={seed}: acc={s['accuracy'][0]:.4f}  macroF1={s['macro_f1'][0]:.4f}")
    packed = pack(raw)
    pooled, seed_level = aggregate_over_seeds(packed)
    print_summary("Structured-only RF（合併全部折）", pooled)
    return {"per_seed": packed, "pooled_summary": pooled, "seed_level": seed_level}


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["fast_check", "full_protocol"], default="fast_check")
    p.add_argument("--data", choices=["synthetic", "real"], default="synthetic")
    p.add_argument("--csv-path", default="engineering_judgments_300_v3_refetched.csv")
    p.add_argument("--feature-set", choices=["pre_filing", "all"], default="pre_filing",
                   help="pre_filing=嚴格訴前特徵集(18維，主分析)；all=F1–F8 全部(20維，敏感度分析)")
    p.add_argument("--stage", default="s5_merits",
                   choices=["s1_labeled", "s2_no_procedural", "s3_civil_engineering", "s4_judgments", "s5_merits"],
                   help="樣本範圍：s5_merits=94 筆實體判決、主文判定標籤（主分析，預設）；s4=99、s3=138、s2=187、s1=250（程式標籤，僅供對照）")
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--n-splits", type=int, default=None)
    p.add_argument("--n-repeats", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--select-by", choices=["macro_f1", "accuracy"], default="macro_f1")
    p.add_argument("--text-variant", choices=["raw", "masked", "plaintiff"], default="raw",
                   help="v6：raw=原分析文本；masked=遮蔽主文與結論句；plaintiff=原告主張段落")
    args = p.parse_args()

    if args.mode == "fast_check":
        seeds = args.seeds or [42]
        n_splits, n_repeats, epochs = args.n_splits or 3, args.n_repeats or 1, args.epochs or 6
        print(">> fast_check：僅驗證管線邏輯，非正式研究結果")
    else:
        seeds = args.seeds or [42, 43, 44]
        n_splits, n_repeats, epochs = args.n_splits or 5, args.n_repeats or 2, args.epochs or 25
        print(f">> full_protocol：{len(seeds)} 組種子 × {n_repeats} 次重複 × {n_splits} 折，epochs={epochs}")

    if args.data == "real":
        texts, struct_feats, y = load_real_dataset(csv_path=args.csv_path, stage=args.stage, feature_set=args.feature_set,
                                                   text_variant=args.text_variant)
    else:
        texts, struct_feats, y = build_synthetic_dataset(args.feature_set)
    print(f"樣本數: {len(texts)}, 結構化特徵: {struct_feats.shape}, 類別分布: {np.bincount(y)}")

    vocab = Vocabulary(min_freq=1).build(texts)
    X_ids = encode_texts(texts, vocab, max_len=MAX_LEN)
    vocab_size = len(vocab)

    models_out = {}
    for name in ["cnn", "lstm", "transformer"]:
        encoder_cls = ENCODER_REGISTRY[name]
        extra = {"max_len": MAX_LEN} if name == "transformer" else {}
        model_fn = functools.partial(encoder_cls, vocab_size=vocab_size, num_classes=3, **extra)
        models_out[name] = run_over_seeds(name.upper(), model_fn, X_ids, y, None, seeds,
                                           n_splits, n_repeats, False, epochs)

    best = max(["cnn", "lstm", "transformer"],
               key=lambda k: models_out[k]["pooled_summary"][args.select_by][0])
    print(f"\n>> 階段一最佳文本編碼器（依 {args.select_by}）：{best.upper()}")

    enc_cls = ENCODER_REGISTRY[best]
    def fusion_fn():
        extra = {"max_len": MAX_LEN} if best == "transformer" else {}
        return FusionModel(enc_cls(vocab_size=vocab_size, num_classes=3, **extra),
                            num_classes=3, num_structured_features=struct_feats.shape[1])
    models_out["fusion"] = run_over_seeds(f"FUSION（文本分支={best.upper()}）", fusion_fn, X_ids, y,
                                           struct_feats, seeds, n_splits, n_repeats, True, epochs)
    models_out["structured_rf"] = stage3_structured_rf(struct_feats, y, seeds, n_splits, n_repeats)

    print("\n" + "=" * 60)
    print("三方比較（合併全部折；括號內為跨種子標準差）")
    print("=" * 60)
    for key, label in [("structured_rf", "純結構化 RF"), (best, f"純文本 {best.upper()}"),
                        ("fusion", "融合模型")]:
        pm, sl = models_out[key]["pooled_summary"], models_out[key]["seed_level"]
        print(f"  {label:14s} acc={pm['accuracy'][0]:.4f} (±{sl['accuracy'][1]:.4f})  "
              f"macroF1={pm['macro_f1'][0]:.4f} (±{sl['macro_f1'][1]:.4f})  "
              f"balAcc={pm['balanced_accuracy'][0]:.4f}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = {
        "run_metadata": {"data_source": args.data, "run_mode": args.mode, "seeds": seeds,
                          "n_splits": n_splits, "n_repeats": n_repeats, "epochs": epochs,
                          "max_len": MAX_LEN, "n_samples": len(texts),
                          "num_structured_features": int(struct_feats.shape[1]), "feature_set": args.feature_set,
                          "select_by": args.select_by, "stage": args.stage, "timestamp": ts,
                          "text_variant": args.text_variant},
        "oof_y_true": y.tolist(),
        "stage1_best": best,
        "models": models_out,
    }
    import os; os.makedirs("outputs", exist_ok=True)
    path = f"outputs/results_v6_{args.stage}_{args.feature_set}_{args.text_variant}_{args.mode}_{ts}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(f"\n結果已存至 {path}")
    if args.mode == "fast_check" or args.data == "synthetic":
        print("[提醒] 本次非正式研究數據，請勿引用。")
    else:
        print(f"統計檢定： python significance_repeated.py --results {path}")


if __name__ == "__main__":
    main()
