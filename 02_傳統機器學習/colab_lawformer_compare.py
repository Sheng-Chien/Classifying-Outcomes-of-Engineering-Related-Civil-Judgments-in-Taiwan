# -*- coding: utf-8 -*-
"""colab_lawformer_compare.py：預訓練法律語言模型 Lawformer 之比較（論文表 4.23 補充）
--------------------------------------------------------------------------
Lawformer（Xiao et al., 2021；thunlp/Lawformer）以中國大陸刑事與民事判決書預訓練，
採 Longformer 架構，可一次讀入 4,096 個 token，所以 800 字的文本不必切段。
它以簡體中文訓練，因此同時比較兩種輸入：
  1. 繁體原文直接輸入
  2. 以 OpenCC（t2s）轉成簡體後輸入
並以 hfl/chinese-roberta-wwm-ext（Lawformer 所用之斷字器來源）在簡體輸入下作為對照，
用來分辨「法律預訓練」與「繁轉簡」各自的影響。
切分、分類器與 colab_embedding_compare.py 相同（RepeatedStratifiedKFold 5×2，random_state=42；
凍結嵌入取最後一層平均，接標準化＋邏輯斯迴歸）。

Colab 執行（建議 T4 GPU）：
  !pip install -q opencc-python-reimplemented
  %cd /content/pkg/工程判決結果分類_重現資料包_v8/02_傳統機器學習
  !python colab_lawformer_compare.py
輸出：lawformer_results.json（請回傳此檔）
"""
import json, time, platform
import numpy as np
import torch, transformers
from transformers import AutoTokenizer, AutoModel
from opencc import OpenCC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
from sample_filters import load_stages
from run_local_analysis import text_variants

d = load_stages(verbose=False)["s5_merits"].reset_index(drop=True)
y = d["label"].astype(int).values
TV = text_variants(d)
cc = OpenCC("t2s")
TVS = {k: [cc.convert(t) for t in v] for k, v in TV.items()}
splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42).split(np.zeros(len(y)), y))
dev = "cuda" if torch.cuda.is_available() else "cpu"

def cv_dense(X):
    oof = np.full((2, len(y)), -1)
    for k, (tr, te) in enumerate(splits):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced"))
        oof[k // 5, te] = clf.fit(X[tr], y[tr]).predict(X[te])
    return {"accuracy": round(float(np.mean([accuracy_score(y, p) for p in oof])), 4),
            "macro_f1": round(float(np.mean([f1_score(y, p, average="macro", zero_division=0) for p in oof])), 4)}

@torch.no_grad()
def embed(tok, mdl, docs, max_len, longformer):
    vecs, unk, tot = [], 0, 0
    for t in docs:
        ids = tok(t, add_special_tokens=False)["input_ids"]
        unk += sum(i == tok.unk_token_id for i in ids); tot += max(len(ids), 1)
        chunks = [ids[i:i + max_len - 2] for i in range(0, max(len(ids), 1), max_len - 2)] or [[]]
        cv = []
        for c in chunks:
            x = torch.tensor([[tok.cls_token_id] + c + [tok.sep_token_id]], device=dev)
            kw = {}
            if longformer:
                g = torch.zeros_like(x); g[0, 0] = 1; kw["global_attention_mask"] = g
            h = mdl(input_ids=x, attention_mask=torch.ones_like(x), **kw).last_hidden_state[0]
            cv.append((h[1:-1].mean(0) if len(c) else h[0]).cpu().numpy())
        vecs.append(np.mean(cv, 0))
    return np.vstack(vecs), unk / tot

R = {"meta": {"date": time.strftime("%Y-%m-%d %H:%M"), "python": platform.python_version(), "n": int(len(y)),
              "transformers": transformers.__version__, "torch": torch.__version__,
              "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"},
     "example": {"traditional": TV["raw"][0][:40], "simplified": TVS["raw"][0][:40]}, "results": {}}
runs = [("thunlp/Lawformer", "繁體輸入", TV, 4096, True),
        ("thunlp/Lawformer", "簡體輸入", TVS, 4096, True),
        ("hfl/chinese-roberta-wwm-ext", "簡體輸入", TVS, 512, False)]
tok = AutoTokenizer.from_pretrained("hfl/chinese-roberta-wwm-ext")   # Lawformer 官方說明使用此斷字器
for name, lab, texts, ml, lf in runs:
    key = f"{name}|{lab}"; R["results"][key] = {}
    try:
        mdl = AutoModel.from_pretrained(name).to(dev).eval()
        for v in ("raw", "masked", "plaintiff"):
            X, ur = embed(tok, mdl, texts[v], ml, lf)
            R["results"][key][v] = {**cv_dense(X), "unk_rate": round(float(ur), 4)}
            print(key, v, R["results"][key][v])
        del mdl
        if dev == "cuda": torch.cuda.empty_cache()
    except Exception as e:
        R["results"][key]["error"] = repr(e); print(key, "ERROR", e)
json.dump(R, open("lawformer_results.json", "w", encoding="utf8"), ensure_ascii=False, indent=2)
print("已輸出 lawformer_results.json")
