# -*- coding: utf-8 -*-
"""colab_embedding_compare.py：繁體中文斷詞與預訓練嵌入之比較（論文第 4.10.7 節）
--------------------------------------------------------------------------
目的：回應「模型懂不懂繁體中文，結果會不會不同」。在與表 4.6 相同的切分
（RepeatedStratifiedKFold 5 折 × 2，random_state=42）上比較：
  1. 斷詞方式（TF-IDF＋邏輯斯迴歸）：字元 1–3 字片段（本研究原設定）、jieba 斷詞、
     CKIP 斷詞（ckip-transformers，中研院繁體中文模型）
  2. 預訓練嵌入（凍結參數，取最後一層平均池化後接邏輯斯迴歸）：
       ckiplab/bert-base-chinese         繁體中文（中研院 CKIP）
       bert-base-chinese                 中文（繁簡混合）
       hfl/chinese-roberta-wwm-ext       中文（以簡體為主）
       bert-base-multilingual-cased      多語
       bert-base-uncased                 英文（不懂中文，作為對照）
     並記錄各模型把文字切成 [UNK]（不認得的字）的比例。
三個文本版本（原始、遮蔽、原告主張）都跑一次，看懂中文的模型是否只是更會讀「答案」。

嵌入只由文字本身計算、不使用標籤，因此在全部 90 筆上一次算好不會造成標籤洩漏；
分類器（標準化＋邏輯斯迴歸）只在訓練折上訓練。

在 Google Colab 執行（建議 GPU）：
  1. 上傳並解壓重現資料包，切換到 02_傳統機器學習 資料夾
  2. !pip install -q transformers jieba ckip-transformers
  3. !python colab_embedding_compare.py            # 加 --no-ckip 可略過 CKIP 斷詞
輸出：embedding_compare_results.json（請回傳此檔）
"""
import sys, json, time, platform, argparse
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
from sample_filters import load_stages
from run_local_analysis import text_variants

ap = argparse.ArgumentParser()
ap.add_argument("--no-ckip", action="store_true")
ap.add_argument("--models", nargs="+", default=["ckiplab/bert-base-chinese", "bert-base-chinese",
                "hfl/chinese-roberta-wwm-ext", "bert-base-multilingual-cased", "bert-base-uncased"])
args = ap.parse_args()

d = load_stages(verbose=False)["s5_merits"].reset_index(drop=True)
y = d["label"].astype(int).values
TV = text_variants(d)
splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42).split(np.zeros(len(y)), y))

def score(oof):
    return {"accuracy": round(float(np.mean([accuracy_score(y, p) for p in oof])), 4),
            "macro_f1": round(float(np.mean([f1_score(y, p, average="macro", zero_division=0) for p in oof])), 4)}

def cv_tfidf(docs, **kw):
    oof = np.full((2, len(y)), -1)
    for k, (tr, te) in enumerate(splits):
        v = TfidfVectorizer(min_df=2, sublinear_tf=True, **kw)
        A = v.fit_transform([docs[i] for i in tr]); B = v.transform([docs[i] for i in te])
        oof[k // 5, te] = LogisticRegression(C=10, max_iter=3000, class_weight="balanced").fit(A, y[tr]).predict(B)
    return score(oof)

def cv_dense(X):
    oof = np.full((2, len(y)), -1)
    for k, (tr, te) in enumerate(splits):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced"))
        oof[k // 5, te] = clf.fit(X[tr], y[tr]).predict(X[te])
    return score(oof)

R = {"meta": {"date": time.strftime("%Y-%m-%d %H:%M"), "python": platform.python_version(), "n": int(len(y))},
     "segmentation": {}, "embedding": {}}

# ---------- 1. 斷詞 ----------
import jieba
R["meta"]["jieba"] = jieba.__version__
seg = {"char_1_3gram": lambda docs: cv_tfidf(docs, analyzer="char", ngram_range=(1, 3))}
def jieba_cv(docs):
    toks = [" ".join(jieba.lcut(t)) for t in docs]
    return cv_tfidf(toks, analyzer="word", token_pattern=r"(?u)\S+", ngram_range=(1, 2))
seg["jieba_word_1_2gram"] = jieba_cv
ckip_ws = None
if not args.no_ckip:
    try:
        from ckip_transformers.nlp import CkipWordSegmenter
        import torch
        ckip_ws = CkipWordSegmenter(model="bert-base", device=0 if torch.cuda.is_available() else -1)
        def ckip_cv(docs):
            toks = [" ".join(w) for w in ckip_ws(docs, show_progress=False)]
            return cv_tfidf(toks, analyzer="word", token_pattern=r"(?u)\S+", ngram_range=(1, 2))
        seg["ckip_word_1_2gram"] = ckip_cv
    except Exception as e:
        R["meta"]["ckip_error"] = repr(e)
for name, f in seg.items():
    R["segmentation"][name] = {v: f(TV[v]) for v in ("raw", "masked", "plaintiff")}
    print("seg", name, R["segmentation"][name])
# 斷詞示例（第一筆原始文本前 60 字）
ex = TV["raw"][0][:60]
R["segmentation_example"] = {"text": ex, "jieba": jieba.lcut(ex)}
if ckip_ws is not None:
    R["segmentation_example"]["ckip"] = ckip_ws([ex], show_progress=False)[0]

# ---------- 2. 預訓練嵌入 ----------
import torch, transformers
from transformers import AutoTokenizer, AutoModel
R["meta"]["transformers"] = transformers.__version__; R["meta"]["torch"] = torch.__version__
dev = "cuda" if torch.cuda.is_available() else "cpu"
R["meta"]["device"] = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"

@torch.no_grad()
def embed(name, docs):
    tok = AutoTokenizer.from_pretrained(name); mdl = AutoModel.from_pretrained(name).to(dev).eval()
    vecs, unk, tot = [], 0, 0
    for t in docs:
        ids = tok(t, add_special_tokens=False)["input_ids"]
        unk += sum(i == tok.unk_token_id for i in ids); tot += max(len(ids), 1)
        chunks = [ids[i:i + 510] for i in range(0, max(len(ids), 1), 510)] or [[]]
        cv = []
        for c in chunks:
            x = torch.tensor([[tok.cls_token_id] + c + [tok.sep_token_id]], device=dev)
            h = mdl(input_ids=x).last_hidden_state[0, 1:-1]
            cv.append((h.mean(0) if len(c) else mdl(input_ids=x).last_hidden_state[0, 0]).cpu().numpy())
        vecs.append(np.mean(cv, 0))
    del mdl; torch.cuda.empty_cache() if dev == "cuda" else None
    return np.vstack(vecs), unk / tot

for m in args.models:
    R["embedding"][m] = {}
    for v in ("raw", "masked", "plaintiff"):
        try:
            X, ur = embed(m, TV[v])
            R["embedding"][m][v] = {**cv_dense(X), "unk_rate": round(float(ur), 4)}
        except Exception as e:
            R["embedding"][m][v] = {"error": repr(e)}
        print("emb", m, v, R["embedding"][m][v])
    try:
        tok = AutoTokenizer.from_pretrained(m)
        R["embedding"][m]["tokenize_example"] = tok.tokenize(ex[:30])
    except Exception:
        pass

json.dump(R, open("embedding_compare_results.json", "w", encoding="utf8"), ensure_ascii=False, indent=2)
print("已輸出 embedding_compare_results.json")
