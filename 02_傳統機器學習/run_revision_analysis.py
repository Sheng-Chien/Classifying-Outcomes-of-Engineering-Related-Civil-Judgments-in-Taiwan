# -*- coding: utf-8 -*-
"""run_revision_analysis.py：口試後修正所需之補充分析（論文 v8）。
執行：python run_revision_analysis.py   → 產生 revision_results_v8.json
內容：
  A. 文本遮蔽對照（TF-IDF＋邏輯斯迴歸，與表 4.6 相同之切分）：
     同一 800 字視窗內之結論句遮蔽、等長隨機遮蔽、非結果句遮蔽、只留結果句
  B. TF-IDF 關鍵字與噪聲處理（係數最大之字串、高文件頻率字串之 IDF）
  C. 爬蟲標籤錯誤與特徵錯誤之關聯（88 筆）
  D. 檢定力（最小可偵測準確率）與學習曲線
  E. 兩個語言模型輔助標註與最終資料之比較
  F. 標籤 × 特徵 2×2 實驗之效果量（讀取 ../05_結果檔/local_results_v6.json）
  G. 依裁判日期之時間切分與跨期間驗證
"""
import re, json, numpy as np, pandas as pd
from scipy.stats import binom, fisher_exact, chi2_contingency
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score
from sample_filters import load_stages, norm_url
from build_features import build_structured_features, f6_from_amounts, use_crawler_columns
from text_mask import strip_ws, drop_zhuwen, TAIL, CUE
from run_local_analysis import text_variants, clean_long_text

ST = load_stages(verbose=False)
d = ST["s5_merits"].reset_index(drop=True)
y = d["label"].astype(int).values
R = {}

# ---------------- A. 遮蔽對照 ----------------
def sentences(t):
    return [s for s in re.split(r"(?<=[。；])", t) if s]
def is_outcome(s):
    return bool(CUE.search(s)) or "主文" in s
def split_window(t):
    """把 800 字視窗切成句子，標記哪些是主文或結論句。"""
    t = strip_ws(t)
    i = t.find("主文")
    zw = ""
    if 0 <= i <= 600:
        m = re.search(r"事實及理由|事實理由|理由[壹一]、|理由$", t[i:])
        zw = t[i:i + m.start()] if m else t[i:]
    rest = t.replace(zw, "", 1) if zw else t
    ss = sentences(rest)
    out = [(zw, True)] if zw else []
    return out + [(s, is_outcome(s)) for s in ss]
raw = [strip_ws(t)[:800] for t in d["依據_判決理由"].apply(clean_long_text)]
TV = text_variants(d)
parts = [split_window(t) for t in raw]
mask_win = ["".join(s for s, o in p if not o) for p in parts]
outcome_only = ["".join(s for s, o in p if o) for p in parts]
removed = [len(r) - len(m) for r, m in zip(raw, mask_win)]
def rand_remove(p, k, rng, only_non):
    idx = [i for i, (s, o) in enumerate(p) if (not o) or (not only_non)]
    rng.shuffle(idx); drop, n = set(), 0
    for i in idx:
        if n >= k: break
        drop.add(i); n += len(p[i][0])
    return "".join(s for i, (s, o) in enumerate(p) if i not in drop)
rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42)
splits = list(rskf.split(np.zeros(len(y)), y))
def tfidf_cv(texts):
    oof = np.full((2, len(y)), -1)
    for k, (tr, te) in enumerate(splits):
        v = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=2, sublinear_tf=True)
        A = v.fit_transform([texts[i] for i in tr]); B = v.transform([texts[i] for i in te])
        clf = LogisticRegression(C=10, max_iter=3000, class_weight="balanced").fit(A, y[tr])
        oof[k // 5, te] = clf.predict(B)
    return {"accuracy": float(np.mean([accuracy_score(y, p) for p in oof])),
            "macro_f1": float(np.mean([f1_score(y, p, average="macro", zero_division=0) for p in oof])),
            "oof_pred": oof.tolist()}
A = {"raw": tfidf_cv(raw), "masked_official": tfidf_cv(TV["masked"]), "plaintiff": tfidf_cv(TV["plaintiff"]),
     "mask_same_window": tfidf_cv(mask_win), "outcome_only": tfidf_cv(outcome_only)}
for name, only_non in [("random_equal_length", False), ("non_outcome_equal_length", True)]:
    rs, frac = [], []
    for seed in range(5):
        rng = np.random.RandomState(seed)
        tx = [rand_remove(p, k, rng, only_non) for p, k in zip(parts, removed)]
        for t, p in zip(tx, parts):
            oc = [s for s, o in p if o]
            if oc: frac.append(np.mean([s not in t for s in oc]))
        rs.append(tfidf_cv(tx))
    A[name] = {"accuracy": float(np.mean([r["accuracy"] for r in rs])), "accuracy_sd": float(np.std([r["accuracy"] for r in rs])),
               "macro_f1": float(np.mean([r["macro_f1"] for r in rs])), "n_seeds": 5,
               "share_outcome_sentences_removed": float(np.mean(frac))}
A["text_len_median"] = {"raw": float(np.median([len(t) for t in raw])), "mask_same_window": float(np.median([len(t) for t in mask_win])),
                        "outcome_only": float(np.median([len(t) for t in outcome_only])), "removed_chars_median": float(np.median(removed)),
                        "cases_with_outcome_sentences": int(sum(k > 0 for k in removed))}
R["A_masking_controls"] = A

# ---------------- B. 關鍵字與噪聲 ----------------
LAB = ["原告敗訴", "原告部分勝訴", "原告全勝"]
def keywords(texts, top=8):
    v = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=2, sublinear_tf=True)
    X = v.fit_transform(texts); clf = LogisticRegression(C=10, max_iter=3000, class_weight="balanced").fit(X, y)
    f = np.array(v.get_feature_names_out()); out = {}
    for c in range(3):
        o = np.argsort(-clf.coef_[c]); keep = [i for i in o if len(f[i]) >= 2 and not re.fullmatch(r"[\d,，.、（）()]+", f[i])][:top]
        out[LAB[c]] = [(f[i], round(float(clf.coef_[c][i]), 3)) for i in keep]
    df_ = np.asarray((X > 0).sum(0)).ravel() / len(texts); idf = v.idf_
    hi = [i for i in np.argsort(-df_) if len(f[i]) >= 2][:12]
    noise = [(f[i], round(float(df_[i]), 2), round(float(idf[i]), 3), round(float(np.abs(clf.coef_[:, i]).max()), 3)) for i in hi]
    v1 = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=1).fit(texts)
    return {"top_by_class": out, "high_df_terms": noise, "vocab_min_df1": len(v1.vocabulary_), "vocab_min_df2": len(v.vocabulary_),
            "mean_abs_coef_all": round(float(np.abs(clf.coef_).mean()), 4)}
R["B_keywords"] = {"raw": keywords(raw), "masked_official": keywords(TV["masked"]), "plaintiff": keywords(TV["plaintiff"])}

# ---------------- C. 錯誤關聯 ----------------
b = d[d["程式標籤"].notna()].copy().reset_index(drop=True)
def g3(v): v = str(v); return "瑕疵" if "瑕疵" in v else ("工期延誤" if ("延誤" in v or "工期" in v) else "其他")
def g4(v): v = str(v); return "建築" if "建築" in v else ("裝修" if "裝修" in v else "其他")
cr = use_crawler_columns(b)
cr6 = np.asarray(f6_from_amounts(cr, False)); ve6 = np.asarray(f6_from_amounts(b, False))
lab_err = (b["程式標籤"] != b["label"]).values
ferr = {"F1": (cr["審級"] != b["審級"]).values, "F2": (b["案件類型_原爬蟲"] != b["案件類型"]).values,
        "F3": (b["爭議類型_原爬蟲"].map(g3) != b["爭議類型"].map(g3)).values,
        "F4": (b["工程類型_原爬蟲"].map(g4) != b["工程類型"].map(g4)).values, "F6": cr6 != ve6,
        "F8": (b["當事人類型_原爬蟲"] != b["當事人類型"]).values}
C = {"n": len(b), "label_errors": int(lab_err.sum()), "co_error": {}}
for k, e in ferr.items():
    t = pd.crosstab(lab_err, e).reindex(index=[False, True], columns=[False, True], fill_value=0).values
    o, p = fisher_exact(t)
    C["co_error"][k] = {"feature_errors": int(e.sum()), "phi": round(float(np.corrcoef(lab_err, e)[0, 1]), 3), "odds_ratio": round(float(o), 2),
                        "p": round(float(p), 4), "both_wrong": int((lab_err & e).sum())}
def cramer(x, z):
    t = pd.crosstab(x, z).values; c2, p, _, _ = chi2_contingency(t); return round(float(np.sqrt(c2 / (t.sum() * (min(t.shape) - 1)))), 3), round(float(p), 4)
C["cramers_v"] = {
    "F1審級(逐筆)": {"crawler_label": cramer(b["審級"].astype(str), b["程式標籤"]), "verified_label": cramer(b["審級"].astype(str), b["label"])},
    "F1審級(爬蟲)": {"crawler_label": cramer(cr["審級"].astype(str), b["程式標籤"]), "verified_label": cramer(cr["審級"].astype(str), b["label"])},
    "F8當事人(爬蟲)": {"crawler_label": cramer(cr["當事人類型"].astype(str), b["程式標籤"]), "verified_label": cramer(cr["當事人類型"].astype(str), b["label"])},
    "F6規模(爬蟲)": {"crawler_label": cramer(cr6, b["程式標籤"]), "verified_label": cramer(cr6, b["label"])},
    "F2請求類型(爬蟲)": {"crawler_label": cramer(cr["案件類型"].astype(str), b["程式標籤"]), "verified_label": cramer(cr["案件類型"].astype(str), b["label"])}}
ap = (b["審級"] != "一審").values
C["appeals"] = {"n_appeal": int(ap.sum()), "crawler_loss_in_appeal": int((b.loc[ap, "程式標籤"] == 0).sum()),
                "true_loss_in_appeal": int((b.loc[ap, "label"] == 0).sum()), "label_err_appeal": int(lab_err[ap].sum()),
                "label_err_first": int(lab_err[~ap].sum()), "n_first": int((~ap).sum()), "F8_err_appeal": int(ferr["F8"][ap].sum()),
                "both_label_F8_err_appeal": int((lab_err & ferr["F8"] & ap).sum()),
                "fisher_F8err_x_appeal_p": round(float(fisher_exact(pd.crosstab(ferr["F8"], ap).values)[1]), 6),
                "fisher_labelerr_x_appeal_p": round(float(fisher_exact(pd.crosstab(lab_err, ap).values)[1]), 4)}
R["C_error_correlation"] = C

# ---------------- D. 檢定力與學習曲線 ----------------
n, p0 = len(y), float(np.bincount(y).max() / len(y))
k = next(k for k in range(n + 1) if binom.sf(k - 1, n, p0) < 0.05)
R["D_power"] = {"n": n, "baseline": round(p0, 3), "critical_accuracy": round(k / n, 3),
                "power_at": {str(a): round(float(binom.sf(k - 1, n, a)), 3) for a in [0.45, 0.5, 0.55, 0.57, 0.6, 0.65]}}
Xs = build_structured_features(d, "pre_filing")
LC = {}
for name in ["structured_RF", "tfidf_raw"]:
    LC[name] = {}
    for m in [30, 45, 60, 75, 90]:
        accs, bases = [], []
        for rep in range(20):
            rng = np.random.RandomState(rep)
            idx = np.concatenate([rng.choice(np.where(y == c)[0], int(round(m * np.mean(y == c))), replace=False) for c in range(3)]) if m < 90 else np.arange(90)
            yy = y[idx]; cv = StratifiedKFold(5, shuffle=True, random_state=rep)
            if name == "structured_RF":
                pr = cross_val_predict(RandomForestClassifier(300, random_state=rep, class_weight="balanced"), Xs[idx], yy, cv=cv)
            else:
                pr = np.empty(len(idx), int)
                for tr, te in cv.split(idx, yy):
                    v = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=2, sublinear_tf=True)
                    A_ = v.fit_transform([raw[idx[i]] for i in tr]); B_ = v.transform([raw[idx[i]] for i in te])
                    pr[te] = LogisticRegression(C=10, max_iter=3000, class_weight="balanced").fit(A_, yy[tr]).predict(B_)
            accs.append(accuracy_score(yy, pr)); bases.append(np.bincount(yy).max() / len(yy))
        LC[name][str(m)] = {"acc_mean": round(float(np.mean(accs)), 3), "acc_sd": round(float(np.std(accs)), 3), "baseline": round(float(np.mean(bases)), 3)}
R["D_learning_curve"] = LC

# ---------------- E. 兩個語言模型與最終資料 ----------------
try:
    G = pd.read_excel("../06_複核表/第二位標註者_盲測標註表_88筆_ChatGPT回傳.xlsx", sheet_name="標註表")
    J = pd.read_excel("../06_複核表/LLM輔助標註_不一致案件_作者裁決表_29筆.xlsx", sheet_name="裁決表")
    G["key"] = G["判決書網址"].map(norm_url); bb = b.copy(); bb["key"] = bb["URL"].map(norm_url)
    m_ = bb.merge(G, on="key", how="inner", suffixes=("", "_g"))
    FIN = {"判決結果標籤": m_["label"].map(dict(enumerate(LAB))), "F1 審級": m_["審級"], "F2 請求類型": m_["案件類型"],
           "F4 工程類型": m_["工程類型"].map(g4), "F8 原告類型": m_["當事人類型"].str.split(" v. ").str[0],
           "F8 被告類型": m_["當事人類型"].str.split(" v. ").str[1]}
    adopt = J[J["作者裁決"].astype(str).str.contains("改採")]
    E = {"n": len(m_), "fields": {}}
    for f, fin in FIN.items():
        gpt = m_[f].astype(str).str.strip().str.replace("工程$", "", regex=True)
        fin = fin.astype(str).str.replace("工程$", "", regex=True)
        cla = fin.copy()
        for _, r in adopt[adopt["欄位"] == f].iterrows():
            hit = m_.index[m_["裁判字號"] == r["裁判字號"]]
            cla.loc[hit] = str(r["LLM (claude)輔助原判定"]).replace("工程", "")
        E["fields"][f] = {"claude_vs_final": round(float((cla == fin).mean()), 3), "chatgpt_vs_final": round(float((gpt == fin).mean()), 3),
                          "claude_vs_chatgpt_kappa": round(float(cohen_kappa_score(cla, gpt)), 3) if len(set(cla) | set(gpt)) > 1 else 1.0,
                          "claude_errors": int((cla != fin).sum()), "chatgpt_errors": int((gpt != fin).sum())}
    conf = m_["把握程度"].astype(str)
    wrong = pd.Series(False, index=m_.index)
    for f, fin in FIN.items():
        wrong |= (m_[f].astype(str).str.strip().str.replace("工程$", "", regex=True) != fin.astype(str).str.replace("工程$", "", regex=True))
    E["chatgpt_confidence"] = {c: {"n": int((conf == c).sum()), "any_field_wrong": int((wrong & (conf == c)).sum())} for c in ["高", "中", "低"]}
    R["E_llm_comparison"] = E
except FileNotFoundError as e:
    R["E_llm_comparison"] = {"error": str(e)}


# ---------------- F. 2×2 實驗之效果量 ----------------
L = json.load(open("../05_結果檔/local_results_v6.json", encoding="utf-8"))
def cohen_h(p1, p0):
    return float(2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p0)))
F = {}
rng = np.random.default_rng(2026)
for cell, rec in L["two_by_two"].items():
    yy = np.array(rec["y"]); P = np.array(rec["oof_pred"]); n = len(yy); base = rec["baseline"]
    hit = (P == yy).mean(0)                                  # 每筆在兩次重複中答對之比例
    acc = float(hit.mean())
    boots = [hit[rng.integers(0, n, n)].mean() for _ in range(2000)]
    kap = float(np.mean([cohen_kappa_score(yy, p) for p in P]))
    mf1 = float(np.mean([f1_score(yy, p, average="macro") for p in P]))
    F[cell] = {"n": n, "baseline": round(base, 4), "accuracy": round(acc, 4),
               "acc_ci95": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
               "delta_vs_baseline": round(acc - base, 4), "cohen_h": round(cohen_h(acc, base), 3),
               "cohen_kappa": round(kap, 3), "macro_f1": round(mf1, 4),
               "macro_f1_null_mean": round(rec["perm"]["null_mean_macro_f1"], 4),
               "delta_macro_f1_vs_null": round(mf1 - rec["perm"]["null_mean_macro_f1"], 4),
               "perm_p_macro_f1": round(rec["perm"]["p_macro_f1"], 4)}
R["F_2x2_effect_size"] = F

# ---------------- G. 時間切分與跨期間驗證 ----------------
def roc_date(s):
    m = re.match(r"(\d+)年(\d+)月(\d+)日", str(s)); return int(m.group(1)) * 10000 + int(m.group(2)) * 100 + int(m.group(3))
dates = d["裁判日期"].map(roc_date).values
def tfidf_fit_pred(docs, tr, te):
    v = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=2, sublinear_tf=True)
    A = v.fit_transform([docs[i] for i in tr]); B = v.transform([docs[i] for i in te])
    return LogisticRegression(C=10, max_iter=3000, class_weight="balanced").fit(A, y[tr]).predict(B)
def eval_split(tr, te):
    tr, te = np.array(tr), np.array(te); yt = y[te]
    maj_tr = np.bincount(y[tr], minlength=3).argmax()
    base_te = float((yt == maj_tr).mean()); base_best = float(np.bincount(yt, minlength=3).max() / len(yt))
    out = {"n_train": int(len(tr)), "n_test": int(len(te)),
           "train_dates": [int(dates[tr].min()), int(dates[tr].max())], "test_dates": [int(dates[te].min()), int(dates[te].max())],
           "test_class_counts": np.bincount(yt, minlength=3).tolist(),
           "baseline_train_majority": round(base_te, 4), "baseline_test_majority": round(base_best, 4)}
    def rec(pred):
        k = int((pred == yt).sum())
        return {"accuracy": round(k / len(yt), 4), "macro_f1": round(float(f1_score(yt, pred, average="macro", zero_division=0)), 4),
                "binom_p_vs_test_majority": round(float(binom.sf(k - 1, len(yt), base_best)), 4)}
    for v in ("raw", "masked", "plaintiff"):
        out["tfidf_" + v] = rec(tfidf_fit_pred(TV[v], tr, te))
    accs, f1s, ps = [], [], []
    for sd in range(10):
        pr = RandomForestClassifier(300, random_state=sd, class_weight="balanced").fit(Xs[tr], y[tr]).predict(Xs[te])
        r_ = rec(pr); accs.append(r_["accuracy"]); f1s.append(r_["macro_f1"]); ps.append(r_["binom_p_vs_test_majority"])
    out["structured_RF"] = {"accuracy": round(float(np.mean(accs)), 4), "acc_sd": round(float(np.std(accs)), 4),
                            "macro_f1": round(float(np.mean(f1s)), 4), "binom_p_vs_test_majority": round(float(np.median(ps)), 4)}
    return out
idx = np.arange(len(y))
G = {"cut_115_01_30": eval_split(idx[dates < 1150130], idx[dates >= 1150130]),        # 1/30 之前訓練、之後測試
     "cut_115_02_05": eval_split(idx[dates < 1150205], idx[dates >= 1150205]),        # 2/5 之前訓練、之後測試
     "cross_period": eval_split(idx[dates >= 1150101], idx[dates < 1150101])}         # 115 年訓練、108–114 年測試
R["G_temporal"] = G

json.dump(R, open("revision_results_v8.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in R.items() if k != "A_masking_controls"}, ensure_ascii=False, indent=1)[:6000])
print({k: (v["accuracy"] if isinstance(v, dict) and "accuracy" in v else v) for k, v in R["A_masking_controls"].items()})
