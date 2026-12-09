# -*- coding: utf-8 -*-
"""
run_local_analysis.py（v6）
------------------
論文第四章「傳統機器學習」部分的完整分析，一次執行：
  1. 主分析：90 筆、四種模型 × 兩種特徵集（嚴格訴前集、全部特徵），巢狀交叉驗證
  2. 標籤置換檢定
  3. 特徵重要性與跨折穩定度（嚴格訴前集）
  4. 標籤 × 特徵 2×2 實驗（審查意見第 3 項）：88 筆（具程式標籤者），
     標籤｛程式標籤、主文判定｝× 特徵｛爬蟲欄位、逐筆判定｝，另附單項更正（F3、F6）之影響
     及 252、189、95 筆之原始資料結果作為對照
  5. 規則式與簡單文本分類基準線（審查意見第 7 項）：多數類別、主文／結論句規則、
     結構化規則（各 F2 類別之多數結果）、字元 n-gram TF-IDF＋邏輯斯迴歸（三種文本版本）
執行：python run_local_analysis.py        （約 30 分鐘）
      python run_local_analysis.py --quick（約 1 分鐘，只檢查程式能否執行，結果不可引用）
輸出：local_results_v6.json（請把這個檔案傳回）
"""
import sys, json, time, platform, argparse, warnings
import numpy as np
import sklearn
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, GridSearchCV
from sklearn.metrics import (accuracy_score, f1_score, balanced_accuracy_score,
                             precision_recall_fscore_support, confusion_matrix)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sample_filters import load_stages
from build_features import build_structured_features, get_feature_columns
import re
import pandas as pd
from text_mask import mask_outcome, strip_ws
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings("ignore")

CSV = "engineering_judgments_300_v3_refetched2.csv"
CLASS = ["原告敗訴", "部分勝訴", "原告全勝"]


def models(quick):
    if quick:
        return {"RF": (RandomForestClassifier(random_state=42, n_jobs=-1, class_weight="balanced"), {"n_estimators": [50]})}
    return {
        "DT": (DecisionTreeClassifier(random_state=42, class_weight="balanced"),
               {"max_depth": [3, 5, 7, None], "min_samples_split": [2, 5, 10], "criterion": ["gini", "entropy"]}),
        "RF": (RandomForestClassifier(random_state=42, n_jobs=-1, class_weight="balanced"),
               {"n_estimators": [100, 200], "max_depth": [3, 5, None], "max_features": ["sqrt", "log2"]}),
        "NN": (MLPClassifier(max_iter=300, random_state=42),
               {"hidden_layer_sizes": [(64,), (64, 32)], "activation": ["relu", "tanh"],
                "alpha": [0.0001, 0.001], "learning_rate_init": [0.001, 0.01]}),
        "SVM": (SVC(probability=True, random_state=42, class_weight="balanced"),
                {"C": [0.1, 1, 10, 100], "kernel": ["linear", "rbf", "poly"], "gamma": ["scale", "auto"]})}


def spec(yt, yp):
    cm = confusion_matrix(yt, yp, labels=[0, 1, 2]); tot = cm.sum(); out = []
    for c in range(3):
        tp = cm[c, c]; fn = cm[c].sum() - tp; fp = cm[:, c].sum() - tp; tn = tot - tp - fn - fp
        out.append(tn / (tn + fp) if tn + fp else 0.0)
    return float(np.mean(out))


def nested_cv(X, y, est, grid, repeats=2):
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=42)
    M = {k: [] for k in ["accuracy", "macro_f1", "balanced_accuracy", "specificity"]}
    pc = {c: {"precision": [], "recall": [], "f1": []} for c in CLASS}
    oof = np.full((repeats, len(y)), -1)
    for k, (tr, te) in enumerate(rskf.split(X, y)):
        gs = GridSearchCV(est, grid, cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="accuracy", n_jobs=-1).fit(X[tr], y[tr])
        b = gs.best_estimator_
        p = type(b)(**b.get_params()).fit(X[tr], y[tr]).predict(X[te])
        oof[k // 5, te] = p
        M["accuracy"].append(accuracy_score(y[te], p)); M["macro_f1"].append(f1_score(y[te], p, average="macro", zero_division=0))
        M["balanced_accuracy"].append(balanced_accuracy_score(y[te], p)); M["specificity"].append(spec(y[te], p))
        a, r, f, _ = precision_recall_fscore_support(y[te], p, labels=[0, 1, 2], zero_division=0)
        for i, c in enumerate(CLASS):
            pc[c]["precision"].append(a[i]); pc[c]["recall"].append(r[i]); pc[c]["f1"].append(f[i])
    return {"summary": {k: [float(np.mean(v)), float(np.std(v))] for k, v in M.items()},
            "per_class": {c: {m: float(np.mean(v)) for m, v in d.items()} for c, d in pc.items()},
            "oof_pred": oof.tolist(), "y": y.tolist()}


def perm_test(X, y, n_perm=150, quick=False):
    def score(yy, seed):
        pred = np.zeros(len(yy), int)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, yy):
            pred[te] = RandomForestClassifier(n_estimators=100, max_depth=5, class_weight="balanced",
                                              random_state=0, n_jobs=-1).fit(X[tr], yy[tr]).predict(X[te])
        return f1_score(yy, pred, average="macro", zero_division=0), balanced_accuracy_score(yy, pred)
    rng = np.random.RandomState(0)
    obs = np.mean([score(y, s) for s in range(3)], axis=0)
    null = np.array([score(rng.permutation(y), s) for s in range(10 if quick else n_perm)])
    return {"macro_f1": float(obs[0]), "balanced_accuracy": float(obs[1]),
            "null_mean_macro_f1": float(null[:, 0].mean()),
            "p_macro_f1": float((np.sum(null[:, 0] >= obs[0]) + 1) / (len(null) + 1)),
            "p_balanced_accuracy": float((np.sum(null[:, 1] >= obs[1]) + 1) / (len(null) + 1))}


def importance(X, y, cols, repeats=2, perm_repeats=15):
    groups = {}
    for j, c in enumerate(cols): groups.setdefault(c.split("_")[0], []).append(j)
    G = list(groups); rng = np.random.RandomState(42); pf, gi = [], []
    for k, (tr, te) in enumerate(RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=42).split(X, y)):
        rf = RandomForestClassifier(n_estimators=300, max_depth=5, max_features="sqrt", class_weight="balanced",
                                    random_state=42 + k, n_jobs=-1).fit(X[tr], y[tr])
        base = f1_score(y[te], rf.predict(X[te]), average="macro", zero_division=0)
        gi.append([rf.feature_importances_[groups[g]].sum() for g in G]); row = []
        for g in G:
            s = []
            for _ in range(perm_repeats):
                Xp = X[te].copy(); idx = rng.permutation(len(te)); Xp[:, groups[g]] = Xp[idx][:, groups[g]]
                s.append(f1_score(y[te], rf.predict(Xp), average="macro", zero_division=0))
            row.append(base - np.mean(s))
        pf.append(row)
    def summ(M):
        M = np.array(M); rk = np.argsort(np.argsort(-M, axis=1), axis=1) + 1
        return {g: {"mean": float(M[:, i].mean()), "sd": float(M[:, i].std()), "mean_rank": float(rk[:, i].mean()),
                    "top3_share": float((rk[:, i] <= 3).mean())} for i, g in enumerate(G)}
    return {"permutation_macro_f1": summ(pf), "gini_group": summ(gi)}


def two_by_two(st):
    """審查意見第 3 項：同一批 88 筆（具程式標籤者），標籤 × 特徵 2×2。"""
    base = st["s5_merits"]; base = base[base["程式標籤"].notna()].copy()
    cells = {}
    for lab in ["程式標籤", "主文判定"]:
        for src in ["爬蟲欄位", "逐筆判定"]:
            d = base.copy()
            if lab == "程式標籤": d["label"] = d["程式標籤"]
            cells[f"{lab}|{src}"] = (d, "crawler" if src == "爬蟲欄位" else "verified")
    return cells


def single_fixes(st):
    """主文標籤＋逐筆特徵（90 筆）之下，逐項換回舊值，觀察單項更正之影響。"""
    d = st["s5_merits"]
    return {"全部逐筆判定": (d, "verified", "爭議類型"),
            "F3改回法院爭點定義": (d, "verified", "爭議類型_法院爭點"),
            "F6改回爬蟲金額": (d.drop(columns=["起訴請求金額"]), "verified", "爭議類型")}


# ---------- 審查意見第 7 項：規則式與簡單文本基準線 ----------
def clean_long_text(text, max_chars=3000):
    text = str(text)
    for marker in ["附表：", "附表一", "附表\u3000", "附件：", "附表二"]:
        idx = text.find(marker)
        if idx > 300:
            text = text[:idx]; break
    return text[:max_chars]


def text_variants(d):
    pc = pd.read_csv("text_plaintiff_claims.csv")
    from sample_filters import norm_url
    pmap = dict(zip(pc["URL"].map(norm_url), pc["原告主張段落"]))
    raw = d["依據_判決理由"].apply(clean_long_text)
    return {"raw": [strip_ws(t)[:800] for t in raw],
            "masked": [mask_outcome(t)[:800] for t in raw],
            "plaintiff": [mask_outcome(str(pmap.get(norm_url(u), "")))[:800] for u in d["URL"]]}


def outcome_rule(t):
    """以主文或結論句之用語直接判斷結果；判斷不出時回傳 -1。"""
    i = t.find("主文")
    seg = t[i:i + 300] if 0 <= i < 600 else t[-600:]
    if re.search(r"其餘(之訴|請求|上訴)|逾.{0,40}部分.{0,30}駁回", seg): return 1
    if re.search(r"(原告|被上訴人)?之訴(及假執行之聲請)?均?駁回|上訴駁回|為無理由", seg) and not re.search(r"應給付|應返還", seg): return 0
    if re.search(r"應給付|應返還|為有理由|應予准許", seg): return 2
    return -1


def text_baselines(d, y, repeats=2):
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=42)
    splits = list(rskf.split(np.zeros(len(y)), y)); TV = text_variants(d); out = {}
    def score(oof):
        return {"accuracy": float(np.mean([accuracy_score(y, p) for p in oof])),
                "macro_f1": float(np.mean([f1_score(y, p, average="macro", zero_division=0) for p in oof])),
                "balanced_accuracy": float(np.mean([balanced_accuracy_score(y, p) for p in oof])),
                "oof_pred": np.array(oof).tolist()}
    def run(fit_predict):
        oof = np.full((repeats, len(y)), -1)
        for k, (tr, te) in enumerate(splits): oof[k // 5, te] = fit_predict(tr, te)
        return score(oof)
    out["majority"] = run(lambda tr, te: np.full(len(te), np.bincount(y[tr]).argmax()))
    rp = np.array([outcome_rule(t) for t in TV["raw"]])
    out["rule_outcome_words_raw"] = run(lambda tr, te: np.where(rp[te] >= 0, rp[te], np.bincount(y[tr]).argmax()))
    out["rule_outcome_words_raw"]["coverage"] = float((rp >= 0).mean())
    out["rule_outcome_words_raw"]["acc_on_covered"] = float((rp[rp >= 0] == y[rp >= 0]).mean())
    f2 = d["案件類型"].astype(str).values
    def f2_rule(tr, te):
        m = {c: np.bincount(y[tr][f2[tr] == c], minlength=3).argmax() for c in set(f2[tr])}
        return np.array([m.get(c, np.bincount(y[tr]).argmax()) for c in f2[te]])
    out["rule_F2_majority"] = run(f2_rule)
    def tfidf(texts, extra=None):
        def fp(tr, te):
            v = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=2, sublinear_tf=True)
            A = v.fit_transform([texts[i] for i in tr]); B = v.transform([texts[i] for i in te])
            if extra is not None:
                from scipy.sparse import hstack, csr_matrix
                A = hstack([A, csr_matrix(extra[tr])]).tocsr(); B = hstack([B, csr_matrix(extra[te])]).tocsr()
            clf = LogisticRegression(C=10, max_iter=3000, class_weight="balanced").fit(A, y[tr])
            return clf.predict(B)
        return fp
    for k, T in TV.items():
        out[f"tfidf_lr_{k}"] = run(tfidf(T))
        out[f"tfidf_lr_{k}"]["text_len_median"] = float(np.median([len(t) for t in T]))
    Xs = build_structured_features(d, "pre_filing")
    out["tfidf_lr_plaintiff+structured"] = run(tfidf(TV["plaintiff"], Xs))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); args = ap.parse_args()
    t0 = time.time(); R = 1 if args.quick else 2
    out = {"environment": {"platform": platform.platform(), "python": sys.version.split()[0],
                           "scikit-learn": sklearn.__version__, "numpy": np.__version__,
                           "pandas": __import__("pandas").__version__}, "quick": args.quick}
    print("執行環境：", out["environment"])
    st = load_stages(CSV, verbose=True)
    main_d = st["s5_merits"]; y = main_d["label"].astype(int).values
    out["main"] = {}
    for fs in ["pre_filing", "all"]:
        X = build_structured_features(main_d, fs)
        for m, (est, grid) in models(args.quick).items():
            t = time.time(); r = nested_cv(X, y, est, grid, R); out["main"][f"{fs}|{m}"] = r
            s = r["summary"]
            print(f"[主分析] {fs:10s} {m:3s} acc={s['accuracy'][0]:.3f} macroF1={s['macro_f1'][0]:.3f} ({time.time()-t:.0f}s)")
        t = time.time(); out["main"][f"{fs}|perm"] = perm_test(X, y, quick=args.quick)
        print(f"[置換檢定] {fs}: p={out['main'][f'{fs}|perm']['p_macro_f1']:.3f} ({time.time()-t:.0f}s)")
    t = time.time()
    out["importance_pre_filing"] = importance(build_structured_features(main_d, "pre_filing"), y,
                                              get_feature_columns("pre_filing"), R, 3 if args.quick else 15)
    print(f"[特徵重要性] 完成 ({time.time()-t:.0f}s)")
    est, grid = models(args.quick)["RF"]; out["data_versions"] = {}
    ctx = {"s1_252_原始資料": st["s1_labeled"], "s2_189_原始資料": st["s2_no_procedural"], "s4_95_原始資料": st["s4_judgments"]}
    for name, d in ctx.items():
        d = d[d["label"].notna()]
        X = build_structured_features(d, "pre_filing", "crawler"); yy = d["label"].astype(int).values
        t = time.time(); r = nested_cv(X, yy, est, grid, R)
        rec = {"n": int(len(yy)), "baseline": float(np.bincount(yy).max() / len(yy)), "summary": r["summary"]}
        if name.startswith("s4"): rec["perm"] = perm_test(X, yy, quick=args.quick)
        out["data_versions"][name] = rec
        print(f"[原始資料] {name:16s} n={rec['n']} acc={r['summary']['accuracy'][0]:.3f} ({time.time()-t:.0f}s)")
    out["two_by_two"] = {}
    for name, (d, src) in two_by_two(st).items():
        X = build_structured_features(d, "pre_filing", src); yy = d["label"].astype(int).values
        t = time.time(); r = nested_cv(X, yy, est, grid, R)
        rec = {"n": int(len(yy)), "baseline": float(np.bincount(yy).max() / len(yy)), "summary": r["summary"],
               "oof_pred": r["oof_pred"], "y": r["y"], "perm": perm_test(X, yy, quick=args.quick)}
        out["two_by_two"][name] = rec
        print(f"[2×2] {name:14s} n={rec['n']} acc={r['summary']['accuracy'][0]:.3f} macroF1={r['summary']['macro_f1'][0]:.3f}"
              f" p={rec['perm']['p_macro_f1']:.3f} ({time.time()-t:.0f}s)")
    out["single_fixes"] = {}
    for name, (d, src, f3c) in single_fixes(st).items():
        X = build_structured_features(d, "pre_filing", src, f3c); yy = d["label"].astype(int).values
        t = time.time(); r = nested_cv(X, yy, est, grid, R)
        out["single_fixes"][name] = {"n": int(len(yy)), "summary": r["summary"], "perm": perm_test(X, yy, quick=args.quick)}
        print(f"[單項更正] {name:14s} acc={r['summary']['accuracy'][0]:.3f} macroF1={r['summary']['macro_f1'][0]:.3f} ({time.time()-t:.0f}s)")
    t = time.time(); out["text_baselines"] = text_baselines(main_d, y, R)
    for k, v in out["text_baselines"].items():
        print(f"[基準線] {k:32s} acc={v['accuracy']:.3f} macroF1={v['macro_f1']:.3f}")
    print(f"  ({time.time()-t:.0f}s)")
    out["elapsed_seconds"] = round(time.time() - t0)
    with open("local_results_v6.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(f"\n全部完成，耗時 {out['elapsed_seconds']} 秒。請把 local_results_v6.json 傳回。")
    if args.quick: print("[提醒] --quick 只是檢查程式能否執行，結果不可引用。")


if __name__ == "__main__":
    main()
