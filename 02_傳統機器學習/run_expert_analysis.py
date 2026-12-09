# -*- coding: utf-8 -*-
"""run_expert_analysis.py：法律專家盲測（30 筆）之一致性分析與敏感度分析（論文第 4.10.6 節）
執行：cd 02_傳統機器學習　python run_expert_analysis.py
輸入：../06_複核表/法律專家盲審_標註表_30筆_專家回傳.xlsx（專家回傳檔）
      ../06_複核表/第二位標註者_盲測標註表_88筆_ChatGPT回傳.xlsx
      ../06_複核表/LLM輔助標註_不一致案件_作者裁決表_29筆.xlsx
輸出：expert_results.json、../06_複核表/專家盲審_一致性結果.xlsx
內容：
  1. 專家與定稿資料、Claude 第一份標註、ChatGPT 第二份標註、爬蟲擷取值之一致率與 Cohen's Kappa
  2. F3 與舊定義（法院整理之爭點）之一致率
  3. 不一致明細
  4. 敏感度分析：依專家盲測發現之兩筆錯誤（114年度簡上字第81號標籤；114年度上字第429號反訴處理）
     更正後，重跑主線 A（四種模型，巢狀交叉驗證＋置換檢定）與 TF-IDF 三種文本版本
"""
import json, numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score, accuracy_score, f1_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sample_filters import load_stages
from build_features import build_structured_features
from run_local_analysis import models, nested_cv, perm_test, text_variants

EXP = "../06_複核表/法律專家盲審_標註表_30筆_專家回傳.xlsx"
d = load_stages(verbose=False)["s5_merits"].reset_index(drop=True)
LAB = {0: "原告敗訴", 1: "原告部分勝訴", 2: "原告全勝"}
def tier(a):
    try: a = float(str(a).replace(",", ""))
    except ValueError: return None
    return "大型" if a >= 1e7 else ("中型" if a >= 1e6 else "小型")
E = pd.read_excel(EXP, sheet_name="3_標註表", dtype=str)
m = E.merge(d, on=["裁判機關", "裁判字號"], how="left")
assert m["label"].notna().all()
FIELDS = ["判決結果", "F1 審級", "F2 請求類型", "F3 爭議原因", "F4 工程類型", "F6 規模", "F8 原告類型", "F8 被告類型"]
def frame(lab, f1, f2, f3, f4, f6, party):
    return pd.DataFrame({"判決結果": lab, "F1 審級": f1, "F2 請求類型": f2, "F3 爭議原因": f3, "F4 工程類型": f4,
                         "F6 規模": f6, "F8 原告類型": party.str.split(" v. ").str[0], "F8 被告類型": party.str.split(" v. ").str[1]})
expert = pd.DataFrame({"判決結果": m["判決結果"], "F1 審級": m["F1 審級"], "F2 請求類型": m["F2 請求類型"],
                       "F3 爭議原因": m["F3 爭議原因"], "F4 工程類型": m["F4 工程類型"],
                       "F6 規模": m["F6 起訴請求金額（元）"].map(tier), "F8 原告類型": m["F8 原告類型"], "F8 被告類型": m["F8 被告類型"]})
final = frame(m["label"].map(LAB), m["審級"], m["案件類型"], m["爭議類型"], m["工程類型"].str.replace("工程", ""),
              m["起訴請求金額"].map(tier), m["當事人類型"])
crawler = frame(m["程式標籤"].map(lambda v: LAB.get(int(float(v))) if pd.notna(v) else None), m["審級_原爬蟲"], m["案件類型_原爬蟲"],
                m["爭議類型_原爬蟲"], m["工程類型_原爬蟲"].astype(str).str.replace("工程", ""),
                m["原告主張金額"].map(tier) if "原告主張金額" in m else pd.Series([None] * len(m)), m["當事人類型_原爬蟲"].astype(str))
# ChatGPT 第二份標註（88 筆中之 28 筆）
G = pd.read_excel("../06_複核表/第二位標註者_盲測標註表_88筆_ChatGPT回傳.xlsx", sheet_name="標註表", dtype=str)
g = m[["裁判字號"]].merge(G, on="裁判字號", how="left")
gpt = pd.DataFrame({"判決結果": g["判決結果標籤"], "F1 審級": g["F1 審級"], "F2 請求類型": g["F2 請求類型"], "F3 爭議原因": None,
                    "F4 工程類型": g["F4 工程類型"], "F6 規模": None, "F8 原告類型": g["F8 原告類型"], "F8 被告類型": g["F8 被告類型"]})
# Claude 第一份標註：定稿值，但作者「改採 LLM 標註」之欄位還原為 Claude 原判定
claude = final.copy(); claude["F3 爭議原因"] = None; claude["F6 規模"] = None
T = pd.read_excel("../06_複核表/LLM輔助標註_不一致案件_作者裁決表_29筆.xlsx", sheet_name="裁決表", dtype=str)
for _, r in T[T["作者裁決"].str.contains("改採")].iterrows():
    idx = m.index[m["裁判字號"] == r["裁判字號"]]
    if len(idx): claude.loc[idx, r["欄位"]] = r["LLM (claude)輔助原判定"]
claude.loc[g["判決結果標籤"].isna().values, :] = None      # 新補回之 2 筆無第二份標註，兩模型比較只用 28 筆

def agree(ref, name):
    out = {}
    for f in FIELDS:
        a, b = ref[f], expert[f]
        ok = a.notna() & b.notna() & (a.astype(str) != "None") & (a.astype(str) != "nan")
        if ok.sum() == 0: continue
        a, b = a[ok].astype(str), b[ok].astype(str)
        k = cohen_kappa_score(a, b) if len(set(a) | set(b)) > 1 else float("nan")
        out[f] = {"n": int(ok.sum()), "agree": int((a == b).sum()), "rate": round(float((a == b).mean()), 3), "kappa": round(float(k), 3)}
    return out
R = {"expert": {"背景": "執業律師，年資十二年", "完成日期": "115/11/16"},
     "n": int(len(m)), "class_counts_final": final["判決結果"].value_counts().to_dict(),
     "vs_final": agree(final, "final"), "vs_claude": agree(claude, "claude"), "vs_chatgpt": agree(gpt, "chatgpt"),
     "vs_crawler": agree(crawler, "crawler")}
amt = (pd.to_numeric(m["起訴請求金額"]) - pd.to_numeric(m["F6 起訴請求金額（元）"].str.replace(",", ""))).abs() <= 1
R["amount_exact"] = {"n": int(len(m)), "agree": int(amt.sum())}
if "爭議類型_法院爭點" in m:
    old = m["爭議類型_法院爭點"].astype(str); R["F3_vs_old_definition"] = {"agree": int((old == expert["F3 爭議原因"]).sum()), "n": int(len(m)),
        "kappa": round(float(cohen_kappa_score(old, expert["F3 爭議原因"].astype(str))), 3)}
diffs = []
for f in FIELDS:
    for i in m.index[final[f].astype(str) != expert[f].astype(str)]:
        diffs.append({"編號": m.loc[i, "編號"], "裁判字號": m.loc[i, "裁判字號"], "欄位": f, "定稿資料": final.loc[i, f],
                      "專家": expert.loc[i, f], "專家備註": m.loc[i, "備註"]})
R["disagreements"] = diffs

# ---------- 敏感度分析：依專家盲測更正兩筆 ----------
def corrected(df):
    c = df.copy()
    i = c.index[c["裁判字號"] == "114年度簡上字第81號"]; c.loc[i, "label"] = 1          # 原審僅駁回部分利息 → 部分勝訴
    i = c.index[c["裁判字號"] == "114年度上字第429號"]                                    # 有反訴時只看本訴
    c.loc[i, "案件類型"] = "工程款給付"; c.loc[i, "爭議類型"] = "瑕疵"
    c.loc[i, "起訴請求金額"] = 187450; c.loc[i, "當事人類型"] = "公司 v. 個人"
    return c
rskf = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42).split(np.zeros(len(d)), d["label"].astype(int)))
def tfidf(docs, y):
    splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42).split(np.zeros(len(y)), y))
    oof = np.full((2, len(y)), -1)
    for k, (tr, te) in enumerate(splits):
        v = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=2, sublinear_tf=True)
        A = v.fit_transform([docs[j] for j in tr]); B = v.transform([docs[j] for j in te])
        oof[k // 5, te] = LogisticRegression(C=10, max_iter=3000, class_weight="balanced").fit(A, y[tr]).predict(B)
    return {"accuracy": round(float(np.mean([accuracy_score(y, p) for p in oof])), 4),
            "macro_f1": round(float(np.mean([f1_score(y, p, average="macro", zero_division=0) for p in oof])), 4)}
S = {}
for name, dd in [("original", d), ("corrected", corrected(d))]:
    y = dd["label"].astype(int).values; X = build_structured_features(dd, "pre_filing"); res = {"class_counts": np.bincount(y).tolist(),
        "baseline": round(float(np.bincount(y).max() / len(y)), 4)}
    for mname, (est, grid) in models(False).items():
        s = nested_cv(X, y, est, grid, 2)["summary"]
        res[mname] = {"accuracy": round(s["accuracy"][0], 4), "macro_f1": round(s["macro_f1"][0], 4)}
    res["perm"] = {k: round(v, 4) for k, v in perm_test(X, y).items()}
    TV = text_variants(dd)
    for v in ("raw", "masked", "plaintiff"): res["tfidf_" + v] = tfidf(TV[v], y)
    S[name] = res; print(name, json.dumps(res, ensure_ascii=False))
R["sensitivity"] = S
json.dump(R, open("expert_results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
with pd.ExcelWriter("../06_複核表/專家盲審_一致性結果.xlsx") as w:
    rows = [{"比較對象": k.replace("vs_", ""), "欄位": f, **v} for k in ("vs_final", "vs_claude", "vs_chatgpt", "vs_crawler") for f, v in R[k].items()]
    pd.DataFrame(rows).to_excel(w, sheet_name="一致性", index=False)
    pd.DataFrame(diffs).to_excel(w, sheet_name="與定稿資料不一致明細", index=False)
print(json.dumps({k: R[k] for k in ("vs_final", "vs_claude", "vs_chatgpt", "vs_crawler", "amount_exact")}, ensure_ascii=False, indent=0))
print(R.get("F3_vs_old_definition"))
