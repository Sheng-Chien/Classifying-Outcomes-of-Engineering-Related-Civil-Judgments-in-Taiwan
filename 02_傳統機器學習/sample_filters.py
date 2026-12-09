# -*- coding: utf-8 -*-
"""
sample_filters.py
------------------
研究樣本之逐步篩選（論文第 3.2.4 節），單一來源，傳統機器學習與深度學習共用，確保兩者樣本一致。

    300 筆原始檢索結果
      → 步驟 1：標籤無法歸類者（「由哪方負擔」非三分類）          → 250 筆
                v6：步驟 1 排除之 50 筆經全文稽核，2 筆為誤排除之民事工程實體判決，
                依 step1_audit_inclusions.csv 補回                 → 252 筆
      → 步驟 2：程序性案件（爭點摘要含「程序性案件」）            → 189 筆
      → 步驟 3：非民事工程案件（刑事、懲戒、借貸、預售屋買賣等），
                由研究者逐筆閱讀後判定，清單見 non_engineering_exclusions.csv   → 134 筆
      → 步驟 4：裁定（判決書標題行為「民事裁定／刑事裁定／簡易裁定」）  → 95 筆
      → 步驟 5：非實體判決（發回更審、再審之訴）5 筆，並改以主文判定標籤（verified_labels.csv）；
                F1、F2、F3、F4、F8 改用逐筆人工判定值；F6 改用起訴請求金額 → 90 筆 ← 主分析（步驟 3 之排除清單含覆核時追加之 6 筆）
                （步驟 1–4 之標籤為程式依金額比例判定，經稽核有大量錯誤，僅供敏感度比較）

步驟 3 為研究者看過資料後所訂之人工判斷（含 AI 輔助、研究者抽查），屬事後篩選，論文須誠實揭露。
步驟 4 僅能由「全文含標題行」之樣本判定；未補抓全文之樣本無標題行，一律保留，此為已知限制。
"""
import re
import urllib.parse
import numpy as np
import pandas as pd

LABEL_MAP = {"原告敗訴": 0, "原告全勝": 2, "原告部分勝訴": 1, "部分勝訴": 1}
RULING_PATTERN = r"(?:民事|刑事|簡易)裁定"


def norm_url(u):
    """網址之百分比編碼大小寫／中文編碼方式不一致時，統一解碼後比對。"""
    return urllib.parse.unquote(str(u)).strip().lower()


def load_stages(csv_path="engineering_judgments_300_v3_refetched2.csv",
                exclusion_csv="non_engineering_exclusions.csv",
                verified_labels_csv="verified_labels.csv", verbose=True):
    df = pd.read_csv(csv_path)
    df["label"] = df["由哪方負擔"].map(LABEL_MAP)
    stages = {"s0_raw": df}

    import os
    inc = set()
    if os.path.exists("step1_audit_inclusions.csv"):      # v6：步驟 1 稽核後補回之案件
        inc = set(pd.read_csv("step1_audit_inclusions.csv")["URL"].map(norm_url))
    df["步驟1稽核補回"] = df["URL"].map(norm_url).isin(inc)
    s1 = df[df["label"].notna() | df["步驟1稽核補回"]].copy()
    stages["s1_labeled"] = s1

    is_proc = s1["爭點摘要"].astype(str).str.contains("程序性案件", na=False)
    s2 = s1[~is_proc].copy()
    stages["s2_no_procedural"] = s2

    ex = pd.read_csv(exclusion_csv)
    ex_urls = set(ex["URL"].dropna().map(norm_url))
    s3 = s2[~s2["URL"].map(norm_url).isin(ex_urls)].copy()
    assert len(s2) - len(s3) == len(ex), "排除清單有未對應到樣本之項目，請檢查 non_engineering_exclusions.csv"
    stages["s3_civil_engineering"] = s3

    head = s3["依據_判決理由"].astype(str).str.replace(r"\s+", "", regex=True).str[:60]
    if "文書標題" in s3.columns:          # refetch_remaining.py 補抓所得之標題，優先採用
        t = s3["文書標題"].fillna("").astype(str)
        head = t.where(t.str.len() > 0, head)
    is_ruling = head.str.contains(RULING_PATTERN, na=False)
    s4 = s3[~is_ruling].copy()
    stages["s4_judgments"] = s4

    # 步驟 5：依主文重新判定標籤，並排除非實體判決（發回更審、再審之訴）→ 主分析
    import os
    if verified_labels_csv and os.path.exists(verified_labels_csv):
        vl = pd.read_csv(verified_labels_csv)
        vmap = dict(zip(vl["URL"].map(norm_url), vl["主文判定標籤"]))
        s5 = s4.copy()
        s5["程式標籤"] = s5["label"]
        s5["主文判定標籤"] = s5["URL"].map(norm_url).map(vmap)
        assert s5["主文判定標籤"].notna().all(), "verified_labels.csv 未涵蓋全部 s4 樣本"
        s5 = s5[s5["主文判定標籤"] != "排除"].copy()
        s5["label"] = s5["主文判定標籤"].map(LABEL_MAP)
        # 審級：依案號更正（「上」字別為第二審，含地方法院合議庭之簡易上訴；「台上」為第三審）
        s5["審級_原爬蟲"] = s5["審級"]
        s5["審級"] = s5["裁判字號"].map(lambda k: "三審" if "台上" in k else ("二審" if "上" in k else "一審"))
        # 當事人類型（F8）：改用依判決書抬頭重新認定之結果（上訴審以原審原告／請求方為原告）
        pt_csv = "party_types_verified.csv"
        if os.path.exists(pt_csv):
            pt = pd.read_csv(pt_csv)
            pmap = dict(zip(pt["URL"].map(norm_url), pt["新當事人類型"]))
            s5["當事人類型_原爬蟲"] = s5["當事人類型"]
            s5["當事人類型"] = s5["URL"].map(norm_url).map(pmap)
            assert s5["當事人類型"].notna().all(), "party_types_verified.csv 未涵蓋全部主分析樣本"
        # F2 請求類型、F3 爭議原因、F4 工程類型：改用逐筆人工判定結果（verify_case_features.py）
        cf_csv = "case_features_verified.csv"
        if os.path.exists(cf_csv):
            cf = pd.read_csv(cf_csv)
            for col in ["案件類型", "爭議類型", "工程類型"]:
                cmap = dict(zip(cf["URL"].map(norm_url), cf[col]))
                s5[col + "_原爬蟲"] = s5[col]
                s5[col] = s5["URL"].map(norm_url).map(cmap)
                assert s5[col].notna().all(), f"case_features_verified.csv 未涵蓋全部主分析樣本（{col}）"
            if "爭議類型_法院爭點" in cf.columns:      # v6：舊 F3 定義，僅供比較
                s5["爭議類型_法院爭點"] = s5["URL"].map(norm_url).map(dict(zip(cf["URL"].map(norm_url), cf["爭議類型_法院爭點"])))
        # F6：原告起訴請求金額（v6，依判決全文逐筆核對）
        ca_csv = "claim_amounts_verified.csv"
        if os.path.exists(ca_csv):
            ca = pd.read_csv(ca_csv)
            s5["起訴請求金額"] = s5["URL"].map(norm_url).map(dict(zip(ca["URL"].map(norm_url), ca["起訴請求金額"])))
            assert s5["起訴請求金額"].notna().all(), "claim_amounts_verified.csv 未涵蓋全部主分析樣本"
        stages["s5_merits"] = s5

    if verbose:
        names = [("原始檢索結果", "s0_raw"), ("標籤可歸類", "s1_labeled"),
                 ("排除程序性案件", "s2_no_procedural"), ("排除非民事工程案件", "s3_civil_engineering"),
                 ("排除裁定", "s4_judgments"),
                 ("排除非實體判決、依主文判定標籤（主分析）", "s5_merits")]
        print("[sample_filters] 逐步篩選：")
        for zh, k in names:
            if k not in stages:
                continue
            d = stages[k]
            if k != "s0_raw":
                cnt = d["label"].value_counts().reindex([0, 1, 2]).fillna(0).astype(int).tolist()
                print(f"   {zh:14s}: {len(d):3d} 筆  (敗訴/部分勝訴/全勝 = {cnt})")
            else:
                print(f"   {zh:14s}: {len(d):3d} 筆")
    return stages
