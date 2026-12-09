# -*- coding: utf-8 -*-
"""
build_features.py（修訂版 v6）
------------------
F1–F8 特徵編碼，並提供兩種特徵集（論文第 3.3 節「預測時點與資料可取得性」）：

    feature_set="pre_filing"（預設，主分析）：嚴格訴前特徵集，共 18 維
        F1 審級、F2 請求類型、F3 爭議原因、F4 工程類型、F6 案件規模（僅用起訴時可得之金額）、F8 當事人類型
        排除 F5（是否有鑑定：訴訟進行中才知）與 F7（資料品質：以判決理由長度與最終判決金額判定，屬判決後資訊）。
    feature_set="all"（敏感度分析）：F1–F8 全部，共 20 維
        其中 F6 以「金額＋是否有鑑定」判定（與原爬蟲規則一致）。

v6 變更：
    F3 爭議原因：改依「原告起訴時主張之爭議原因」判定（case_features_verified.csv 之「爭議類型」）；
                 舊定義（法院主要判斷之爭點）保留於「爭議類型_法院爭點」，僅供比較。
    F6 案件規模：有「起訴請求金額」欄位（claim_amounts_verified.csv）時一律以之判定；
                 爬蟲金額欄位因漏抓「萬」位等錯誤，僅於 source="crawler" 時使用。
    source="crawler"：F1、F2、F3、F4、F6、F8 全部改用爬蟲原始欄位，供「標籤 × 特徵」2×2 實驗使用。

F6 一律由金額欄位重新計算，不直接採用 CSV 內儲存之「案件規模複雜度」：
    該欄位於爬取當下算出，其後金額欄位由補欄位腳本補上，但規模分級未重算，
    致使 99 筆中有 26 筆被標為「未知」（以預設值填補），實際上金額欄位均有值。
    重算規則（v6：參考金額 = 起訴請求金額；無該欄位時退回契約總價、訴訟標的金額、原告主張金額三者取最大）：
        嚴格訴前版：≥1,000萬 → 大型；≥100萬 → 中型；>0 → 小型；三者皆無 → 未知（編碼為中型）
        含鑑定版  ：≥1,000萬 或（有鑑定且≥300萬）→ 大型；≥100萬 或（有鑑定且>0）→ 中型；其餘同上
"""
import numpy as np
import pandas as pd

COLS_F1 = ["F1_審級"]
COLS_F2 = ["F2_工程款給付", "F2_工程瑕疵", "F2_驗收爭議", "F2_工期延誤"]
COLS_F3 = ["F3_瑕疵", "F3_工期延誤", "F3_其他"]
COLS_F4 = ["F4_建築", "F4_裝修", "F4_其他"]
COLS_F5 = ["F5_有鑑定"]
COLS_F6 = ["F6_規模"]
COLS_F7 = ["F7_資料品質"]
COLS_F8 = ["F8_原告_個人", "F8_被告_個人", "F8_原告_公司", "F8_被告_公司",
           "F8_原告_政府機關", "F8_被告_政府機關"]

FEATURE_COLUMNS_ALL = COLS_F1 + COLS_F2 + COLS_F3 + COLS_F4 + COLS_F5 + COLS_F6 + COLS_F7 + COLS_F8
FEATURE_COLUMNS_PRE = COLS_F1 + COLS_F2 + COLS_F3 + COLS_F4 + COLS_F6 + COLS_F8
FEATURE_COLUMNS = FEATURE_COLUMNS_ALL          # 向後相容

FEATURE_SETS = {"all": FEATURE_COLUMNS_ALL, "pre_filing": FEATURE_COLUMNS_PRE}


def get_feature_columns(feature_set="pre_filing"):
    return FEATURE_SETS[feature_set]


def f6_from_amounts(df, use_appraisal):
    """由金額欄位重算案件規模，回傳 0／0.5／1（小／中／大；未知＝0.5）。"""
    cols = (["起訴請求金額"] if "起訴請求金額" in df.columns else
            [c for c in ["契約總價", "訴訟標的金額", "原告主張金額"] if c in df.columns])
    if not cols:      # 無金額欄位（如模擬資料）時退回儲存值
        return df["案件規模複雜度"].map({"小型": 0, "中型": 1, "大型": 2}).fillna(1).astype(float).values / 2.0
    amt = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0).max(axis=1).values
    app = (df["是否有鑑定報告"].astype(str).str.contains("有", na=False).values
           if use_appraisal else np.zeros(len(df), dtype=bool))
    out = np.full(len(df), 0.5)
    out[(amt > 0)] = 0.0                                   # 小型
    out[(amt >= 1_000_000) | (app & (amt > 0))] = 0.5      # 中型
    out[(amt >= 10_000_000) | (app & (amt >= 3_000_000))] = 1.0   # 大型
    out[amt == 0] = 0.5                                    # 未知 → 中型（預設）
    return out


def use_crawler_columns(df):
    """回傳一份改用爬蟲原始欄位之資料（F1、F2、F3、F4、F8），F6 亦改用爬蟲金額。"""
    d = df.copy()
    for c in ["審級", "當事人類型", "案件類型", "爭議類型", "工程類型"]:
        if c + "_原爬蟲" in d.columns:
            d[c] = d[c + "_原爬蟲"]
    return d.drop(columns=[c for c in ["起訴請求金額"] if c in d.columns])


def build_structured_features(df: pd.DataFrame, feature_set: str = "pre_filing",
                              source: str = "verified", f3_column: str = "爭議類型") -> np.ndarray:
    """回傳 (N, 18 或 20) float32 特徵矩陣，欄位順序同 get_feature_columns(feature_set)。
    source="crawler"：全部特徵改用爬蟲原始欄位；f3_column="爭議類型_法院爭點"：改用舊 F3 定義。"""
    if source == "crawler":
        df = use_crawler_columns(df)
    elif f3_column != "爭議類型" and f3_column in df.columns:
        df = df.copy(); df["爭議類型"] = df[f3_column]
    feats = pd.DataFrame(index=df.index)
    feats["F1_審級"] = df["審級"].map({"一審": 0, "二審": 1, "三審": 2}).fillna(1).astype(float) / 2.0

    for cat in ["工程款給付", "工程瑕疵", "驗收爭議", "工期延誤"]:
        feats[f"F2_{cat}"] = (df["案件類型"] == cat).astype(np.float32)

    def f3_group(v):
        v = str(v)
        if "瑕疵" in v:
            return "瑕疵"
        if "延誤" in v or "工期" in v:
            return "工期延誤"
        return "其他"
    g3 = df["爭議類型"].apply(f3_group)
    for cat in ["瑕疵", "工期延誤", "其他"]:
        feats[f"F3_{cat}"] = (g3 == cat).astype(np.float32)

    def f4_group(v):
        v = str(v)
        if "建築" in v:
            return "建築"
        if "裝修" in v:
            return "裝修"
        return "其他"
    g4 = df["工程類型"].apply(f4_group)
    for cat in ["建築", "裝修", "其他"]:
        feats[f"F4_{cat}"] = (g4 == cat).astype(np.float32)

    feats["F5_有鑑定"] = df["是否有鑑定報告"].astype(str).str.contains("有", na=False).astype(np.float32)
    feats["F6_規模"] = f6_from_amounts(df, use_appraisal=(feature_set == "all"))
    feats["F7_資料品質"] = df["資料品質"].map({"低": 0, "中": 1, "高": 2}).fillna(0).astype(float) / 2.0

    parts = df["當事人類型"].astype(str).str.split(" v. ", expand=True)
    for cat in ["個人", "公司", "政府機關"]:
        feats[f"F8_原告_{cat}"] = (parts[0] == cat).astype(np.float32)
        feats[f"F8_被告_{cat}"] = (parts[1] == cat).astype(np.float32)

    return feats[get_feature_columns(feature_set)].values.astype(np.float32)


if __name__ == "__main__":
    dummy = pd.DataFrame({"審級": ["一審"], "案件類型": ["工程瑕疵"], "爭議類型": ["工期延誤"],
                          "工程類型": ["建築工程"], "是否有鑑定報告": ["有鑑定"], "案件規模複雜度": ["大型"],
                          "資料品質": ["高"], "當事人類型": ["個人 v. 公司"],
                          "契約總價": [5_000_000], "訴訟標的金額": [0], "原告主張金額": [4_000_000]})
    a, p = build_structured_features(dummy, "all"), build_structured_features(dummy, "pre_filing")
    print("all:", a.shape, " pre_filing:", p.shape)
    assert a.shape == (1, 20) and p.shape == (1, 18)
    print("F6 含鑑定版(應為 1.0 大型，因有鑑定且≥300萬):", a[0, FEATURE_COLUMNS_ALL.index("F6_規模")])
    print("F6 訴前版(應為 0.5 中型，≥100萬<1000萬):", p[0, FEATURE_COLUMNS_PRE.index("F6_規模")])
    print("自我檢查通過。")
