# -*- coding: utf-8 -*-
"""
synthetic_data.py
------------------
產生「結構相近於真實研究資料」的模擬資料集，僅用於驗證後續深度學習實驗管線
（資料前處理、模型訓練、交叉驗證、評估流程）在邏輯上可以正確執行。

重要聲明：
本模組產生的判決書文字與結構化特徵皆為隨機模擬內容，不具備任何法律真實性，
僅作為程式碼管線的單元測試素材。正式研究應將 `load_real_dataset()` 中的
資料載入邏輯替換為研究者實際持有之判決書全文與 F1~F8 結構化特徵資料表。

【修訂重點】F1~F8 結構化特徵之編碼方式已改版：F2、F3、F4、F8 由原本之序位
（0/1/2）三值編碼，改為 one-hot 編碼；F1、F6、F7 因具備明確位階或等級順序，
維持序位編碼；F5 維持二元編碼。特徵總維度由原本 8 欄增加為 20 欄，實際編碼
邏輯統一移至 build_features.py 之 build_structured_features()，本檔案僅負
責呼叫。詳細編碼規則與修訂原因，見 build_features.py 之模組說明與論文第
3.3 節。

模擬資料設計原則（比照論文第三、四章所述之真實資料特性）：
- 樣本數：250 筆
- 依變數三分類：原告敗訴（0）／部分勝訴（1）／原告全勝（2）
- 類別分布不平衡：原告敗訴 175 筆、部分勝訴 16 筆（6.4%）、原告全勝 59 筆
- 結構化特徵：改版後為 20 維 one-hot／序位混合編碼，詳見 build_features.py
- 判決書文字：以模板化句型模擬「事實及理由」段落，並注入與標籤具統計關聯之
  關鍵詞，確保模型有可學習之訊號，用以驗證訓練流程本身無誤
"""

import random
import numpy as np
import pandas as pd

from build_features import build_structured_features, FEATURE_COLUMNS

random.seed(42)
np.random.seed(42)

N_SAMPLES = 250
N_CLASS_COUNTS = {0: 175, 1: 16, 2: 59}  # 原告敗訴 / 部分勝訴 / 原告全勝
FEATURE_NAMES = FEATURE_COLUMNS  # 修訂後之 20 維特徵名稱，取代原本 8 個名稱

# 模板化文字片段，依標籤類別給予不同傾向的關鍵詞組合，
# 目的僅在於讓模擬文本與標籤之間存在可學習的統計關聯，供管線測試使用。
_TEXT_TEMPLATES = {
    0: [  # 原告敗訴傾向用詞
        "原告就其主張之事實未能舉證證明，難認可採，是原告請求為無理由，應予駁回。",
        "本件工程瑕疵之發生應歸責於原告一方，被告已依約完成給付義務，原告之訴為無理由。",
        "依卷內證據資料，尚無從認定被告有何違反契約之情事，原告主張核無可採。",
    ],
    1: [  # 部分勝訴傾向用詞
        "原告主張之部分項目經核尚屬有據，惟其餘部分因舉證不足，應予部分駁回。",
        "本件爭議事項一部應由被告負責，一部應歸責於原告，爰酌定各自應負擔之比例。",
        "審酌雙方之過失程度，認原告請求之金額應予酌減，於相當範圍內准許。",
    ],
    2: [  # 原告全勝傾向用詞
        "被告未依契約約定完成工作，經鑑定報告佐證其瑕疵情節重大，原告請求為有理由，應予准許。",
        "被告顯有可歸責之事由，且未能舉證免責，原告之訴為有理由，全部准許。",
        "依鑑定人到庭證述及書面鑑定意見，堪認被告確有違約情事，原告主張洵屬有據。",
    ],
}

_FILLER = [
    "查本件工程契約簽訂於系爭工程開工前，雙方就工作範圍及付款條件已有明確約定。",
    "本件經法院依職權囑託鑑定機構就工程瑕疵情形進行鑑定，並函詢相關主管機關意見。",
    "兩造就系爭爭點於言詞辯論期日已充分攻防，並提出相關證物及書狀為憑。",
    "本件於審理期間曾行試行和解，惟未能達成合意，故續行訴訟程序。",
]


def _generate_text(label: int) -> str:
    """依標籤產生模擬判決書「事實及理由」段落文字。"""
    core = random.choice(_TEXT_TEMPLATES[label])
    fillers = random.sample(_FILLER, k=random.randint(1, 2))
    parts = fillers + [core]
    random.shuffle(parts)
    return "".join(parts)


def _generate_raw_columns(label: int) -> dict:
    """依標籤產生模擬之『原始欄位』（非數值特徵），格式對齊真實 CSV 之欄位，
    供 build_structured_features() 直接使用；僅供管線測試，數值為隨機模擬。"""
    審級 = np.random.choice(["一審", "二審", "三審"], p=[0.7, 0.25, 0.05])
    案件類型 = np.random.choice(["工程款給付", "工程瑕疵", "驗收爭議", "工期延誤"])
    爭議類型 = np.random.choice(
        ["工程瑕疵", "工期延誤", "契約終止", "追加工程", "驗收爭議", "保固爭議", "工程款給付"])
    工程類型 = np.random.choice(
        ["建築工程", "裝修工程", "土木工程", "機電工程", "景觀工程", "結構工程", "其他工程"])
    是否有鑑定報告 = np.random.choice(["有鑑定", "無鑑定"], p=[0.2, 0.8])
    案件規模複雜度 = np.random.choice(["小型", "中型", "大型", "未知"], p=[0.2, 0.15, 0.1, 0.55])
    # 讓資料品質與標籤具部分關聯，模擬真實資料中特徵重要性不均的情形
    if random.random() < 0.55:
        資料品質 = {0: "低", 1: "中", 2: "高"}[label]
    else:
        資料品質 = np.random.choice(["低", "中", "高"])
    當事人組合 = np.random.choice(
        ["個人 v. 個人", "公司 v. 公司", "個人 v. 公司", "公司 v. 個人",
         "個人 v. 政府機關", "政府機關 v. 政府機關"],
        p=[0.45, 0.4, 0.07, 0.04, 0.03, 0.01])
    return {
        "審級": 審級, "案件類型": 案件類型, "爭議類型": 爭議類型, "工程類型": 工程類型,
        "是否有鑑定報告": 是否有鑑定報告, "案件規模複雜度": 案件規模複雜度,
        "資料品質": 資料品質, "當事人類型": 當事人組合,
    }


def build_synthetic_dataset(feature_set="pre_filing"):
    """建立模擬資料集，回傳 (texts, structured_features, labels)。
    structured_features 為 build_structured_features() 輸出之 (N, 20) float32 矩陣。"""
    labels = []
    for cls, cnt in N_CLASS_COUNTS.items():
        labels += [cls] * cnt
    random.shuffle(labels)
    assert len(labels) == N_SAMPLES

    texts, raw_rows = [], []
    for lb in labels:
        texts.append(_generate_text(lb))
        raw_rows.append(_generate_raw_columns(lb))

    raw_df = pd.DataFrame(raw_rows)
    feats = build_structured_features(raw_df, feature_set)

    return texts, feats, np.array(labels, dtype=np.int64)


def load_real_dataset(csv_path="engineering_judgments_300_v3_refetched.csv",
                       exclusion_csv="non_engineering_exclusions.csv",
                       stage="s5_merits", max_text_chars=3000, verbose=True,
                       feature_set="pre_filing", text_variant="raw"):
    """
    載入真實研究資料：判決書全文與 F1~F8 結構化特徵。

    樣本之逐步篩選統一由 sample_filters.load_stages() 完成（論文第 3.2.4 節）：
        300 → 250（標籤可歸類）→ 187（排除程序性案件）
            → 138（排除非民事工程案件，人工清單）→ 99（排除裁定；預設主分析）
    stage 參數可選 "s5_merits"(94，主文判定標籤，預設主分析)、"s4_judgments"(99)、
    "s3_civil_engineering"(138)、"s2_no_procedural"(187)、"s1_labeled"(250)；s1–s4 為程式標籤，僅供對照。

    文本前處理：移除文末附表／附件等金額明細表格，再截斷至 max_text_chars。
    回傳：(texts, structured_features(N,20, float32), labels)
    """
    from sample_filters import load_stages
    stages = load_stages(csv_path, exclusion_csv, verbose=verbose)
    df = stages[stage].copy()

    structured = build_structured_features(df, feature_set)

    def clean_long_text(text, max_chars=max_text_chars):
        text = str(text)
        for marker in ["附表：", "附表一", "附表\u3000", "附件：", "附表二"]:
            idx = text.find(marker)
            if idx > 300:
                text = text[:idx]
                break
        if len(text) > max_chars:
            text = text[:max_chars]
        return text

    # v6 文本版本（論文第 4 章文本洩漏檢驗）：
    #   raw       ：爬蟲「依據_判決理由」欄位（原分析使用；部分樣本含主文與結論句）
    #   masked    ：raw 刪除主文段與含結論用語之句子（data/text_mask.py）
    #   plaintiff ：判決全文中「原告主張」段落，並同樣遮蔽結論用語（最接近起訴時可得之文本）
    from data.text_mask import mask_outcome
    if text_variant == "raw":
        texts = df["依據_判決理由"].apply(clean_long_text).tolist()
    elif text_variant == "masked":
        texts = df["依據_判決理由"].apply(clean_long_text).apply(mask_outcome).tolist()
    elif text_variant == "plaintiff":
        import os
        from sample_filters import norm_url
        pc = pd.read_csv(os.path.join(os.path.dirname(csv_path) or ".", "text_plaintiff_claims.csv"))
        pmap = dict(zip(pc["URL"].map(norm_url), pc["原告主張段落"]))
        texts = df["URL"].map(norm_url).map(pmap).fillna("").astype(str).apply(mask_outcome).str[:max_text_chars].tolist()
    else:
        raise ValueError(text_variant)
    labels = df["label"].astype(np.int64).values

    if verbose:
        text_lens = [len(t) for t in texts]
        print(f"[load_real_dataset] 使用樣本範圍 {stage}：{len(texts)} 筆, 類別分布: {np.bincount(labels)}")
        print(f"[load_real_dataset] 文本長度 — 中位數: {int(np.median(text_lens))}, 最大值: {max(text_lens)}")
        print(f"[load_real_dataset] 結構化特徵集 {feature_set}，維度: {structured.shape}")
    return texts, structured, labels


if __name__ == "__main__":
    texts, feats, labels = build_synthetic_dataset()
    print(f"樣本數: {len(texts)}")
    print(f"結構化特徵維度: {feats.shape}")
    print(f"類別分布: {np.bincount(labels)}")
    print("範例文本:", texts[0])
