# -*- coding: utf-8 -*-
"""apply_expert_corrections.py：依法律專家盲測發現之 2 筆錯誤，產生「更正版」判定檔（敏感度分析用）
用法：python apply_expert_corrections.py <資料夾>
      會直接改寫該資料夾內的 verified_labels.csv、case_features_verified.csv、
      claim_amounts_verified.csv、party_types_verified.csv（請對複本執行，不要改到原始檔）
更正內容（論文第 4.10.6 節）：
  1. 114年度簡上字第81號：原審利息起算日由 112/7/6 改為 7/11，依規則「只駁回利息也屬部分勝訴」→ 原告部分勝訴
  2. 114年度上字第429號：規則為「有反訴時只看本訴」→ 本訴原告築璽室內設計有限公司（公司）對李震岳（個人），
     請求剩餘工程款 187,450 元；請求類型工程款給付、爭議原因依專家判定為瑕疵
"""
import sys, os, pandas as pd
D = sys.argv[1]
def rw(name, fn):
    p = os.path.join(D, name); d = pd.read_csv(p); fn(d); d.to_csv(p, index=False, encoding="utf-8-sig")
A, B = "114年度簡上字第81號", "114年度上字第429號"
def f1(d):
    i = d["裁判字號"] == A; assert i.sum() == 1
    d.loc[i, "主文判定標籤"] = "原告部分勝訴"; d.loc[i, "判定依據"] = "專家盲測更正：原審利息起算日由 112/7/6 改為 7/11，只駁回利息屬部分勝訴"
def f2(d):
    i = d["裁判字號"] == B; assert i.sum() == 1
    d.loc[i, "案件類型"] = "工程款給付"; d.loc[i, "爭議類型"] = "瑕疵"
def f3(d):
    i = d["裁判字號"] == B; assert i.sum() == 1
    d.loc[i, "起訴請求金額"] = 187450; d.loc[i, "依據"] = "專家盲測更正：有反訴時只看本訴（本訴請求剩餘工程款 18 萬 7,450 元）"
def f4(d):
    i = d["裁判字號"] == B; assert i.sum() == 1
    d.loc[i, ["原告名稱", "原告類型", "被告名稱", "被告類型", "新當事人類型"]] = ["築璽室內設計有限公司", "公司", "李震岳", "個人", "公司 v. 個人"]
rw("verified_labels.csv", f1); rw("case_features_verified.csv", f2)
rw("claim_amounts_verified.csv", f3); rw("party_types_verified.csv", f4)
print("已套用 2 筆更正於", D)
