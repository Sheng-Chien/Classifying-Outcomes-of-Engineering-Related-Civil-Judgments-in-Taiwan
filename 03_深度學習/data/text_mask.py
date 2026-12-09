# -*- coding: utf-8 -*-
"""text_mask.py：判決文本之結論句遮蔽（論文第 4 章文本洩漏檢驗）。
mask_outcome(text)：
  1. 刪除「主文」段（自「主文」至「事實及理由」／「理由」標題前）；
  2. 以「。」「；」切句，刪除含結論用語之句子（CUE）；
  3. 刪除文末附註、相關法條、歷審裁判等系統附加資訊。
"""
import re
CUE = re.compile(r"駁回|准許|准予|有理由|無理由|據上論結|綜上所述|綜上論結|判決如主文|假執行|訴訟費用|"
                 r"廢棄|改判|勝訴|敗訴|應予|於法有據|洵屬有據|核屬有據|為有據|非有據|屬無據|洵屬無據|不應准許")
TAIL = re.compile(r"(中華民國\d{2,3}年\d{1,2}月\d{1,2}日.*$)|(附註[：:].*$)|(相關法條.*$)|(歷審裁判.*$)")

def strip_ws(t):
    return re.sub(r"\s+", "", str(t))

def drop_zhuwen(t):
    i = t.find("主文")
    if i < 0 or i > 600:
        return t
    m = re.search(r"事實及理由|事實理由|理由[壹一]、|理由$", t[i:])
    return t[:i] + (t[i + m.start():] if m else "")

def mask_outcome(text):
    t = strip_ws(text)
    t = drop_zhuwen(t)
    t = TAIL.sub("", t)
    sents = re.split(r"(?<=[。；])", t)
    return "".join(s for s in sents if s and not CUE.search(s))
