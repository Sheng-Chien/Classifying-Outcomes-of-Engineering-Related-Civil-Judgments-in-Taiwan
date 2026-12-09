"""figs_v8_flow.py：論文圖 3.2–3.6（子系統流程圖與融合模型架構圖）
執行：python figs_v8_flow.py <輸出資料夾>
圖 3.6 之維度與參數量取自 03_深度學習/model_summary.py（torchinfo）之輸出。"""
import sys, os, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family': 'Noto Sans CJK TC', 'font.size': 10, 'savefig.dpi': 300,
                     'savefig.bbox': 'tight', 'savefig.facecolor': 'white'})
OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
os.makedirs(OUT, exist_ok=True)
C = dict(blue=('#4a78b5', '#edf2fa'), gold=('#b8893f', '#fbf5ea'), green=('#5f9a52', '#eef6ec'),
         red=('#b56a6a', '#faeeee'), grey=('#8a8984', '#f4f4f2'), purple=('#7d68a8', '#f1eef8'))

def canvas(w, h, W, H):
    fig, ax = plt.subplots(figsize=(w, h)); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off'); return fig, ax

def box(ax, x, y, w, h, title, body='', col='blue', dashed=False, fs=10.5, bs=8.8):
    ec, fc = C[col]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.2,rounding_size=0.8', ec=ec, fc=fc,
                                lw=1.4, ls='--' if dashed else '-'))
    if body:
        ax.text(x + w / 2, y + h - 1.6, title, ha='center', va='top', fontsize=fs, weight='bold')
        ax.text(x + w / 2, y + h - 1.6 - fs * 0.19 - 0.9, body, ha='center', va='top', fontsize=bs, linespacing=1.45)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha='center', va='center', fontsize=fs, weight='bold')

def arrow(ax, x1, y1, x2, y2, text='', col='#4a6fa5', ls='-', side='right'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='-|>', color=col, lw=1.3, ls=ls, shrinkA=0, shrinkB=0))
    if text:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx + (0.8 if side == 'right' else -0.8), my, text, fontsize=8.3, color='#444',
                ha='left' if side == 'right' else 'right', va='center')

def save(fig, name):
    fig.savefig(os.path.join(OUT, name)); plt.close(fig)

# ---------------- 圖 3.2 資料蒐集與樣本篩選 ----------------
fig, ax = canvas(10, 9.6, 100, 96)
box(ax, 28, 86, 44, 8.5, '資料來源', '司法院法學資料檢索系統；自撰爬蟲以「工程款」全文檢索\n依裁判日期由新到舊連續蒐集 300 筆（2026/1/20–2/13）', 'blue')
arrow(ax, 50, 86, 50, 82.5)
steps = [('步驟 0　原始檢索結果', '300', None),
         ('步驟 1　判決結果可歸類', '252', '排除 50 筆無法歸類者\n（全文稽核後補回 2 筆）'),
         ('步驟 2　排除程序性案件', '189', '支付命令、本票裁定、\n強制執行等 63 筆'),
         ('步驟 3　排除非民事工程案件', '134', '刑事、借貸、買賣、委任及\n看不出工程內容者 55 筆'),
         ('步驟 4　排除裁定', '95', '補繳裁判費、移送管轄、\n駁回上訴等 39 筆'),
         ('步驟 5　排除非實體判決', '90', '發回更審 3 筆、\n再審之訴 2 筆')]
y = 74
for k, (t, n, ex) in enumerate(steps):
    box(ax, 30, y, 40, 8, f'{t}\n剩餘 {n} 筆', '', 'gold', fs=10)
    if ex:
        box(ax, 76, y + 0.4, 23, 7.2, ex, '', 'grey', fs=8.6)
        arrow(ax, 70, y + 4, 76, y + 4, col='#8a8984')
    if k < len(steps) - 1:
        arrow(ax, 50, y, 50, y - 3.5)
    y -= 11.5
# 補抓全文
box(ax, 1, 46, 24, 26, '官方 API 補抓', '司法院資料開放平臺\n\n① 161 筆補抓全文\n② 64 筆補抓判決書開頭\n　（確認文書類型、當事人）\n③ 138 筆完整全文\n　（步驟 1 排除 50 筆＋\n　原主分析 88 筆）', 'purple', bs=8.6)
arrow(ax, 25, 59, 30, 59, col='#7d68a8', ls='--')
arrow(ax, 25, 50, 30, 50, col='#7d68a8', ls='--')
box(ax, 1, 2, 30, 13, '同案重複檢查', '比對當事人與引用之原審案號\n未發現同一爭議之上下審判決\n（2 對同公司、爭議不同）', 'green', bs=8.6)
box(ax, 36, 2, 30, 13, '主分析樣本 90 筆', '敗訴 25｜部分勝訴 39｜全勝 26\n多數類別基準 43.3%\n全文 32 筆、理由末段 58 筆', 'green', bs=8.6)
arrow(ax, 50, 16.5, 50, 15)
arrow(ax, 36, 8.5, 31, 8.5, col='#5f9a52')
save(fig, 'fig3_2_sampling.png')

# ---------------- 圖 3.3 標註、判定與驗證 ----------------
fig, ax = canvas(10, 9.4, 100, 94)
box(ax, 2, 80, 45, 12, '輸入', '判決書（主文、原告主張段落、全文）\n判定規則（表 3.4）', 'blue')
box(ax, 53, 80, 45, 12, '判定項目', '判決結果標籤（依主文）\n特徵 F1–F8（依判決內容）', 'blue')
arrow(ax, 25, 80, 25, 74.5); arrow(ax, 75, 80, 75, 74.5)
box(ax, 2, 60, 45, 14, '第一份標註：Claude', '依規則逐筆閱讀判定，並記錄判定依據\n標籤以程式讀主文、上訴審逐筆閱讀\n作者檢視後採用，作為原始判定（90 筆）', 'gold')
box(ax, 53, 60, 45, 14, '第二份標註：ChatGPT（盲標）', '只給說明頁、規則頁與空白標註表\n不提供第一份結果；另填「把握程度」\n原主分析 88 筆', 'gold')
arrow(ax, 25, 60, 42, 53.5); arrow(ax, 75, 60, 58, 53.5)
box(ax, 30, 44, 40, 9.5, '逐欄比對', '一致率與 Cohen’s Kappa（表 3.6）', 'grey')
arrow(ax, 38, 44, 22, 37.5, '兩份一致', side='left'); arrow(ax, 62, 44, 78, 37.5, '兩份不一致 29 筆')
box(ax, 2, 25, 40, 12.5, '直接採用', '標籤、審級全部一致\n其餘欄位一致者沿用\n（未再逐筆人工複核）', 'grey')
box(ax, 58, 25, 40, 12.5, '作者逐筆閱讀判決書裁決', '請求類型 12、工程類型 14、當事人 3\n16 筆改採第二份、13 筆維持原判定\n裁決依據保留於資料檔', 'red')
arrow(ax, 22, 25, 40, 18.5); arrow(ax, 78, 25, 60, 18.5)
box(ax, 28, 7, 44, 11.5, '定稿資料集（90 筆）', '判決結果標籤＋F1–F8＋起訴請求金額\n供主線 A、主線 B 與第 3.6 節使用', 'green')
box(ax, 75, 1, 24, 15.5, '法律專家盲測', '執業律師、30 筆\n分層抽樣、不給答案\n標籤一致 90%\nκ = 0.85\n（第 4.10.6 節）', 'purple', bs=8.4, fs=9.5)
arrow(ax, 72, 10, 75, 10, col='#7d68a8')
save(fig, 'fig3_3_annotation.png')

# ---------------- 圖 3.4 特徵編碼與文本版本 ----------------
fig, ax = canvas(10, 8.6, 100, 86)
box(ax, 30, 75, 40, 9, '定稿資料集（90 筆）', '結構化欄位＋判決書文字', 'green')
arrow(ax, 40, 75, 24, 69); arrow(ax, 60, 75, 76, 69)
ax.text(24, 70.5, '結構化特徵', ha='center', fontsize=10.5, weight='bold', color='#2d4a7a')
ax.text(76, 70.5, '判決書文字', ha='center', fontsize=10.5, weight='bold', color='#8a5a12')
box(ax, 2, 50, 44, 18, '編碼', '名目類別（F2、F3、F4、F8）→ one-hot\n有順序者（F1、F6、F7）→ 序位，縮放至 0–1\nF5 → 二元\n全部特徵 20 維', 'blue')
arrow(ax, 24, 50, 24, 44.5)
box(ax, 2, 30, 44, 14.5, '依取得時點篩選', '刪去 F5（訴訟中）與 F7（判決後）\nF6 改用不含鑑定條件之版本\n→ 嚴格訴前特徵集 18 維', 'blue')
arrow(ax, 24, 30, 24, 24.5)
box(ax, 2, 4, 44, 20.5, '模型輸入（結構化）', '主線 A：四種傳統模型\n融合模型：結構化分支\n2×2 實驗：爬蟲欄位 vs 逐筆欄位\n\n欄位順序見第 3.8 節', 'green')
box(ax, 54, 54, 44, 14, '前處理', '去除文末附表、附件等金額明細\n截至 3,000 字；送入模型時\n截斷或補齊為 800 字', 'gold')
arrow(ax, 76, 54, 76, 49.5)
box(ax, 54, 30, 44, 19.5, '三個文本版本', '原始文本：分析用文本（含主文或理由結論）\n遮蔽版：刪除主文區塊與結論句\n原告主張：判決書「原告主張」段落\n（起訴時可得、經法院整理）', 'gold', bs=8.6)
arrow(ax, 66, 30, 62, 24.5); arrow(ax, 86, 30, 90, 24.5)
box(ax, 50, 4, 24, 20.5, '字元級序列', '不斷詞；每個字一個代碼\n詞彙表 1,781 字\n嵌入層隨機初始化\n→ 三種深度模型', 'gold', bs=8.4, fs=10)
box(ax, 76, 4, 23, 20.5, 'TF-IDF', '字元 1–3 字片段\nmin_df = 2\nsublinear tf\n只用訓練折建表\n→ 邏輯斯迴歸', 'gold', bs=8.4, fs=10)
save(fig, 'fig3_4_encoding.png')

# ---------------- 圖 3.5 訓練與驗證 ----------------
fig, ax = canvas(10, 9.2, 100, 92)
box(ax, 22, 81, 56, 9, '模型輸入', '結構化特徵（18 維）／判決書文字／兩者並用（融合模型）', 'green')
arrow(ax, 50, 81, 50, 77.5)
ax.add_patch(FancyBboxPatch((2, 40), 96, 37, boxstyle='round,pad=0.2,rounding_size=1', ec='#9fb4d4', fc='#f7f9fd', lw=1))
ax.text(4, 75.8, '外層：重複分層五折 × 2（共 10 個測試折）；深度學習另跑三組種子 42、43、44', fontsize=9.8, weight='bold', color='#2d4a7a', va='top')
box(ax, 5, 50, 41, 20, '訓練折（約 72 筆）', '傳統模型：內層分層五折網格搜尋\n（範圍見第 3.4.2 節）\n深度學習：再切 15% 作驗證子集\n提早停止（耐心值 6）\n類別權重依訓練折內樣本數倒數', 'blue', bs=8.5)
box(ax, 54, 50, 41, 20, '測試折（約 18 筆）', '不參與選參數與提早停止\n只在最後預測時使用一次\n\n每筆案件在每次重複中\n各得到一次樣本外預測', 'red', bs=8.5)
arrow(ax, 46, 60, 54, 60)
ax.text(50, 61.5, '選定設定', ha='center', fontsize=8.3, color='#444')
box(ax, 5, 42, 90, 6, '合併 90 筆樣本外預測 → 計算指標 → 各次重複取平均', '', 'grey', fs=9.5)
arrow(ax, 50, 40, 50, 36.5)
box(ax, 2, 18, 30, 18.5, '評估指標', '準確率、Macro-F1\nBalanced Accuracy\n各類別精確率、召回率\n巨集平均特異度\n基準：多數類別 43.3%', 'gold', bs=8.4)
box(ax, 35, 18, 30, 18.5, '統計推論', '拔靴法 2,000 次（95% CI）\n標籤置換檢定 150 次\n配對符號翻轉 10,000 次\nHolm 多重比較校正', 'gold', bs=8.4)
box(ax, 68, 18, 30, 18.5, '預測力來源之檢驗', '標籤 × 特徵 2×2 實驗\n結論句遮蔽與等長對照\n融合策略消融\n規則式與 TF-IDF 基準線', 'gold', bs=8.4)
for xx in (17, 50, 83): arrow(ax, 50, 36.5, xx, 36.5) if False else None
ax.plot([17, 83], [37.5, 37.5], color='#4a6fa5', lw=1.3)
for xx in (17, 50, 83): arrow(ax, xx, 37.5, xx, 36.5)
box(ax, 22, 2, 56, 11, '結果解讀', '比較是否高於多數類別基準與隨機；\n文本模型以遮蔽前後之差異判斷是否讀到答案', 'green', bs=8.6)
for xx in (17, 50, 83): arrow(ax, xx, 18, 50, 13)
save(fig, 'fig3_5_training.png')

# ---------------- 圖 3.6 融合模型架構 ----------------
fig, ax = canvas(10, 8.4, 100, 84)
def layer(x, y, w, h, name, shape, params='', col='blue'):
    ec, fc = C[col]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.15,rounding_size=0.6', ec=ec, fc=fc, lw=1.3))
    ax.text(x + w / 2, y + h * 0.66, name, ha='center', va='center', fontsize=9.4, weight='bold')
    ax.text(x + w / 2, y + h * 0.28, shape + (f'　參數 {params}' if params else ''), ha='center', va='center', fontsize=8.2, color='#333')
ax.text(27, 82, '文本分支（TextCNN）', ha='center', fontsize=10.5, weight='bold', color='#2d4a7a')
ax.text(82, 82, '結構化分支', ha='center', fontsize=10.5, weight='bold', color='#2d6a2d')
layer(5, 72, 44, 7, '輸入：字元代碼序列', '(B, 800)', '', 'grey')
arrow(ax, 27, 72, 27, 69.5)
layer(5, 62, 44, 7.5, 'Embedding(1,781 → 100)', '(B, 800, 100)', '178,100')
arrow(ax, 27, 62, 27, 59.5)
for k, (ks, pr) in enumerate([(3, '19,264'), (4, '25,664'), (5, '32,064')]):
    layer(2 + k * 16.5, 49, 15.5, 10.5, f'Conv1d k={ks}\n＋ReLU', '(B, 64, L)', '', 'blue')
    ax.text(9.75 + k * 16.5, 47.6, f'參數 {pr}', ha='center', fontsize=7.8, color='#333')
    arrow(ax, 9.75 + k * 16.5, 46.7, 9.75 + k * 16.5, 43.8)
layer(2, 36.5, 48.5, 7.3, '全域最大池化 × 3，串接，Dropout(0.4)', '(B, 192)', '', 'blue')
layer(66, 72, 32, 7, '輸入：結構化特徵', '(B, 18)', '', 'grey')
arrow(ax, 82, 72, 82, 69.5)
layer(66, 62, 32, 7.5, 'Linear(18 → 32)', '(B, 32)', '608', 'green')
arrow(ax, 82, 62, 82, 59.5)
layer(66, 52, 32, 7.5, 'ReLU ＋ Dropout(0.3)', '(B, 32)', '', 'green')
arrow(ax, 26, 36.5, 45, 31.3); arrow(ax, 82, 52, 55, 31.3)
layer(30, 24, 40, 7.3, '串接（Concatenate）', '(B, 224) = 192 + 32', '', 'gold')
arrow(ax, 50, 24, 50, 21.6)
layer(30, 14.3, 40, 7.3, 'Dropout(0.4) → Linear(224 → 112) → ReLU', '(B, 112)', '25,200', 'gold')
arrow(ax, 50, 14.3, 50, 11.9)
layer(30, 4.6, 40, 7.3, 'Dropout(0.4) → Linear(112 → 3) → softmax', '(B, 3)：敗訴／部分勝訴／全勝', '339', 'red')
ax.text(73, 9.5, '損失：類別加權交叉熵\n最佳化：AdamW（lr 0.001）\n兩分支同時訓練', fontsize=8.4, va='center', color='#333')
ax.text(1, 0.6, '註：B 為批次大小；L 為卷積後序列長度（約 800）。維度與參數量取自 torchinfo（model_summary.py）；全模型 281,818 個參數，\n其中文本卷積網路原有的分類層（192 → 3，579 個參數）在融合模型中未使用。', fontsize=7.8, color='#555', va='bottom')
save(fig, 'fig3_6_fusion.png')
print('done')
