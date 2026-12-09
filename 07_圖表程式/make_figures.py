# -*- coding: utf-8 -*-
"""make_figures.py：繪製論文圖 3.1 與圖 4.1–4.7。
先於 05_結果檔 執行 compute_thesis_numbers.py 產生 thesis_numbers.pkl，再執行：
  python make_figures.py ../05_結果檔/thesis_numbers.pkl ./
需 matplotlib 與 Noto Sans CJK TC 字型。"""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family': 'Noto Sans CJK TC', 'font.size': 10, 'axes.unicode_minus': False,
  'axes.edgecolor': '#8a8984', 'axes.linewidth': 0.8, 'xtick.color': '#52514e', 'ytick.color': '#52514e',
  'axes.labelcolor': '#2b2b2a', 'text.color': '#2b2b2a', 'axes.spines.top': False, 'axes.spines.right': False,
  'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.facecolor': 'white'})
B = '#2a78d6'; O = '#eb6834'; G = '#8a8984'; GR = '#3a9a5b'; GRID = '#e4e3df'
R = pd.read_pickle(sys.argv[1]); OUT = sys.argv[2]
base = R['major']
def grid(ax, axis='y'): ax.grid(axis=axis, color=GRID, lw=0.6); ax.set_axisbelow(True)
def baseline(ax, x):
    ax.axhline(base, color=G, ls='--', lw=1); ax.text(x, base, f'多數類別\n基準 {base:.3f}', ha='left', va='center', fontsize=8.5, color='#52514e', clip_on=False)

# ---------- 圖 3.1 研究架構 ----------
fig, ax = plt.subplots(figsize=(10.5, 7.4)); ax.set_xlim(0, 100); ax.set_ylim(0, 74); ax.axis('off')
def box(x, y, w, h, title, body, ec, fc='white', fs=10.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.25,rounding_size=0.8', ec=ec, fc=fc, lw=1.4))
    ax.text(x + w / 2, y + h - 2.2, title, ha='center', va='top', fontsize=fs, weight='bold')
    ax.text(x + w / 2, y + h - 5.6, body, ha='center', va='top', fontsize=8.6, linespacing=1.45)
def arrow(x1, y1, x2, y2): ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='-|>', color='#4a6fa5', lw=1.4))
ax.add_patch(FancyBboxPatch((0.5, 58), 99, 15.5, boxstyle='round,pad=0.2,rounding_size=1', ec='#9fb4d4', fc='#edf2fa', lw=1))
ax.text(1.5, 72.6, '第一階段：既有因素框架（引用 Alqaisi 等，2024；本研究未重複執行）', fontsize=10.5, weight='bold', color='#2d4a7a', va='top')
for k, (t, b) in enumerate([('資料收集', 'Westlaw／LexisNexis\n美國三州工程判決'), ('初步案件分析', '代表性案件\n歸納 13 項因素'), ('因素整併', '依法律意義\n整併為 7 大類'), ('專家問卷', '16 位專家\n一致性與信度檢驗')]):
    box(2 + k * 24.5, 59, 21.5, 10.5, t, b, '#7f9cc8')
    if k < 3: arrow(23.8 + k * 24.5, 64.2, 26.3 + k * 24.5, 64.2)
arrow(50, 58, 50, 55.6)
ax.add_patch(FancyBboxPatch((0.5, 0.5), 99, 54.5, boxstyle='round,pad=0.2,rounding_size=1', ec='#d8b88a', fc='#fbf6ee', lw=1))
ax.text(1.5, 53.8, '第二階段：台灣工程民事判決之本土量化驗證（本研究）', fontsize=10.5, weight='bold', color='#8a5a12', va='top')
for k, (t, b) in enumerate([('資料蒐集', '司法院裁判書系統\n「工程款」全文檢索\n連續蒐集 300 筆'),
                            ('樣本篩選與稽核', '300→252→189→134→95\n→90 筆民事工程實體判決\n（步驟 1 稽核補回 2 筆）'),
                            ('逐筆判定', '標籤依主文；F1–F8 依判決內容\nF3 依原告主張、F6 依起訴金額\n語言模型輔助檢查，作者裁決'),
                            ('資料品質比對', '自動擷取與逐筆判定之差異\n擷取錯誤是否造成誤刪')]):
    box(2 + k * 24.5, 36.5, 21.5, 14, t, b, '#c9a06a')
    if k < 3: arrow(23.8 + k * 24.5, 43.5, 26.3 + k * 24.5, 43.5)
box(1.8, 17.5, 30.5, 13.5, '主線 A：結構化特徵模型', '嚴格訴前特徵集（F1、F2、F3、F4、F6、F8）\n決策樹／隨機森林／類神經網路／支援向量機\n巢狀交叉驗證（重複分層五折）', '#8fb37f', '#eef5ea')
box(34.8, 17.5, 30.4, 13.5, '主線 B：判決結果分類', '判決書文本（文本卷積網路、雙向長短期\n記憶網路、轉換器編碼器）及融合模型\n屬判決後資訊，不作訴前預測', '#8aa5d0', '#ebf1fa')
box(67.7, 17.5, 30.5, 13.5, '預測力來源之檢驗', '標籤 × 特徵 2×2 實驗\n結論句遮蔽與原告主張文本\n融合策略消融；規則式與 TF-IDF 基準線', '#c98a8a', '#faeeee')
for xx in (17, 50, 83): arrow(50, 36.3, xx, 31.3)
box(15, 2.2, 70, 11.5, '評估與檢定', 'Macro-F1、Balanced Accuracy、95% 信賴區間（逐案拔靴）；標籤置換檢定；\n配對置換檢定（Holm 校正）；排列重要性；機率校準', '#a9a9a9')
for xx in (17, 50, 83): arrow(xx, 17.3, 50, 13.9)
fig.savefig(OUT + 'fig3_1.png'); plt.close(fig)

# ---------- 圖 4.1 ----------
mis = R['mis']; n = R['mis_n']; items = list(mis); vals = [mis[k] for k in items]; order = np.argsort(vals)
fig, ax = plt.subplots(figsize=(6.0, 3.0)); yy = np.arange(len(items))
ax.barh(yy, [vals[i] / n * 100 for i in order], color=B, height=0.6); ax.set_yticks(yy, [items[i] for i in order])
for k, i in enumerate(order): ax.text(vals[i] / n * 100 + 1, k, f'{vals[i] / n * 100:.1f}%（{vals[i]} 筆）', va='center', fontsize=9)
ax.set_xlim(0, 100); ax.set_xlabel('與逐筆判定不一致之比例（%）'); grid(ax, 'x')
fig.savefig(OUT + 'fig4_1.png'); plt.close(fig)

# ---------- 圖 4.2 ----------
MN = ['DT', 'RF', 'NN', 'SVM']; ML = ['決策樹', '隨機森林', '類神經網路', '支援向量機']
fig, ax = plt.subplots(figsize=(6.0, 3.2)); x = np.arange(4)
for off, fs, c, lab, mk in [(-0.13, 'pre_filing', B, '嚴格訴前特徵集', 'o'), (0.13, 'all', O, 'F1–F8 全部特徵', 's')]:
    d = [R['ml'][f'{fs}|{m}'] for m in MN]; m = [v['acc'] for v in d]
    ax.errorbar(x + off, m, yerr=[[v['acc'] - v['acc_ci'][0] for v in d], [v['acc_ci'][1] - v['acc'] for v in d]], fmt=mk, color=c, ms=6, capsize=3, lw=1.5, label=lab)
baseline(ax, 3.55); ax.axhline(1 / 3, color=G, ls=':', lw=1); ax.text(3.55, 0.333, '隨機猜測\n0.333', ha='left', va='center', fontsize=8.5, color='#52514e', clip_on=False)
ax.set_xlim(-0.45, 3.45); ax.set_xticks(x, ML); ax.set_ylim(0.15, 0.65); ax.set_ylabel('準確率（95% 信賴區間）'); grid(ax)
ax.legend(frameon=False, loc='upper left', ncol=2, fontsize=9)
fig.savefig(OUT + 'fig4_2.png'); plt.close(fig)

# ---------- 圖 4.3 ----------
imp = R['imp']['permutation_macro_f1']
names = {'F1': 'F1 審級', 'F2': 'F2 請求類型', 'F3': 'F3 爭議原因', 'F4': 'F4 工程類型', 'F6': 'F6 案件規模', 'F8': 'F8 當事人類型'}
ks = sorted(imp, key=lambda k: imp[k]['mean'])
fig, ax = plt.subplots(figsize=(6.0, 3.0)); yy = np.arange(len(ks))
ax.barh(yy, [imp[k]['mean'] for k in ks], xerr=[imp[k]['sd'] for k in ks], color=B, height=0.55, error_kw=dict(ecolor='#52514e', lw=1, capsize=3))
ax.axvline(0, color='#52514e', lw=0.8); ax.set_yticks(yy, [names[k] for k in ks]); ax.set_xlabel('Macro-F1 下降量（平均 ± 標準差，10 次評估）'); grid(ax, 'x')
fig.savefig(OUT + 'fig4_3.png'); plt.close(fig)

# ---------- 圖 4.4 2×2 ----------
T = R['tbt']; cells = [('程式標籤|爬蟲欄位', '爬蟲標籤\n＋爬蟲特徵'), ('程式標籤|逐筆判定', '爬蟲標籤\n＋逐筆特徵'), ('主文判定|爬蟲欄位', '主文標籤\n＋爬蟲特徵'), ('主文判定|逐筆判定', '主文標籤\n＋逐筆特徵')]
fig, ax = plt.subplots(figsize=(6.0, 3.3)); x = np.arange(4)
acc = [T[k]['s']['acc'] for k, _ in cells]; lo = [T[k]['s']['acc'] - T[k]['s']['acc_ci'][0] for k, _ in cells]; hi = [T[k]['s']['acc_ci'][1] - T[k]['s']['acc'] for k, _ in cells]
cols = [O if T[k]['perm']['p_macro_f1'] < 0.05 else B for k, _ in cells]
ax.bar(x, acc, color=cols, width=0.55, yerr=[lo, hi], error_kw=dict(ecolor='#52514e', lw=1, capsize=3))
for i, (k, _) in enumerate(cells): ax.text(i, max(T[k]['s']['acc_ci'][1], T[k]['base']) + 0.02, f"{acc[i]:.3f}\np = {T[k]['perm']['p_macro_f1']:.3f}", ha='center', va='bottom', fontsize=8.5)
for i, (k, _) in enumerate(cells): ax.hlines(T[k]['base'], i - 0.33, i + 0.33, color='#2b2b2a', ls='--', lw=1)
ax.text(3.45, T[cells[3][0]]['base'] - 0.06, '虛線：各情境之\n多數類別基準', fontsize=8.5, va='center', color='#52514e')
ax.set_xticks(x, [l for _, l in cells]); ax.set_ylim(0, 0.9); ax.set_ylabel('準確率（95% 信賴區間）'); grid(ax)
fig.savefig(OUT + 'fig4_4.png'); plt.close(fig)

# ---------- 圖 4.5 DL ----------
DM = [('cnn', '文本卷積\n網路'), ('lstm', '雙向長短期\n記憶網路'), ('transformer', '轉換器\n編碼器'), ('fusion', '融合模型'), ('structured_rf', '結構化\n基準線')]
fig, ax = plt.subplots(figsize=(6.0, 3.2)); x = np.arange(len(DM))
d = [R['dl'][f'pre_filing|{m}'] for m, _ in DM]
ax.errorbar(x, [v['acc'] for v in d], yerr=[[v['acc'] - v['acc_ci'][0] for v in d], [v['acc_ci'][1] - v['acc'] for v in d]], fmt='o', color=B, ms=6, capsize=3, lw=1.5)
baseline(ax, len(DM) - 0.45); ax.set_xticks(x, [l for _, l in DM]); ax.set_xlim(-0.5, len(DM) - 0.5); ax.set_ylim(0.2, 0.9); ax.set_ylabel('準確率（95% 信賴區間）'); grid(ax)
fig.savefig(OUT + 'fig4_5.png'); plt.close(fig)

# ---------- 圖 4.6 遮蔽與消融 ----------
A = R['ab']; TV = [('raw', '原始文本'), ('masked', '遮蔽結論句'), ('plaintiff', '原告主張')]
MM = [('text_cnn', '純文本 TextCNN', B, 'o'), ('fusion_early', '早期融合', O, 's'), ('fusion_late', '晚期融合', GR, '^')]
fig, ax = plt.subplots(figsize=(6.4, 3.4)); x = np.arange(3)
for j, (k, lab, c, mk) in enumerate(MM):
    v = [A[f'{tv}|{k}'] for tv, _ in TV]; off = (j - 1) * 0.17
    ax.errorbar(x + off, [a['acc'] for a in v], yerr=[[a['acc'] - a['acc_ci'][0] for a in v], [a['acc_ci'][1] - a['acc'] for a in v]], fmt=mk, color=c, ms=6, capsize=3, lw=1.4, label=lab)
rf = A['structured_rf']; ax.axhspan(rf['acc_ci'][0], rf['acc_ci'][1], color='#d9d8d3', alpha=0.45, lw=0)
ax.text(2.48, rf['acc'], f"純結構化隨機森林\n{rf['acc']:.3f}（灰帶為 95% CI）", fontsize=8.2, va='center', color='#52514e', clip_on=False)
ax.axhline(base, color=G, ls='--', lw=1)
ax.text(-0.45, base + 0.012, f'多數類別基準 {base:.3f}', fontsize=8.2, color='#52514e')
ax.set_xticks(x, [l for _, l in TV]); ax.set_xlim(-0.5, 2.4); ax.set_ylim(0.2, 0.9); ax.set_ylabel('準確率（95% 信賴區間）'); grid(ax)
ax.legend(frameon=False, loc='upper right', fontsize=8.5)
fig.savefig(OUT + 'fig4_7.png'); plt.close(fig)

# ---------- 圖 4.6 混淆矩陣比例 ----------
CM = R['cm']; nm = [('cnn', '文本卷積網路'), ('fusion', '融合模型'), ('structured_rf', '結構化基準線')]; L = ['敗訴', '部分', '全勝']
fig, axs = plt.subplots(1, 3, figsize=(8.4, 2.9))
for ax, (k, t) in zip(axs, nm):
    m = CM[k] / CM[k].sum(1, keepdims=True); ax.imshow(m, cmap='Blues', vmin=0, vmax=1)
    for a in range(3):
        for b in range(3): ax.text(b, a, f'{m[a, b] * 100:.0f}%', ha='center', va='center', fontsize=9, color='white' if m[a, b] > 0.55 else '#2b2b2a')
    ax.set_xticks(range(3), L); ax.set_yticks(range(3), L); ax.set_title(t, fontsize=10); ax.set_xlabel('預測')
    for s in ax.spines.values(): s.set_visible(False)
axs[0].set_ylabel('實際')
fig.savefig(OUT + 'fig4_6.png'); plt.close(fig)
print('figs ok')
