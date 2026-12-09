"""figs_v8_results.py：論文圖 4.8（學習曲線）
執行：python figs_v8_results.py ../02_傳統機器學習/revision_results_v8.json <輸出資料夾>"""
import sys, os, json, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'Noto Sans CJK TC', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#8a8984', 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.facecolor': 'white'})
R = json.load(open(sys.argv[1], encoding='utf8')); OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
L = R['D_learning_curve']; ns = sorted(int(k) for k in L['tfidf_raw'])
fig, ax = plt.subplots(figsize=(7.2, 4.2))
for key, lab, col, mk in [('tfidf_raw', 'TF-IDF＋邏輯斯迴歸（原始文本）', '#2a78d6', 'o'),
                          ('structured_RF', '隨機森林（嚴格訴前特徵集）', '#eb6834', 's')]:
    m = [L[key][str(n)]['acc_mean'] for n in ns]; s = [L[key][str(n)]['acc_sd'] for n in ns]
    ax.errorbar(ns, m, yerr=s, color=col, marker=mk, capsize=3, lw=1.6, label=lab)
    for n, v in zip(ns, m): ax.text(n + 1.3, v + 0.012, f'{v:.2f}', ha='left', fontsize=8.5, color=col)
ax.plot(ns, [L['tfidf_raw'][str(n)]['baseline'] for n in ns], color='#8a8984', ls='--', lw=1, label='多數類別基準')
ax.set_xticks(ns); ax.set_xlabel('訓練與評估所用之樣本數（自 90 筆分層抽樣，各 20 次）'); ax.set_ylabel('準確率')
ax.set_ylim(0.15, 0.85); ax.grid(axis='y', color='#e4e3df', lw=0.6); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=8.8, loc='upper left')
fig.savefig(os.path.join(OUT, 'fig4_8_learning_curve.png')); plt.close(fig); print('done')
