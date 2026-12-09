"""彙整論文第三至五章所用之數值（v6）。
點估計＝各次重複之 90 筆樣本外預測指標平均；95% CI＝逐案拔靴 2000 次；
模型間比較＝逐案正確率差之 sign-flip 置換檢定 10,000 次，Holm 校正。
用法（於 05_結果檔 資料夾內）：
  python compute_thesis_numbers.py local_results_v6.json . thesis_numbers.pkl"""
import sys, os, json, glob, re
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, confusion_matrix
PK = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '02_傳統機器學習')
LOCF, CD = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
sys.path.insert(0, PK); cwd = os.getcwd(); os.chdir(PK)
import sample_filters as sf
from build_features import f6_from_amounts, use_crawler_columns
ST = sf.load_stages(verbose=False); os.chdir(cwd)
s5 = ST['s5_merits'].reset_index(drop=True)
LOC = json.load(open(LOCF, encoding='utf-8'))
R = {}

def _cm_metrics(y, P, w):
    # P: runs x n ; w: n weights (counts). returns mean over runs of acc, macroF1, BA
    out = []
    for p in P:
        cm = np.bincount(3 * y + p, weights=w, minlength=9).reshape(3, 3)
        tp = np.diag(cm); rs = cm.sum(1); cs = cm.sum(0); tot = cm.sum()
        rec = np.divide(tp, rs, out=np.zeros(3), where=rs > 0); prec = np.divide(tp, cs, out=np.zeros(3), where=cs > 0)
        f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(3), where=(prec + rec) > 0)
        ba = rec[rs > 0].mean()
        out.append((tp.sum() / tot, f1.mean(), ba, f1))
    return out
def summ(y, P, B=2000):
    y = np.asarray(y); P = np.asarray(P); n = len(y)
    base = _cm_metrics(y, P, np.ones(n))
    a, m, b = [np.mean([o[k] for o in base]) for k in range(3)]; pc = np.mean([o[3] for o in base], axis=0)
    rng = np.random.RandomState(0); bs = []
    for _ in range(B):
        w = np.bincount(rng.randint(0, n, n), minlength=n).astype(float)
        o = _cm_metrics(y, P, w); bs.append([np.mean([x[k] for x in o]) for k in range(3)])
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    return dict(acc=a, acc_ci=(lo[0], hi[0]), mf=m, mf_ci=(lo[1], hi[1]), ba=b, ba_ci=(lo[2], hi[2]), f1=pc)
def holm(ps):
    k = len(ps); o = np.argsort(ps); adj = np.empty(k); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (k - r) * ps[i])); adj[i] = run
    return adj
def paired(y, Pa, Pb):
    ca = (np.asarray(Pa) == y).mean(0); cb = (np.asarray(Pb) == y).mean(0); d = cb - ca; n = len(d)
    rng = np.random.RandomState(0); bs = [d[rng.randint(0, n, n)].mean() for _ in range(2000)]
    s = np.random.RandomState(0).choice([-1, 1], size=(10000, n)); null = (s * d).mean(1)
    p = (np.sum(np.abs(null) >= abs(d.mean())) + 1) / 10001
    return dict(a=ca.mean(), b=cb.mean(), d=d.mean(), ci=tuple(np.percentile(bs, [2.5, 97.5])), p=p,
                bwin=int((d > 0).sum()), awin=int((d < 0).sum()))
def pairs(y, D, prs):
    out = [paired(y, D[a], D[b]) for a, b in prs]; adj = holm(np.array([o['p'] for o in out]))
    for o, q, (a, b) in zip(out, adj, prs): o['holm'] = q; o['A'] = a; o['B'] = b
    return out

# ---------- 樣本 ----------
R['n'] = len(s5); R['cls'] = s5['label'].value_counts().sort_index().tolist()
R['major'] = max(R['cls']) / len(s5)
R['level'] = s5['審級'].value_counts().to_dict(); R['party'] = s5['當事人類型'].value_counts().to_dict()
R['f4'] = s5['工程類型'].value_counts().to_dict(); R['f2'] = s5['案件類型'].value_counts().to_dict(); R['f3'] = s5['爭議類型'].value_counts().to_dict()
z = s5['依據_判決理由'].astype(str).map(lambda x: re.sub(r'\s+', '', x))
s5['fulltext'] = z.map(lambda x: bool(re.search(r'(民事|刑事)(簡易)?判決', x[:80])))
R['n_full'] = int(s5['fulltext'].sum()); R['n_tail'] = R['n'] - R['n_full']
f6n = pd.Series(f6_from_amounts(s5, False)).map({0.0: '小型', 0.5: '中型', 1.0: '大型'})
R['f6'] = f6n.value_counts().to_dict()
# ---------- 表 4.1：88 筆具爬蟲標籤者 ----------
b = s5[s5['程式標籤'].notna()].copy(); f6b = f6n[b.index]
def g3(v): v = str(v); return '瑕疵' if '瑕疵' in v else ('工期延誤' if ('延誤' in v or '工期' in v) else '其他')
def g4(v): v = str(v); return '建築' if '建築' in v else ('裝修' if '裝修' in v else '其他')
mis = {'判決結果標籤': (b['程式標籤'] != b['label']).sum(),
       'F1 審級': (b['審級_原爬蟲'] != b['審級']).sum(),
       'F2 請求類型': (b['案件類型_原爬蟲'] != b['案件類型']).sum(),
       'F3 爭議原因': (b['爭議類型_原爬蟲'].map(g3) != b['爭議類型'].map(g3)).sum(),
       'F4 工程類型': (b['工程類型_原爬蟲'].map(g4) != b['工程類型'].map(g4)).sum(),
       'F6 案件規模': (pd.Series(f6_from_amounts(use_crawler_columns(b), False)).values != f6_from_amounts(b, False)).sum(),
       'F8 當事人類型': (b['當事人類型_原爬蟲'] != b['當事人類型']).sum()}
R['mis'] = {k: int(v) for k, v in mis.items()}; R['mis_n'] = len(b)
R['f6_unknown'] = int(b['案件規模複雜度'].isna().sum() + (b['案件規模複雜度'] == '未知').sum())
R['label_agree'] = float((b['程式標籤'] == b['label']).mean())
# ---------- 傳統機器學習 ----------
y = np.array(LOC['main']['pre_filing|RF']['y'])
assert (y == s5['label'].values).all()
ML = {}
for k, v in LOC['main'].items():
    if 'perm' in k: continue
    ML[k] = summ(y, v['oof_pred'])
R['ml'] = ML; R['perm'] = {fs: LOC['main'][f'{fs}|perm'] for fs in ['pre_filing', 'all']}
R['imp'] = LOC['importance_pre_filing']
R['tbt'] = {k: dict(n=v['n'], base=v['baseline'], s=summ(v['y'], v['oof_pred']), perm=v['perm']) for k, v in LOC['two_by_two'].items()}
R['fix'] = LOC['single_fixes']; R['dv'] = LOC['data_versions']
TB = {}
for k, v in LOC['text_baselines'].items():
    TB[k] = summ(y, v['oof_pred']); TB[k].update({kk: vv for kk, vv in v.items() if kk in ('coverage', 'acc_on_covered', 'text_len_median')})
R['tb'] = TB
# ---------- 深度學習 ----------
def runs(m): return np.array([p for s in m['per_seed'].values() for p in s['oof_pred']])
def probs(m): return np.array([p for s in m['per_seed'].values() for p in s['oof_proba']])
F = {}
for f in glob.glob(os.path.join(CD, 'results_v6_*.json')) + glob.glob(os.path.join(CD, 'ablation_v6_*.json')):
    J = json.load(open(f, encoding='utf-8'))
    if os.path.basename(f).startswith('ablation'): F['abl'] = J
    else: F[J['run_metadata']['feature_set']] = J
DL = {}
for fs in ['pre_filing', 'all']:
    J = F[fs]; yy = np.array(J['oof_y_true']); assert (yy == y).all()
    for m, v in J['models'].items(): DL[f'{fs}|{m}'] = summ(yy, runs(v))
    for m in ['cnn', 'lstm', 'transformer', 'fusion', 'structured_rf']:
        if m in J['models']:
            fm = [x for s in J['models'][m]['per_seed'].values() for x in s['fold_metrics']]
            DL[f'{fs}|{m}']['below'] = int(sum(x['accuracy'] < R['major'] for x in fm)); DL[f'{fs}|{m}']['nfold'] = len(fm)
            DL[f'{fs}|{m}']['seed_sd'] = float(np.std([np.mean([x['accuracy'] for x in s['fold_metrics']]) for s in J['models'][m]['per_seed'].values()]))
R['dl'] = DL; R['best'] = F['pre_filing']['stage1_best']
NM = {'structured_rf': '結構化基準線', 'cnn': '文本卷積網路', 'fusion': '融合模型'}
R['t47'] = {}
for fs in ['pre_filing', 'all']:
    Dm = {NM[m]: runs(F[fs]['models'][m]) for m in NM}
    R['t47'][fs] = pairs(y, Dm, [('結構化基準線', '文本卷積網路'), ('結構化基準線', '融合模型'), ('文本卷積網路', '融合模型')])
# confusion and calibration (pre_filing)
CM = {}; CAL = {}
prior = np.bincount(y, minlength=3) / len(y)
def brier(P, yy):
    Y = np.eye(3)[yy]; return float(np.mean([np.mean(np.sum((p - Y) ** 2, 1)) for p in P]))
def ece(P, yy, nb=10):
    out = []
    for p in P:
        conf = p.max(1); pred = p.argmax(1); acc = (pred == yy)
        e = 0
        for lo in np.linspace(0, 1, nb + 1)[:-1]:
            m = (conf > lo) & (conf <= lo + 1 / nb)
            if m.any(): e += m.mean() * abs(acc[m].mean() - conf[m].mean())
        out.append(e)
    return float(np.mean(out))
for fs in ['pre_filing', 'all']:
    for m in NM:
        P = probs(F[fs]['models'][m]); CAL[f'{fs}|{m}'] = (brier(P, y), ece(P, y))
        if fs == 'pre_filing': CM[m] = sum(confusion_matrix(y, p, labels=[0, 1, 2]) for p in runs(F[fs]['models'][m]))
R['cm'] = CM; R['cal'] = CAL; R['brier_prior'] = brier(np.tile(prior, (1, len(y), 1)), y)
# text-source accuracy for CNN (raw)
Pc = runs(F['pre_filing']['models']['cnn']); corr = (Pc == y).mean(0)
R['src'] = dict(full=(int(s5['fulltext'].sum()), float(corr[s5['fulltext'].values].mean())),
                tail=(int((~s5['fulltext']).sum()), float(corr[~s5['fulltext'].values].mean())))
# ablation
A = F['abl']; AB = {}; AD = {}
for k in ['structured_rf', 'struct_mlp']: AB[k] = summ(y, runs(A['structured'][k])); AD[k] = runs(A['structured'][k])
for tv, r in A['variants'].items():
    for k in ['text_cnn', 'fusion_early', 'fusion_late']:
        AB[f'{tv}|{k}'] = summ(y, runs(r[k])); AD[f'{tv}|{k}'] = runs(r[k])
    AB[f'{tv}|len'] = r['text_len_median']
R['ab'] = AB
R['mask_pairs'] = {k: pairs(y, AD, [(f'raw|{k}', f'masked|{k}'), (f'raw|{k}', f'plaintiff|{k}')]) for k in ['text_cnn', 'fusion_early', 'fusion_late']}
R['fus_pairs'] = {tv: pairs(y, AD, [('structured_rf', f'{tv}|fusion_early'), (f'{tv}|text_cnn', f'{tv}|fusion_early'),
                                     (f'{tv}|fusion_early', f'{tv}|fusion_late'), ('struct_mlp', f'{tv}|fusion_early')]) for tv in A['variants']}
pd.to_pickle(R, sys.argv[3]); print('ok', R['n'], R['cls'], R['mis'], R['src'])
