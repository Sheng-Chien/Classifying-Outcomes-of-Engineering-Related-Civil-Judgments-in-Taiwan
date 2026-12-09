# -*- coding: utf-8 -*-
"""
significance_repeated.py
------------------
針對 run_experiment.py（重複五折 × 多種子）之輸出，做三方比較之統計檢定與校準檢查。

方法說明（供論文第 3.5.5、4.5 節引用）：
  * 主要檢定：McNemar 精確檢定（雙尾二項檢定，檢驗不一致配對 b 與 c 是否相等）。
    各樣本之「模型預測」取全部 (種子×重複) 次樣本外預測之多數決。
  * 輔助：Bootstrap 95% 信賴區間（對樣本重抽 5000 次），統計量為
    「各樣本跨全部運行之平均答對率」之差。
  * 多重比較：三組比較以 Holm 法校正。
  * 不使用逐折成對 t 檢定（各折訓練集高度重疊，觀察值不獨立）。
  * 校準：多分類 Brier score，以及「預測類別機率（信心）」之 10 組分箱可靠度表與 ECE。

使用：python significance_repeated.py --results outputs/results_v3_real_full_protocol_*.json
"""
import json
import argparse
import itertools
import numpy as np
from scipy import stats


def load_runs(models, key):
    """回傳 pred:(R,N) 、 proba:(R,N,3)；R = 種子數 × 重複數。"""
    preds, probas = [], []
    for seed_res in models[key]["per_seed"].values():
        preds.append(np.array(seed_res["oof_pred"]))
        probas.append(np.array(seed_res["oof_proba"]))
    return np.concatenate(preds, axis=0), np.concatenate(probas, axis=0)


def majority_vote(pred):
    R, N = pred.shape
    out = np.zeros(N, dtype=int)
    for i in range(N):
        out[i] = np.bincount(pred[:, i], minlength=3).argmax()
    return out


def mcnemar_exact(y, pa, pb):
    ca, cb = (pa == y), (pb == y)
    b = int(np.sum(ca & ~cb))     # A 對 B 錯
    c = int(np.sum(~ca & cb))     # A 錯 B 對
    p = 1.0 if b + c == 0 else float(stats.binomtest(b, b + c, 0.5).pvalue)
    return b, c, p


def bootstrap_diff(correct_a, correct_b, n_boot=5000, seed=42):
    rng = np.random.RandomState(seed)
    n = len(correct_a)
    d = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.randint(0, n, n)
        d[i] = correct_b[idx].mean() - correct_a[idx].mean()
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(correct_b.mean() - correct_a.mean()), float(lo), float(hi)


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p[idx] * (len(p) - rank))
        running = max(running, val)
        adj[idx] = running
    return adj


def brier_multiclass(y, proba):
    onehot = np.eye(3)[y]
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))


def calibration_table(y, proba, pred, n_bins=10):
    conf = proba.max(axis=1)
    correct = (pred == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    rows, ece = [], 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        gap = abs(correct[m].mean() - conf[m].mean())
        ece += gap * m.mean()
        rows.append((lo, hi, int(m.sum()), float(conf[m].mean()), float(correct[m].mean())))
    return rows, float(ece)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--n-boot", type=int, default=5000)
    args = ap.parse_args()

    with open(args.results, encoding="utf-8") as f:
        res = json.load(f)
    y = np.array(res["oof_y_true"])
    models = res["models"]
    best = res["stage1_best"]
    keys = {"純結構化 RF": "structured_rf", f"純文本 {best.upper()}": best, "融合模型": "fusion"}

    runs = {name: load_runs(models, k) for name, k in keys.items()}
    votes = {name: majority_vote(p) for name, (p, _) in runs.items()}
    mean_correct = {name: (p == y[None, :]).mean(axis=0) for name, (p, _) in runs.items()}

    print("=" * 70)
    print("三組兩兩比較（McNemar 精確檢定為主，Bootstrap CI 為輔，Holm 校正）")
    print("=" * 70)
    out_rows = []
    for (na, nb) in itertools.combinations(keys.keys(), 2):
        b, c, p = mcnemar_exact(y, votes[na], votes[nb])
        md, lo, hi = bootstrap_diff(mean_correct[na], mean_correct[nb], args.n_boot)
        out_rows.append({"A": na, "B": nb, "A對B錯": b, "A錯B對": c, "p_raw": p,
                          "acc_diff(B-A)": md, "ci_lo": lo, "ci_hi": hi})
    adj = holm([r["p_raw"] for r in out_rows])
    for r, a in zip(out_rows, adj):
        r["p_holm"] = float(a)
        print(f"{r['A']} vs {r['B']}: b={r['A對B錯']}, c={r['A錯B對']}, "
              f"McNemar p={r['p_raw']:.4f}, Holm p={r['p_holm']:.4f}, "
              f"差異(B-A)={r['acc_diff(B-A)']:+.4f}, 95%CI=[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]")

    print("\n" + "=" * 70)
    print("機率校準（跨全部運行平均）")
    print("=" * 70)
    calib = {}
    for name, (pred, proba) in runs.items():
        briers = [brier_multiclass(y, proba[r]) for r in range(proba.shape[0])]
        eces = [calibration_table(y, proba[r], pred[r])[1] for r in range(proba.shape[0])]
        calib[name] = {"brier_mean": float(np.mean(briers)), "brier_sd": float(np.std(briers)),
                        "ece_mean": float(np.mean(eces)), "ece_sd": float(np.std(eces))}
        print(f"{name}: Brier={np.mean(briers):.4f} (±{np.std(briers):.4f}), "
              f"ECE={np.mean(eces):.4f} (±{np.std(eces):.4f})")
    prior = np.bincount(y, minlength=3) / len(y)
    ref = float(np.mean(np.sum((prior[None, :] - np.eye(3)[y]) ** 2, axis=1)))
    print(f"（參考：永遠輸出類別先驗比例之 Brier = {ref:.4f}；模型 Brier 若未明顯低於此值，"
          "表示機率輸出幾乎沒有比先驗更多的資訊）")

    first = list(runs.keys())[-1]
    rows, ece = calibration_table(y, runs[first][1][0], runs[first][0][0])
    print(f"\n[{first}] 第 1 次運行之可靠度分箱（信心 vs 實際答對率）：")
    print("  信心區間        樣本數  平均信心  實際答對率")
    for lo, hi, n, mc, ac in rows:
        print(f"  ({lo:.1f}, {hi:.1f}]   {n:5d}   {mc:.3f}    {ac:.3f}")

    path = args.results.replace(".json", "_significance.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"pairwise": out_rows, "calibration": calib, "brier_prior_reference": ref},
                  f, ensure_ascii=False, indent=2)
    print(f"\n已存至 {path}")


if __name__ == "__main__":
    main()
