# -*- coding: utf-8 -*-
"""
train_eval.py（修訂版）
------------------
訓練與評估共用工具。與前一版的差異：
  0. 【修正】提早停止改用訓練折內部切出之驗證子集（見 train_one_fold 說明）。
  1. 新增 set_seed()：同時固定 random / numpy / torch（含 CUDA），
     使「權重初始化」與「批次抽樣順序」也可重現（前一版只固定了折疊切分）。
  2. 改用 RepeatedStratifiedKFold（預設 5 折 × 2 次重複），
     因 187 筆中部分勝訴僅 16 筆，十折下每折僅 1~2 筆，五折可增至約 3 筆。
  3. 指標新增 Macro-F1、Balanced Accuracy、各類別 Precision/Recall/F1；
     精確率、召回率、特異度均為 macro 平均（見論文第 3.4 節定義）。
  4. 回傳每次重複之樣本外預測類別與預測機率（softmax），供
     significance_repeated.py 計算 McNemar、bootstrap CI、Brier score。
"""

import random
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import (confusion_matrix, accuracy_score, balanced_accuracy_score,
                              f1_score, precision_recall_fscore_support)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = ["原告敗訴", "部分勝訴", "原告全勝"]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def macro_specificity(y_true, y_pred, num_classes=3):
    """多分類巨集平均特異度：每個類別以 one-vs-rest 計算 TN/(TN+FP)，再取算術平均。"""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    specs, total = [], cm.sum()
    for c in range(num_classes):
        tp = cm[c, c]
        fn = cm[c, :].sum() - tp
        fp = cm[:, c].sum() - tp
        tn = total - tp - fn - fp
        specs.append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)
    return float(np.mean(specs))


def compute_metrics(y_true, y_pred, num_classes=3):
    labels = list(range(num_classes))
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(np.mean(p)),          # macro
        "recall": float(np.mean(r)),             # macro
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "specificity": macro_specificity(y_true, y_pred, num_classes),
        "per_class_precision": [float(x) for x in p],
        "per_class_recall": [float(x) for x in r],
        "per_class_f1": [float(x) for x in f],
    }


SUMMARY_KEYS = ["accuracy", "precision", "recall", "macro_f1", "balanced_accuracy", "specificity"]


def summarize(fold_metrics):
    return {k: (float(np.mean([m[k] for m in fold_metrics])),
                float(np.std([m[k] for m in fold_metrics]))) for k in SUMMARY_KEYS}


def train_one_fold(model_fn, train_data, val_data, epochs=30, lr=1e-3,
                    batch_size=16, patience=6, is_fusion=False, class_weights=None,
                    inner_seed=0, es_fraction=0.15):
    """
    單折訓練。回傳 (y_pred, y_true, proba)。

    【修正】提早停止改用「訓練折內部另切出之驗證子集」（es_fraction，預設 15%，分層）
    之損失判斷；外層驗證折（val_data）全程不參與訓練、選模或停止判斷，
    僅在最佳權重確定後做一次預測。前一版以外層驗證折損失決定停止點與最佳 epoch，
    使測試折間接參與模型選擇，與論文第 3.5.5 節所述不符，特此更正。
    """
    from sklearn.model_selection import train_test_split

    if is_fusion:
        ids_all, struct_all, y_all = [torch.as_tensor(a) for a in train_data]
        X_ids_va, X_struct_va, y_va = [torch.as_tensor(a) for a in val_data]
        struct_all, X_struct_va = struct_all.float(), X_struct_va.float()
    else:
        ids_all, y_all = [torch.as_tensor(a) for a in train_data]
        X_ids_va, y_va = [torch.as_tensor(a) for a in val_data]

    y_np = y_all.numpy()
    idx_all = np.arange(len(y_np))
    try:
        tr_i, es_i = train_test_split(idx_all, test_size=es_fraction, stratify=y_np,
                                       random_state=inner_seed)
    except ValueError:      # 某類別樣本過少無法分層時，退回非分層
        tr_i, es_i = train_test_split(idx_all, test_size=es_fraction, random_state=inner_seed)
    tr_i, es_i = torch.as_tensor(tr_i), torch.as_tensor(es_i)

    X_ids_tr, y_tr = ids_all[tr_i], y_all[tr_i]
    X_ids_es, y_es = ids_all[es_i], y_all[es_i]
    if is_fusion:
        X_struct_tr, X_struct_es = struct_all[tr_i], struct_all[es_i]

    model = model_fn().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(DEVICE) if class_weights is not None else None)

    def forward(ids, struct=None):
        if is_fusion:
            return model(ids.to(DEVICE), struct.to(DEVICE))
        return model(ids.to(DEVICE))[0]

    n_train = X_ids_tr.size(0)
    best_es_loss, best_state, no_improve = float("inf"), None, 0

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n_train)
        for i in range(0, n_train, batch_size):
            idx = perm[i:i + batch_size]
            optimizer.zero_grad()
            logits = forward(X_ids_tr[idx], X_struct_tr[idx] if is_fusion else None)
            loss = criterion(logits, y_tr[idx].to(DEVICE))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            es_logits = forward(X_ids_es, X_struct_es if is_fusion else None)
            es_loss = criterion(es_logits, y_es.to(DEVICE)).item()

        if es_loss < best_es_loss - 1e-4:
            best_es_loss = es_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():                       # 外層驗證折：僅在此處使用一次
        val_logits = forward(X_ids_va, X_struct_va if is_fusion else None)
        proba = torch.softmax(val_logits, dim=1).cpu().numpy()
        y_pred = val_logits.argmax(dim=1).cpu().numpy()
    return y_pred, y_va.numpy(), proba


def repeated_cv_run(model_fn, X_ids, y, structured_feats=None, n_splits=5, n_repeats=2,
                     is_fusion=False, seed=42, **train_kwargs):
    """
    重複分層 k 折交叉驗證（單一隨機種子）。

    切分只取決於 (seed, n_splits, n_repeats, y)，故相同設定下各模型之折疊完全對齊，
    可供配對檢定使用。

    回傳：
        fold_metrics : 每折指標（共 n_splits*n_repeats 筆）
        oof_pred     : (n_repeats, N) 每次重複之樣本外預測類別
        oof_proba    : (n_repeats, N, 3) 每次重複之樣本外預測機率
        oof_true     : (N,)
    """
    N = len(y)
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    fold_metrics = []
    oof_pred = np.full((n_repeats, N), -1, dtype=np.int64)
    oof_proba = np.zeros((n_repeats, N, 3), dtype=np.float32)
    oof_true = np.asarray(y, dtype=np.int64)

    for fold_idx, (train_idx, val_idx) in enumerate(rskf.split(np.zeros(N), y)):
        rep = fold_idx // n_splits
        set_seed(seed * 1000 + fold_idx)      # 每折獨立但可重現之初始化

        counts = np.bincount(y[train_idx], minlength=3)
        w = 1.0 / np.maximum(counts, 1)
        weights = torch.tensor(w / w.sum() * len(counts), dtype=torch.float32)

        if is_fusion:
            train_data = (X_ids[train_idx], structured_feats[train_idx], y[train_idx])
            val_data = (X_ids[val_idx], structured_feats[val_idx], y[val_idx])
        else:
            train_data = (X_ids[train_idx], y[train_idx])
            val_data = (X_ids[val_idx], y[val_idx])

        y_pred, y_true_fold, proba = train_one_fold(
            model_fn, train_data, val_data, is_fusion=is_fusion,
            class_weights=weights, inner_seed=seed * 1000 + fold_idx, **train_kwargs)
        m = compute_metrics(y_true_fold, y_pred)
        m["fold"] = fold_idx
        m["repeat"] = rep
        fold_metrics.append(m)
        oof_pred[rep, val_idx] = y_pred
        oof_proba[rep, val_idx] = proba

    assert (oof_pred >= 0).all(), "部分樣本未被驗證到，請檢查切分設定"
    return fold_metrics, oof_pred, oof_proba, oof_true


def print_summary(name, summary):
    print(f"\n[{name}]")
    for k in SUMMARY_KEYS:
        mean, std = summary[k]
        print(f"  {k:18s}: {mean:.4f} ± {std:.4f}")
