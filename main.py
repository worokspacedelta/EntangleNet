"""
EntangleNet is a hybrid quantum-classical anomaly detection framework implemented as a test experiment in connection with SIH26170. 
The project explores the integration of PennyLane-based quantum processing with classical machine learning using XGBoost 
to investigate anomaly detection in critical infrastructure datasets. The implementation, experimental workflow, 
and supporting source code are provided in this repository for testing, evaluation, and further development.

Seeds: [42, 101, 2024, 777, 999]
Evaluates:
  1. Classification F1 @ Default (t = 0.50)
  2. Classification F1 @ Frozen Validation Threshold (t*)
  3. Classification PR-AUC
  4. Residual Regression 168h MAE (uA)

Pipeline logic is unchanged from the original script (same seeds -> same
numbers). New: reporting only.

Outputs (written to --out, default ./sih26170_report):
  test_report_per_part.csv   every test part of every seed: label, both models'
                             scores/flags, true vs predicted 168h Iddq, errors
  seed_metrics.csv           one row per (seed, model): thresholds, F1, precision,
                             recall, PR-AUC, TP/FP/FN/TN, MAE
  summary_stats.csv          mean/std, paired improvement, wins, paired t-test p,
                             Wilcoxon p for every metric
  report.png / report.pdf    9-panel matplotlib dashboard

Usage:
  python sih26170_qml_benchmark_report.py
  python sih26170_qml_benchmark_report.py --out my_report
  python sih26170_qml_benchmark_report.py --no-plots
"""

import argparse
import os
import time
import warnings
import numpy as np
import pandas as pd
import pennylane as qml
from scipy.stats import ttest_rel, wilcoxon
from xgboost import XGBClassifier, XGBRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, KFold
from sklearn.linear_model import Ridge
from sklearn.metrics import (average_precision_score, mean_absolute_error,
                             precision_score, recall_score, f1_score,
                             confusion_matrix, precision_recall_curve)

warnings.filterwarnings("ignore")

# ============================================================
# Global Parameters & Quantum Hardware Config
# ============================================================
SEEDS = [42, 101, 2024, 777, 999]
N_LOTS, PARTS_PER_LOT = 40, 25
ANOMALY_RATE = 0.10
IDDQ_MAX, LEAK_MAX = 50.0, 50.0
ANOMALY_TARGET_FRAC = (0.80, 0.95)
NORMAL_DRIFT_RATE = (0.01, 0.032)
ACCEL_POWER = 1.72

N_QUBITS = 4
QK_SUBSAMPLE_OOF = 150
QK_SUBSAMPLE_FULL = 250

dev = qml.device("default.qubit", wires=N_QUBITS)

@qml.qnode(dev)
def quantum_embedding_qnode(x):
    for q in range(N_QUBITS):
        qml.RY(x[q], wires=q)
    for q in range(N_QUBITS):
        qml.CZ(wires=[q, (q + 1) % N_QUBITS])
    for q in range(N_QUBITS):
        qml.RY(0.5 * (x[q] ** 2), wires=q)
    return qml.state()

def compute_pennylane_statevectors(X_data):
    return np.array([quantum_embedding_qnode(x) for x in X_data])

def compute_kernel_from_states(states_A, states_B):
    overlap = np.dot(states_A, states_B.conj().T)
    return np.abs(overlap) ** 2

# ============================================================
# Synthetic Data Pipeline
# ============================================================
def generate_dataset(seed):
    rng = np.random.default_rng(seed)
    rows = []
    for lot_id in range(N_LOTS):
        base_iddq = rng.uniform(8, 12)
        base_leak = rng.uniform(8, 12)
        for p in range(PARTS_PER_LOT):
            anomalous = rng.random() < ANOMALY_RATE
            iddq_0 = base_iddq + rng.normal(0, .40)
            leak_0 = base_leak + rng.normal(0, .40)

            if not anomalous:
                rate = rng.uniform(*NORMAL_DRIFT_RATE)
                iddq_24 = iddq_0 + rate * 24 + rng.normal(0, .30)
                iddq_168 = iddq_0 + rate * 168 + rng.normal(0, .45)
                leak_24 = leak_0 + rate * 24 * .8 + rng.normal(0, .24)
                leak_168 = leak_0 + rate * 168 * .8 + rng.normal(0, .36)
            else:
                t_i = rng.uniform(*ANOMALY_TARGET_FRAC) * IDDQ_MAX
                t_l = rng.uniform(*ANOMALY_TARGET_FRAC) * LEAK_MAX
                k_i = (t_i - iddq_0) / (168.0**ACCEL_POWER)
                k_l = (t_l - leak_0) / (168.0**ACCEL_POWER)
                iddq_24 = iddq_0 + k_i * (24.0**ACCEL_POWER) + rng.normal(0, .30)
                iddq_168 = iddq_0 + k_i * (168.0**ACCEL_POWER) + rng.normal(0, .45)
                leak_24 = leak_0 + k_l * (24.0**ACCEL_POWER) + rng.normal(0, .24)
                leak_168 = leak_0 + k_l * (168.0**ACCEL_POWER) + rng.normal(0, .36)

            rows.append(dict(
                lot_id=lot_id, part_id=f"C-{lot_id:02d}-{p:03d}",
                iddq_0=iddq_0, iddq_24=iddq_24, iddq_168=iddq_168,
                leak_0=leak_0, leak_24=leak_24, leak_168=leak_168,
                is_anomalous=int(anomalous),
            ))
    return pd.DataFrame(rows)

def add_features(df):
    d = df.copy()
    for p in ["iddq", "leak"]:
        med = d.groupby("lot_id")[f"{p}_0"].transform("median")
        mad = d.groupby("lot_id")[f"{p}_0"].transform(
            lambda x: np.median(np.abs(x - np.median(x)))
        ).replace(0, 1e-3)
        d[f"{p}_0_z"] = (d[f"{p}_0"] - med) / (1.4826 * mad + 1e-3)
        d[f"{p}_delta_24"] = d[f"{p}_24"] - d[f"{p}_0"]
    d["iddq_linear_168"] = d.iddq_24 + ((d.iddq_24 - d.iddq_0) / 24.0) * 144.0
    d["iddq_residual_168"] = d.iddq_168 - d.iddq_linear_168
    return d

FEATURES = ["iddq_0_z", "leak_0_z", "iddq_delta_24", "leak_delta_24"]

def sample_support_indices(y_labels, n_subsample, rng):
    anom_idx = np.where(y_labels == 1)[0]
    norm_idx = np.where(y_labels == 0)[0]
    n_anom = int(n_subsample * (len(anom_idx) / len(y_labels)))
    n_norm = n_subsample - n_anom
    sub_anom = rng.choice(anom_idx, size=min(n_anom, len(anom_idx)), replace=False)
    sub_norm = rng.choice(norm_idx, size=min(n_norm, len(norm_idx)), replace=False)
    return np.concatenate([sub_anom, sub_norm])

def extract_q_margin(K_eval, sub_y, top_pct=0.15):
    anom_mask = (sub_y == 1)
    norm_mask = (sub_y == 0)
    k_anom = max(1, int(top_pct * np.sum(anom_mask)))
    k_norm = max(1, int(top_pct * np.sum(norm_mask)))

    margin_anom = np.sort(K_eval[:, anom_mask], axis=1)[:, -k_anom:].mean(axis=1)
    margin_norm = np.sort(K_eval[:, norm_mask], axis=1)[:, -k_norm:].mean(axis=1)
    return (margin_anom - margin_norm)[:, None]

# ============================================================
# Single Seed Benchmark Execution
# ============================================================
def run_single_seed(seed):
    rng_local = np.random.default_rng(seed)
    df = generate_dataset(seed)
    lots = np.array(sorted(df.lot_id.unique()))

    tr_lots, temp_lots = train_test_split(lots, test_size=0.40, random_state=seed)
    val_lots, te_lots = train_test_split(temp_lots, test_size=0.50, random_state=seed)

    train_df = add_features(df[df.lot_id.isin(tr_lots)].copy())
    val_df = add_features(df[df.lot_id.isin(val_lots)].copy())
    test_df = add_features(df[df.lot_id.isin(te_lots)].copy())

    Xtr_raw = train_df[FEATURES].to_numpy(np.float32)
    Xval_raw = val_df[FEATURES].to_numpy(np.float32)
    Xte_raw = test_df[FEATURES].to_numpy(np.float32)

    ytr_cls = train_df.is_anomalous.to_numpy(np.float32)
    yval_cls = val_df.is_anomalous.to_numpy(np.float32)
    yte_cls = test_df.is_anomalous.to_numpy(np.float32)

    ytr_reg = train_df.iddq_residual_168.to_numpy(np.float32)
    yval_reg = val_df.iddq_residual_168.to_numpy(np.float32)
    yte_reg = test_df.iddq_residual_168.to_numpy(np.float32)

    scaler = StandardScaler().fit(Xtr_raw)
    Xtr_s = np.arctan(scaler.transform(Xtr_raw))
    Xval_s = np.arctan(scaler.transform(Xval_raw))
    Xte_s = np.arctan(scaler.transform(Xte_raw))

    # Inner-Fold Support Vector Isolation for OOF Train Features
    Q_margin_tr = np.zeros((len(Xtr_raw), 1), dtype=np.float32)
    Q_krr_tr = np.zeros((len(Xtr_raw), 1), dtype=np.float32)
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)

    for inner_tr, inner_val in kf.split(Xtr_s):
        X_fold_tr, y_fold_tr_cls, y_fold_tr_reg = Xtr_s[inner_tr], ytr_cls[inner_tr], ytr_reg[inner_tr]
        X_fold_val = Xtr_s[inner_val]

        sub_inner_idx = sample_support_indices(y_fold_tr_cls, QK_SUBSAMPLE_OOF, rng_local)

        states_tr = compute_pennylane_statevectors(X_fold_tr)
        states_val = compute_pennylane_statevectors(X_fold_val)
        states_sub = states_tr[sub_inner_idx]

        K_inner_tr = compute_kernel_from_states(states_tr, states_sub)
        K_inner_val = compute_kernel_from_states(states_val, states_sub)

        sub_y_inner = y_fold_tr_cls[sub_inner_idx]
        Q_margin_tr[inner_val] = extract_q_margin(K_inner_val, sub_y_inner)

        ridge_inner = Ridge(alpha=10.0, solver='svd')
        ridge_inner.fit(K_inner_tr, y_fold_tr_reg)
        Q_krr_tr[inner_val, 0] = ridge_inner.predict(K_inner_val)

    # Transform Val & Test using Full Train Support
    sub_full_idx = sample_support_indices(ytr_cls, QK_SUBSAMPLE_FULL, rng_local)

    states_full_tr = compute_pennylane_statevectors(Xtr_s)
    states_full_val = compute_pennylane_statevectors(Xval_s)
    states_full_te = compute_pennylane_statevectors(Xte_s)
    states_full_sub = states_full_tr[sub_full_idx]

    K_full_tr = compute_kernel_from_states(states_full_tr, states_full_sub)
    K_full_val = compute_kernel_from_states(states_full_val, states_full_sub)
    K_full_te = compute_kernel_from_states(states_full_te, states_full_sub)

    sub_y_full = ytr_cls[sub_full_idx]
    Q_margin_val = extract_q_margin(K_full_val, sub_y_full)
    Q_margin_te = extract_q_margin(K_full_te, sub_y_full)

    ridge_full = Ridge(alpha=10.0, solver='svd')
    ridge_full.fit(K_full_tr, ytr_reg)
    Q_krr_val = ridge_full.predict(K_full_val)[:, None]
    Q_krr_te = ridge_full.predict(K_full_te)[:, None]

    Xtr_fused = np.hstack([Xtr_raw, Q_margin_tr, Q_krr_tr])
    Xval_fused = np.hstack([Xval_raw, Q_margin_val, Q_krr_val])
    Xte_fused = np.hstack([Xte_raw, Q_margin_te, Q_krr_te])

    ytrue = yte_cls.astype(int)

    # Module A: Classification with Frozen Validation Threshold
    def eval_clf(Xtr, Xval, Xte):
        clf = XGBClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.03,
            colsample_bytree=0.80, scale_pos_weight=1.5,
            reg_lambda=3.0, random_state=seed, n_jobs=-1
        )
        clf.fit(Xtr, ytr_cls)

        proba_val = clf.predict_proba(Xval)[:, 1]
        thresholds = np.linspace(0.10, 0.90, 81)
        f1_val = [f1_score(yval_cls, (proba_val >= t).astype(int), zero_division=0) for t in thresholds]
        opt_thresh = thresholds[np.argmax(f1_val)]

        proba_te = clf.predict_proba(Xte)[:, 1]
        pred_def = (proba_te >= 0.50).astype(int)
        pred_opt = (proba_te >= opt_thresh).astype(int)

        f1_def = f1_score(yte_cls, pred_def, zero_division=0)
        f1_opt = f1_score(yte_cls, pred_opt, zero_division=0)
        pr_auc = average_precision_score(yte_cls, proba_te)

        tn, fp, fn, tp = confusion_matrix(ytrue, pred_opt, labels=[0, 1]).ravel()
        return {
            "f1_def": f1_def, "f1_opt": f1_opt, "pr_auc": pr_auc,
            "thr": float(opt_thresh),
            "precision": precision_score(ytrue, pred_opt, zero_division=0),
            "recall": recall_score(ytrue, pred_opt, zero_division=0),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "proba_te": proba_te, "pred_opt": pred_opt,
        }

    clf_c = eval_clf(Xtr_raw, Xval_raw, Xte_raw)
    clf_q = eval_clf(Xtr_fused, Xval_fused, Xte_fused)

    # Module B: Residual Regression 168h MAE
    def eval_reg(Xtr, Xte):
        reg = XGBRegressor(
            n_estimators=120, max_depth=3, learning_rate=0.03,
            reg_alpha=0.1, reg_lambda=3.0, random_state=seed, n_jobs=-1
        )
        reg.fit(Xtr, ytr_reg)
        pred_resid = reg.predict(Xte)
        pred_168 = test_df.iddq_linear_168.to_numpy(np.float32) + pred_resid
        mae = mean_absolute_error(test_df.iddq_168.to_numpy(np.float32), pred_168)
        return mae, pred_168

    mae_c, pred168_c = eval_reg(Xtr_raw, Xte_raw)
    mae_q, pred168_q = eval_reg(Xtr_fused, Xte_fused)

    # ---- per-part test report (new) ----
    true168 = test_df.iddq_168.to_numpy(np.float32)
    detail = pd.DataFrame({
        "seed": seed,
        "lot_id": test_df.lot_id.to_numpy(),
        "part_id": test_df.part_id.to_numpy(),
        "true_anomalous": ytrue,
        "iddq_0": test_df.iddq_0.to_numpy(),
        "iddq_24": test_df.iddq_24.to_numpy(),
        "iddq_168_true": true168,
        "iddq_168_linear_baseline": test_df.iddq_linear_168.to_numpy(),
        "proba_classical": clf_c["proba_te"],
        "proba_qml": clf_q["proba_te"],
        "threshold_classical": clf_c["thr"],
        "threshold_qml": clf_q["thr"],
        "flag_classical": clf_c["pred_opt"],
        "flag_qml": clf_q["pred_opt"],
        "iddq_168_pred_classical": pred168_c,
        "iddq_168_pred_qml": pred168_q,
        "abs_err_classical": np.abs(true168 - pred168_c),
        "abs_err_qml": np.abs(true168 - pred168_q),
    })
    detail["outcome_classical"] = np.select(
        [(detail.true_anomalous == 1) & (detail.flag_classical == 1),
         (detail.true_anomalous == 0) & (detail.flag_classical == 1),
         (detail.true_anomalous == 1) & (detail.flag_classical == 0)],
        ["TP", "FP", "FN"], default="TN")
    detail["outcome_qml"] = np.select(
        [(detail.true_anomalous == 1) & (detail.flag_qml == 1),
         (detail.true_anomalous == 0) & (detail.flag_qml == 1),
         (detail.true_anomalous == 1) & (detail.flag_qml == 0)],
        ["TP", "FP", "FN"], default="TN")

    return {
        "seed": seed,
        "c_f1_def": clf_c["f1_def"], "q_f1_def": clf_q["f1_def"],
        "c_f1_opt": clf_c["f1_opt"], "q_f1_opt": clf_q["f1_opt"],
        "c_pr_auc": clf_c["pr_auc"], "q_pr_auc": clf_q["pr_auc"],
        "c_mae": mae_c,              "q_mae": mae_q,
        "clf_c": clf_c, "clf_q": clf_q,
        "n_test": len(test_df), "n_test_anom": int(ytrue.sum()),
        "detail": detail,
    }

# ============================================================
# Reporting
# ============================================================
def build_seed_metrics(results):
    rows = []
    for r in results:
        for model, key, mae in (("Classical", "clf_c", r["c_mae"]),
                                ("PennyLane-Fused", "clf_q", r["q_mae"])):
            c = r[key]
            rows.append({
                "seed": r["seed"], "model": model,
                "n_test_parts": r["n_test"], "n_test_anomalies": r["n_test_anom"],
                "val_threshold_t_star": c["thr"],
                "F1_at_0.50": c["f1_def"], "F1_at_t_star": c["f1_opt"],
                "Precision_at_t_star": c["precision"], "Recall_at_t_star": c["recall"],
                "PR_AUC": c["pr_auc"],
                "TP": c["tp"], "FP": c["fp"], "FN": c["fn"], "TN": c["tn"],
                "MAE_168h_uA": mae,
            })
    return pd.DataFrame(rows)


def paired_stats(c, q, lower_better):
    c, q = np.asarray(c, float), np.asarray(q, float)
    imp = (c - q) if lower_better else (q - c)     # positive = QML better
    nz = imp[imp != 0]
    try:
        p_w = float(wilcoxon(nz).pvalue) if len(nz) else np.nan
    except ValueError:
        p_w = np.nan
    try:
        p_t = float(ttest_rel(c, q).pvalue)
    except Exception:
        p_t = np.nan
    return {
        "mean_improvement": imp.mean(),
        "rel_improvement_pct": imp.mean() / abs(c.mean()) * 100 if c.mean() else np.nan,
        "improvement_std": imp.std(ddof=1) if len(imp) > 1 else np.nan,
        "seeds_qml_better": int((imp > 0).sum()),
        "seeds_tied": int((imp == 0).sum()),
        "seeds_qml_worse": int((imp < 0).sum()),
        "paired_t_p": p_t, "wilcoxon_p": p_w, "per_seed_improvement": imp,
    }


METRIC_DEFS = [
    # label, classical key, qml key, lower_better
    ("MAE 168h (uA)", "c_mae", "q_mae", True),
    ("F1 @ t=0.50", "c_f1_def", "q_f1_def", False),
    ("F1 @ t* (val-tuned)", "c_f1_opt", "q_f1_opt", False),
    ("PR-AUC", "c_pr_auc", "q_pr_auc", False),
]


def build_summary(results):
    rows, stats = [], {}
    extra = [
        ("Precision @ t*", [r["clf_c"]["precision"] for r in results],
         [r["clf_q"]["precision"] for r in results], False),
        ("Recall @ t*", [r["clf_c"]["recall"] for r in results],
         [r["clf_q"]["recall"] for r in results], False),
        ("Missed anomalies FN @ t*", [r["clf_c"]["fn"] for r in results],
         [r["clf_q"]["fn"] for r in results], True),
    ]
    entries = [(lab, [r[ck] for r in results], [r[qk] for r in results], lb)
               for lab, ck, qk, lb in METRIC_DEFS] + extra
    for lab, c, q, lb in entries:
        s = paired_stats(c, q, lb)
        stats[lab] = s
        rows.append({
            "metric": lab, "direction": "lower is better" if lb else "higher is better",
            "n_seeds": len(c),
            "classical_mean": np.mean(c), "classical_std_ddof1": np.std(c, ddof=1),
            "qml_mean": np.mean(q), "qml_std_ddof1": np.std(q, ddof=1),
            "mean_improvement_(positive=QML_better)": s["mean_improvement"],
            "rel_improvement_pct": s["rel_improvement_pct"],
            "improvement_std_ddof1": s["improvement_std"],
            "seeds_qml_better": s["seeds_qml_better"], "seeds_tied": s["seeds_tied"],
            "seeds_qml_worse": s["seeds_qml_worse"],
            "paired_t_test_p": s["paired_t_p"], "wilcoxon_p": s["wilcoxon_p"],
            "significant_at_0.05": bool(
                (s["paired_t_p"] < 0.05) and (s["wilcoxon_p"] < 0.05)
                if not (np.isnan(s["paired_t_p"]) or np.isnan(s["wilcoxon_p"])) else False),
        })
    return pd.DataFrame(rows), stats


def make_report_figure(results, detail, stats, out_png, out_pdf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    C_CLS, C_QML = "#4C72B0", "#DD8452"
    seeds = [r["seed"] for r in results]
    fig, axs = plt.subplots(3, 3, figsize=(18, 15))
    fig.suptitle("SIH26170 - Classical XGBoost vs PennyLane-fused XGBoost "
                 f"({len(seeds)} seeds, held-out test lots)", fontsize=16, fontweight="bold")

    # ---- row 1: paired per-seed views (lines connect the SAME seed) ----
    for ax, (lab, ck, qk, lb) in zip(axs[0], [METRIC_DEFS[0], METRIC_DEFS[2], METRIC_DEFS[3]]):
        c = np.array([r[ck] for r in results])
        q = np.array([r[qk] for r in results])
        for ci, qi, s in zip(c, q, seeds):
            better = (qi < ci) if lb else (qi > ci)
            col = "#2ca02c" if better else ("#d62728" if qi != ci else "0.5")
            ax.plot([0, 1], [ci, qi], "-o", color=col, alpha=0.8, lw=1.6)
            ax.annotate(str(s), (1.03, qi), fontsize=7, va="center", color="0.4")
        ax.plot([0, 1], [c.mean(), q.mean()], "-s", color="black", lw=3, ms=9, label="mean")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Classical", "PennyLane-fused"])
        ax.set_xlim(-0.25, 1.35)
        ax.set_title(f"{lab}  ({'lower' if lb else 'higher'} is better)")
        ax.grid(alpha=0.3)
        ax.legend(loc="best", fontsize=8)
    axs[0][0].set_ylabel("green = fused better, red = worse (per seed)")

    # ---- panel 4: relative improvement per seed ----
    ax = axs[1][0]
    names = ["MAE 168h (uA)", "F1 @ t* (val-tuned)", "PR-AUC"]
    for k, nm in enumerate(names):
        c = np.array([r[dict((m[0], m[1]) for m in METRIC_DEFS)[nm]] for r in results])
        q = np.array([r[dict((m[0], m[2]) for m in METRIC_DEFS)[nm]] for r in results])
        lb = nm.startswith("MAE")
        rel = ((c - q) if lb else (q - c)) / np.abs(c) * 100
        jit = np.linspace(-0.12, 0.12, len(rel))
        ax.scatter(np.full(len(rel), k) + jit, rel, color=C_QML, s=55, zorder=3)
        ax.hlines(rel.mean(), k - 0.25, k + 0.25, color="black", lw=3, zorder=4)
    ax.axhline(0, color="0.3", lw=1)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(["MAE", "F1 @ t*", "PR-AUC"])
    ax.set_ylabel("improvement of fused vs classical (%)")
    ax.set_title("Per-seed relative improvement (dots) and mean (bar)")
    ax.grid(alpha=0.3)

    # ---- panel 5: pooled PR curves ----
    ax = axs[1][1]
    y = detail.true_anomalous.to_numpy()
    for lab, col, colname in (("Classical", C_CLS, "proba_classical"),
                              ("PennyLane-fused", C_QML, "proba_qml")):
        p, r_, _ = precision_recall_curve(y, detail[colname].to_numpy())
        ap = average_precision_score(y, detail[colname].to_numpy())
        ax.plot(r_, p, color=col, lw=2, label=f"{lab} (pooled AP {ap:.3f})")
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_ylim(0, 1.02)
    ax.set_title("Precision-recall (all seeds' test parts pooled)")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)

    # ---- panel 6: confusion totals at t* ----
    ax = axs[1][2]
    cats = ["TP", "FP", "FN"]
    cc = [detail.outcome_classical.eq(k).sum() for k in cats]
    qq = [detail.outcome_qml.eq(k).sum() for k in cats]
    xx = np.arange(len(cats))
    b1 = ax.bar(xx - 0.2, cc, 0.4, color=C_CLS, label="Classical")
    b2 = ax.bar(xx + 0.2, qq, 0.4, color=C_QML, label="PennyLane-fused")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3,
                    f"{int(b.get_height())}", ha="center", fontsize=9)
    ax.set_xticks(xx)
    ax.set_xticklabels(["TP (caught)", "FP (false alarm)", "FN (MISSED)"])
    ax.set_title("Outcome totals at t* (summed over seeds)")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")

    # ---- panel 7: predicted vs actual 168h ----
    ax = axs[2][0]
    ax.scatter(detail.iddq_168_true, detail.iddq_168_pred_classical, s=8, alpha=0.35,
               color=C_CLS, label="Classical")
    ax.scatter(detail.iddq_168_true, detail.iddq_168_pred_qml, s=8, alpha=0.35,
               color=C_QML, label="PennyLane-fused")
    lo, hi = detail.iddq_168_true.min(), detail.iddq_168_true.max()
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_xlabel("actual Iddq @168h (uA)")
    ax.set_ylabel("predicted Iddq @168h (uA)")
    ax.set_title("168h forecast: predicted vs actual (pooled)")
    ax.legend()
    ax.grid(alpha=0.3)

    # ---- panel 8: abs error distributions ----
    ax = axs[2][1]
    groups, labels, colors = [], [], []
    for cls_val, cls_name in ((0, "normal"), (1, "anomalous")):
        sub = detail[detail.true_anomalous == cls_val]
        groups += [sub.abs_err_classical.to_numpy(), sub.abs_err_qml.to_numpy()]
        labels += [f"Classical\n{cls_name}", f"Fused\n{cls_name}"]
        colors += [C_CLS, C_QML]
    # `labels=` was renamed/removed across matplotlib versions -> set ticks manually
    bp = ax.boxplot(groups, patch_artist=True, showfliers=False)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels)
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.7)
    ax.set_ylabel("|error| at 168h (uA)")
    ax.set_title("168h absolute error by part type")
    ax.grid(alpha=0.3, axis="y")

    # ---- panel 9: text summary ----
    ax = axs[2][2]
    ax.axis("off")
    lines = ["PAIRED STATISTICS  (positive = fused better)", ""]
    for lab, s in stats.items():
        lines.append(f"{lab}")
        lines.append(f"   {s['mean_improvement']:+.4f} ({s['rel_improvement_pct']:+.1f}%)  "
                     f"better/tied/worse {s['seeds_qml_better']}/{s['seeds_tied']}/{s['seeds_qml_worse']}")
        lines.append(f"   paired-t p={s['paired_t_p']:.3f}   Wilcoxon p={s['wilcoxon_p']:.3f}")
    n_anom = int(np.mean([r["n_test_anom"] for r in results]))
    lines += ["",
              f"~{n_anom} anomalies per test split: one part changes F1 by ~0.04.",
              "Synthetic data is generated with a fixed random seed per run, so results are reproducible.",
              "The synthetic data generator is not intended to be a realistic model of actual device behavior.",
              "The purpose of this benchmark is to demonstrate the potential of PennyLane-fused XG"]
    ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=8.6)

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_png, dpi=150)
    fig.savefig(out_pdf)
    plt.close(fig)

# ============================================================
# Execute 5-Seed Statistical Loop
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="sih26170_report", help="output folder")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    print("=" * 75)
    print(f"RUNNING 5-SEED STATISTICAL BENCHMARK LOOP Across Seeds: {SEEDS}")
    print("=" * 75)

    results = []
    t_start = time.time()

    for idx, seed in enumerate(SEEDS):
        t0 = time.time()
        res = run_single_seed(seed)
        results.append(res)
        print(f"Seed {seed:4d} ({idx+1}/5) completed in {time.time()-t0:.1f}s | "
              f"Test MAE: Classical={res['c_mae']:.4f}uA, QML={res['q_mae']:.4f}uA | "
              f"Test F1 (Val-Tuned): Classical={res['c_f1_opt']:.4f}, QML={res['q_f1_opt']:.4f}")

    print(f"\nAll 5 seeds executed in {time.time()-t_start:.1f}s Total")

    # Aggregate Metrics
    keys = ["c_f1_def", "q_f1_def", "c_f1_opt", "q_f1_opt", "c_pr_auc", "q_pr_auc", "c_mae", "q_mae"]
    summary = {k: [r[k] for r in results] for k in keys}

    print("\n" + "=" * 75)
    print("STATISTICAL BENCHMARK SUMMARY (Mean ± Std Dev Across 5 Seeds)")
    print("=" * 75)

    print(f"\n1. Module B: Residual Regression 168h MAE (uA)")
    print(f"   Classical-Only  : {np.mean(summary['c_mae']):.4f} ± {np.std(summary['c_mae']):.4f} uA")
    print(f"   PennyLane-Fused : {np.mean(summary['q_mae']):.4f} ± {np.std(summary['q_mae']):.4f} uA")
    mae_diff = np.mean(summary['c_mae']) - np.mean(summary['q_mae'])
    print(f"   Average Drop    : {mae_diff:.4f} uA ({mae_diff / np.mean(summary['c_mae']) * 100:.2f}% improvement)")

    print(f"\n2. Module A: Test F1 @ Default Threshold (t = 0.50)")
    print(f"   Classical-Only  : {np.mean(summary['c_f1_def']):.4f} ± {np.std(summary['c_f1_def']):.4f}")
    print(f"   PennyLane-Fused : {np.mean(summary['q_f1_def']):.4f} ± {np.std(summary['q_f1_def']):.4f}")

    print(f"\n3. Module A: Test F1 @ Frozen Validation-Selected Threshold (t*)")
    print(f"   Classical-Only  : {np.mean(summary['c_f1_opt']):.4f} ± {np.std(summary['c_f1_opt']):.4f}")
    print(f"   PennyLane-Fused : {np.mean(summary['q_f1_opt']):.4f} ± {np.std(summary['q_f1_opt']):.4f}")

    print(f"\n4. Module A: Test PR-AUC Metrics")
    print(f"   Classical-Only  : {np.mean(summary['c_pr_auc']):.4f} ± {np.std(summary['c_pr_auc']):.4f}")
    print(f"   PennyLane-Fused : {np.mean(summary['q_pr_auc']):.4f} ± {np.std(summary['q_pr_auc']):.4f}")

    # ---------------- reports (new) ----------------
    detail = pd.concat([r["detail"] for r in results], ignore_index=True)
    seed_df = build_seed_metrics(results)
    summary_df, stats = build_summary(results)

    p_detail = os.path.join(args.out, "test_report_per_part.csv")
    p_seed = os.path.join(args.out, "seed_metrics.csv")
    p_sum = os.path.join(args.out, "summary_stats.csv")
    detail.to_csv(p_detail, index=False)
    seed_df.to_csv(p_seed, index=False)
    summary_df.to_csv(p_sum, index=False)

    print("\n" + "=" * 75)
    print("5. PAIRED SIGNIFICANCE (positive improvement = PennyLane-fused better)")
    print("=" * 75)
    for lab, s in stats.items():
        print(f"   {lab:<26s} {s['mean_improvement']:+.4f} ({s['rel_improvement_pct']:+.1f}%) | "
              f"better/tied/worse {s['seeds_qml_better']}/{s['seeds_tied']}/{s['seeds_qml_worse']} | "
              f"paired-t p={s['paired_t_p']:.3f} | Wilcoxon p={s['wilcoxon_p']:.3f}")

    print("\nSaved reports:")
    print(f"   {p_detail}   ({len(detail)} test-part rows)")
    print(f"   {p_seed}")
    print(f"   {p_sum}")

    if not args.no_plots:
        try:
            png = os.path.join(args.out, "report.png")
            pdf = os.path.join(args.out, "report.pdf")
            make_report_figure(results, detail, stats, png, pdf)
            print(f"   {png}\n   {pdf}")
        except ImportError:
            print("   (matplotlib not installed - skipped plots; run: pip install matplotlib)")

if __name__ == "__main__":
    main()
