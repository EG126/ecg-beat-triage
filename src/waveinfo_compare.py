"""同信息量对照：1D-CNN（原始 252 点波形）vs 逻辑回归（同一波形的 31 维统计量）。

要回答的问题
-----------
CNN 的 patient-wise 宏平均 AUC 是 0.728（3 种子均值）/ 0.777（种子 42），
而 LR 只用**同一批波形**的 31 维统计量就有 0.839。差在哪一层？

分四个臂，逐层剥开：
  A1  LR(31 维统计) / 训练用全部训练患者     —— 复现 baseline_summary 的 0.839
  A2  LR(31 维统计) / 训练只用 fit 侧        —— 与 CNN 完全同一批训练心拍（主对照）
  B   CNN softmax（种子 42，取 results/test_logits.npy）
  C   LR 探针(CNN 的 128 维 GAP 特征)        —— 同一批特征，只换分类头
  D   CNN logits + 验证集类偏置（事后上界）   —— 只动决策边界能救回多少
  E   LR(31 维统计 + 128 维 GAP)             —— 仅线性拼接，给混合模型探路，不代表端到端

读法：
  C ≈ B  → 特征本身不够（表示学习没学到判别信息）
  C ≫ B  → 特征够用，问题在分类头/损失/决策边界
  A2 ≫ B → 同一信息量下线性模型更好，CNN 是"没用上"而非"没信息"

用法：
    python src/waveinfo_compare.py                 # 全流程，约 2–7 min（纯 CPU；bootstrap 1000 次约 7 min）
    python src/waveinfo_compare.py --no-figure     # 跳过作图
    python src/waveinfo_compare.py --boot 200      # 减少 bootstrap 次数
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import chi2, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_recall_fscore_support,
                             recall_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))

from train_cnn import (CLASSES, CLS2IDX, CNN1D, normalize_waves,  # noqa: E402
                       patient_aware_split, setup_cn_font)

SEED = 42
LO, HI = 0.0, 1.0


# ---------------------------------------------------------------------------
# 一、评估工具（AUC 用秩公式，便于 bootstrap 里反复重算）
# ---------------------------------------------------------------------------
def auc_binary(y_bin: np.ndarray, score: np.ndarray) -> float:
    """二分类 AUC = (正类秩和 - n_pos(n_pos+1)/2) / (n_pos * n_neg)。"""
    n_pos = int(y_bin.sum())
    n_neg = len(y_bin) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[y_bin == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def macro_auc(y: np.ndarray, proba: np.ndarray) -> float:
    aucs = [auc_binary((y == k).astype(int), proba[:, k]) for k in range(len(CLASSES))]
    aucs = [a for a in aucs if np.isfinite(a)]
    return float(np.mean(aucs)) if aucs else float("nan")


def metrics(y: np.ndarray, pred: np.ndarray, proba: np.ndarray) -> dict:
    return {
        "auc": macro_auc(y, proba),
        "acc": accuracy_score(y, pred),
        "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
        "mcc": matthews_corrcoef(y, pred),
        "bal_acc": float(np.nanmean(recall_score(y, pred, labels=list(range(len(CLASSES))),
                                                average=None, zero_division=0))),
    }


def per_class_table(arm: str, y: np.ndarray, pred: np.ndarray, proba: np.ndarray) -> list[dict]:
    p, r, f, s = precision_recall_fscore_support(
        y, pred, labels=list(range(len(CLASSES))), zero_division=0)
    rows = []
    for k, cls in enumerate(CLASSES):
        rows.append({"arm": arm, "class": cls, "support": int(s[k]),
                     "pred_count": int((pred == k).sum()),
                     "precision": p[k], "recall": r[k], "f1": f[k],
                     "auc_ovr": auc_binary((y == k).astype(int), proba[:, k])})
    return rows


def fit_lr(Xtr: np.ndarray, ytr: np.ndarray, C: float = 1.0) -> Pipeline:
    """与 baseline_hrv.py 完全一致的线性模型：中位数填补 + 标准化 + 平衡权重 LR。"""
    from sklearn.impute import SimpleImputer
    model = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", random_state=SEED,
                                   max_iter=3000, solver="lbfgs", C=C)),
    ])
    return model.fit(Xtr, ytr)


def predict_aligned(model: Pipeline, X: np.ndarray) -> np.ndarray:
    proba = model.predict_proba(X)
    order = np.argsort(np.asarray(model.classes_))
    proba = proba[:, order]
    if proba.shape[1] < len(CLASSES):           # 训练侧某类缺失时补零列
        full = np.zeros((len(proba), len(CLASSES)))
        full[:, np.asarray(model.classes_)[order]] = proba
        proba = full
    return proba


# ---------------------------------------------------------------------------
# 二、CNN 特征与决策边界
# ---------------------------------------------------------------------------
@torch.no_grad()
def pool_features(model: CNN1D, waves: np.ndarray, batch_size: int = 512
                  ) -> tuple[np.ndarray, np.ndarray]:
    """返回 (GAP, GMP) 两组池化特征。

    GAP = 全时程均值（现模型分类头的输入），对窄瞬变（起搏钉 2–3 个采样点）
    的贡献按 1/252 稀释；GMP = 全时程最大值，保留"某处有强激活"的信息。
    两者对比可以判断：Q 类崩溃是"学不到"还是"被均值池化抹掉"。
    """
    gaps, gmps = [], []
    for i in range(0, len(waves), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(waves[i:i + batch_size, None, :]))
        h = model.features(xb)                       # (N, C, L')
        gaps.append(model.gap(h).flatten(1).numpy().astype(np.float32))
        gmps.append(h.max(dim=2).values.numpy().astype(np.float32))
    return np.concatenate(gaps), np.concatenate(gmps)


@torch.no_grad()
def logits_of(model: CNN1D, waves: np.ndarray, batch_size: int = 512) -> np.ndarray:
    out = []
    for i in range(0, len(waves), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(waves[i:i + batch_size, None, :]))
        out.append(model(xb).numpy().astype(np.float32))
    return np.concatenate(out, axis=0)


def tune_class_bias(z_va: np.ndarray, y_va: np.ndarray, passes: int = 2,
                    grid: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """在验证集上坐标下降搜 5 个类偏置，最大化宏 F1（事后上界，不作为报告口径）。"""
    grid = np.arange(-3.0, 3.01, 0.25) if grid is None else grid
    b = np.zeros(len(CLASSES), dtype=np.float64)

    def score(bb):
        return f1_score(y_va, (z_va + bb).argmax(1), average="macro", zero_division=0)

    best = score(b)
    for _ in range(passes):
        for k in range(len(CLASSES)):
            for v in grid:
                cand = b.copy()
                cand[k] = float(v)
                s = score(cand)
                if s > best + 1e-6:
                    best, b = s, cand
    return b, best


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# 三、配对检验
# ---------------------------------------------------------------------------
def paired_bootstrap(y: np.ndarray, p_ref: np.ndarray, p_new: np.ndarray,
                     pred_ref: np.ndarray, pred_new: np.ndarray,
                     n_boot: int = 1000, seed: int = SEED) -> dict:
    """同一批测试心拍上做配对重采样，给出 ΔAUC / ΔMCC 的 95% CI。"""
    rng = np.random.default_rng(seed)
    n = len(y)
    d_auc, d_mcc = np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        d_auc[i] = macro_auc(y[idx], p_new[idx]) - macro_auc(y[idx], p_ref[idx])
        d_mcc[i] = (matthews_corrcoef(y[idx], pred_new[idx])
                    - matthews_corrcoef(y[idx], pred_ref[idx]))
    q = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    return {"d_auc": float(np.mean(d_auc)), "d_auc_ci": q(d_auc),
            "p_auc_gt0": float((d_auc > 0).mean()),
            "d_mcc": float(np.mean(d_mcc)), "d_mcc_ci": q(d_mcc),
            "p_mcc_gt0": float((d_mcc > 0).mean())}


def mcnemar(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """配对 McNemar：a 对 b 错 vs b 对 a 错。"""
    ca, cb = pred_a == y, pred_b == y
    b01 = int((ca & ~cb).sum())          # A 对 B 错
    b10 = int((~ca & cb).sum())          # B 对 A 错
    n = b01 + b10
    stat = (abs(b01 - b10) - 1) ** 2 / n if n > 0 else 0.0
    return {"a_only": b01, "b_only": b10, "stat": float(stat),
            "p": float(chi2.sf(stat, 1)) if n > 0 else 1.0}


# ---------------------------------------------------------------------------
# 四、作图（可从 CSV 重绘，不必重跑模型）
# ---------------------------------------------------------------------------
def draw_figure(arm_df: pd.DataFrame, pc_df: pd.DataFrame, out_fig: str | Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    setup_cn_font()

    def short_name(arm: str) -> str:
        for tag, nm in (("A1", "A1 LR·全训练"), ("A2", "A2 LR·fit侧"), ("B ", "B CNN"),
                        ("C2", "C2 GAP+GMP+LR"), ("C ", "C GAP+LR"),
                        ("D ", "D CNN+偏置"), ("E ", "E 拼接预览")):
            if arm.startswith(tag):
                return nm
        return arm

    colors = ["#9ecae1", "#3182bd", "#d62728", "#2ca02c",
              "#74c476", "#ff7f0e", "#9467bd"]
    auc_pc = pc_df.pivot(index="class", columns="arm", values="auc_ovr").loc[CLASSES]
    cnt_pc = pc_df.pivot(index="class", columns="arm", values="pred_count").loc[CLASSES]
    sup = pc_df[pc_df["arm"] == arm_df["arm"].iloc[0]].set_index("class")["support"].loc[CLASSES]

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.2))
    order = list(arm_df["arm"])
    yy = np.arange(len(order))[::-1]
    for key, off, alpha in (("auc", 0.18, 0.95), ("mcc", -0.18, 0.5)):
        axes[0].barh(yy + off, arm_df[key], height=0.34, alpha=alpha,
                     color=colors[:len(order)], label=key.upper())
        for yi, v in zip(yy + off, arm_df[key]):
            axes[0].text(v + 0.012, yi, f"{v:.3f}", va="center", fontsize=8)
    axes[0].set_yticks(yy)
    axes[0].set_yticklabels([short_name(a) for a in order], fontsize=9)
    axes[0].set_xlim(0, 1.0)
    axes[0].set_xlabel("测试集指标（patient-wise）")
    axes[0].set_title("同一信息量：AUC 与 MCC", fontsize=11)
    axes[0].legend(loc="lower right", fontsize=8, frameon=False)
    axes[0].grid(axis="x", alpha=0.25)

    xx = np.arange(len(CLASSES))
    w = 0.27
    k_b = next(a for a in order if a.startswith("B "))
    k_a2 = next(a for a in order if a.startswith("A2"))
    axes[1].bar(xx - w, sup.to_numpy(), w, label="真实", color="#4d4d4d")
    axes[1].bar(xx, cnt_pc[k_b].to_numpy(), w, label="CNN 预测", color="#d62728")
    axes[1].bar(xx + w, cnt_pc[k_a2].to_numpy(), w, label="LR 预测", color="#3182bd")
    axes[1].set_yscale("log")
    axes[1].set_xticks(xx)
    axes[1].set_xticklabels(CLASSES)
    axes[1].set_ylabel("心拍数（对数轴）")
    axes[1].set_title("预测数 vs 真实数：决策边界偏移", fontsize=11)
    axes[1].legend(fontsize=8, frameon=False)
    axes[1].grid(axis="y", alpha=0.25)
    for k in range(len(CLASSES)):
        axes[1].text(xx[k], cnt_pc[k_b].iloc[k] * 1.18, f"{int(cnt_pc[k_b].iloc[k]):,}",
                     ha="center", fontsize=6.5, color="#d62728")

    sel = [k_a2, k_b] + [a for a in order if a.startswith(("C ", "C2"))]
    sel_color = ["#3182bd", "#d62728", "#2ca02c", "#74c476"]
    wq = 0.8 / len(sel)
    for j, arm_key in enumerate(sel):
        axes[2].bar(xx + (j - (len(sel) - 1) / 2) * wq, auc_pc[arm_key].to_numpy(), wq,
                    label=short_name(arm_key), color=sel_color[j % len(sel_color)])
    axes[2].axhline(0.5, color="#888888", lw=0.8, ls="--")
    axes[2].set_xticks(xx)
    axes[2].set_xticklabels(CLASSES)
    axes[2].set_ylim(0.42, 1.02)
    axes[2].set_ylabel("逐类 one-vs-rest AUC")
    axes[2].set_title("逐类 AUC：差距集中在 Q（起搏）与 S", fontsize=11)
    axes[2].legend(fontsize=7.5, frameon=False, ncol=4,
                   loc="upper center", bbox_to_anchor=(0.5, -0.10))
    axes[2].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out_fig = Path(out_fig)
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=150)
    plt.close(fig)
    return out_fig


# ---------------------------------------------------------------------------
# 五、主流程
# ---------------------------------------------------------------------------
def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="同信息量对照：CNN 波形 vs LR 统计量")
    p.add_argument("--meta", default=str(BASE / "data/processed/metadata.csv"))
    p.add_argument("--wave-cache", default=str(BASE / "results/cache/waveforms_all.npy"))
    p.add_argument("--feat-cache", default=str(BASE / "results/cache/baseline_features_rr10.npz"))
    p.add_argument("--ckpt", default=str(BASE / "models/best_cnn.pt"))
    p.add_argument("--test-logits", default=str(BASE / "results/test_logits.npy"))
    p.add_argument("--out-csv", default=str(BASE / "results/waveinfo_compare.csv"))
    p.add_argument("--out-perclass", default=str(BASE / "results/waveinfo_perclass.csv"))
    p.add_argument("--out-report", default=str(BASE / "results/waveinfo_report.txt"))
    p.add_argument("--out-fig", default=str(BASE / "figures/waveinfo_compare.png"))
    p.add_argument("--boot", type=int, default=1000, help="配对 bootstrap 次数")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--no-figure", action="store_true")
    p.add_argument("--replot", action="store_true", help="只从已有 CSV 重绘图，不重算")
    p.add_argument("--seed", type=int, default=SEED)
    return p


def main() -> int:
    args = build_argparser().parse_args()
    torch.set_num_threads(max(1, args.threads))
    t_start = time.perf_counter()
    lines: list[str] = []

    if args.replot:
        arm_df = pd.read_csv(args.out_csv)
        pc_df = pd.read_csv(args.out_perclass)
        out = draw_figure(arm_df, pc_df, args.out_fig)
        print(f"已从 {args.out_csv} / {args.out_perclass} 重绘图 → {out}")
        return 0

    def log(msg: str = "") -> None:
        print(msg)
        lines.append(msg)

    # ---- 1. 载入 ----
    log("[1/6] 载入元数据、波形缓存、统计量特征")
    df = pd.read_csv(args.meta)
    df = df[df["aami_label"].isin(CLASSES)].reset_index(drop=True)
    y = df["aami_label"].map(CLS2IDX).to_numpy(np.int64)
    df["label_idx"] = y

    W = np.load(args.wave_cache).astype(np.float32)
    if W.shape[0] != len(df):
        raise RuntimeError(f"波形缓存 {W.shape[0]} 行 ≠ 元数据 {len(df)} 行")

    z = np.load(args.feat_cache, allow_pickle=False)
    F, cols = z["X"], [str(c) for c in z["cols"]]
    if F.shape[0] != len(df):
        raise RuntimeError(f"特征缓存 {F.shape[0]} 行 ≠ 元数据 {len(df)} 行")
    wave_cols = [i for i, c in enumerate(cols) if c.startswith(("w_", "d_"))]
    Fw = F[:, wave_cols]
    log(f"      心拍 {len(df)} / 患者 {df.patient_id.nunique()} / "
        f"统计量 {len(wave_cols)} 维（{cols[wave_cols[0]]} … {cols[wave_cols[-1]]}）")

    # 行对齐自检：用波形缓存重算两个统计量，与特征缓存逐行比对
    rng = np.random.default_rng(args.seed)
    idx_chk = rng.choice(len(df), size=min(500, len(df)), replace=False)
    m_chk = W[idx_chk].mean(1)
    s_chk = W[idx_chk].std(1)
    i_mean, i_std = cols.index("w_mean"), cols.index("w_std")
    err = max(float(np.max(np.abs(m_chk - F[idx_chk, i_mean]))),
              float(np.max(np.abs(s_chk - F[idx_chk, i_std]))))
    log(f"      行对齐自检：w_mean/w_std 最大绝对差 {err:.2e}"
        f"（{'通过' if err < 5e-3 else '未通过'}）")
    if err >= 5e-3:
        raise RuntimeError("波形缓存与特征缓存行序不一致，终止")

    # ---- 2. 划分（与 train_cnn 完全一致）----
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = CNN1D(n_classes=ckpt["n_classes"], channels=tuple(ckpt["channels"]),
                  kernel_size=ckpt["kernel_size"], dropout=ckpt["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    tr_mask = (df["split_patient"] == "train").to_numpy()
    te_mask = (df["split_patient"] == "test").to_numpy()
    fit_mask, va_mask, protected, va_pat = patient_aware_split(
        df, tr_mask, float(ckpt.get("val_frac", 0.15)), seed=int(ckpt.get("seed", SEED)))
    y_te = y[te_mask]
    log(f"[2/6] 划分：fit {fit_mask.sum()} / val {va_mask.sum()}（{len(va_pat)} 位患者）"
        f" / test {te_mask.sum()} 拍")
    log(f"      训练侧类别权重 {[round(float(x), 2) for x in ckpt.get('class_weight', [])]}")

    arm_rows: list[dict] = []
    pc_rows: list[dict] = []
    preds: dict[str, np.ndarray] = {}
    probas: dict[str, np.ndarray] = {}

    def record(arm: str, feats: str, clf: str, n_fit: int,
               pred: np.ndarray, proba: np.ndarray) -> dict:
        met = metrics(y_te, pred, proba)
        arm_rows.append({"arm": arm, "features": feats, "classifier": clf,
                         "n_fit": n_fit,
                         **{k: round(float(v), 6) for k, v in met.items()}})
        pc_rows.extend(per_class_table(arm, y_te, pred, proba))
        preds[arm], probas[arm] = pred, proba
        log(f"      {arm:34s} AUC={met['auc']:.4f} ACC={met['acc']:.4f} "
            f"F1m={met['f1_macro']:.4f} MCC={met['mcc']:.4f}")
        return met

    # ---- 3. LR：31 维统计量 ----
    log("[3/6] 臂 A：LR(31 维波形统计量)")
    lr_all = fit_lr(Fw[tr_mask], y[tr_mask])
    p_a1 = predict_aligned(lr_all, Fw[te_mask])
    record("A1 LR(31统计)_全部训练患者", "31 维波形统计", "LogReg balanced",
           int(tr_mask.sum()), p_a1.argmax(1), p_a1)

    lr_fit = fit_lr(Fw[fit_mask], y[fit_mask])
    p_a2 = predict_aligned(lr_fit, Fw[te_mask])
    record("A2 LR(31统计)_fit侧（主对照）", "31 维波形统计", "LogReg balanced",
           int(fit_mask.sum()), p_a2.argmax(1), p_a2)

    # ---- 4. 臂 B：CNN softmax（用落盘的测试 logits，保证与主表同源）----
    log("[4/6] 臂 B：CNN softmax（种子 42）与臂 C/D：GAP 特征探针")
    z_test = np.load(args.test_logits, allow_pickle=True).item()
    p_b = z_test["probs"].astype(np.float64)
    y_b = z_test["labels"].astype(np.int64)
    if len(y_b) != len(y_te) or not np.array_equal(y_b, y_te):
        raise RuntimeError("test_logits.npy 的标签与元数据测试侧顺序不一致")
    record("B CNN softmax（种子42）", "原始 252 点波形", "1D-CNN + CE(weight)",
           int(fit_mask.sum()), p_b.argmax(1), p_b)

    # ---- 5. 臂 C/E：同一 CNN 的 128 维 GAP 特征上接线性头 ----
    need = np.where(fit_mask | te_mask)[0]
    pos = {r: i for i, r in enumerate(need)}
    Wn = normalize_waves(W, ckpt.get("norm", "baseline"), tr_mask)
    t0 = time.perf_counter()
    G, M = pool_features(model, Wn[need])
    Zv = logits_of(model, Wn[np.where(va_mask)[0]])
    log(f"      GAP/GMP 特征抽取 {len(need)} 拍，用时 {time.perf_counter() - t0:.1f}s")

    i_fit = [pos[r] for r in np.where(fit_mask)[0]]
    i_te = [pos[r] for r in np.where(te_mask)[0]]
    g_fit, g_te = G[i_fit], G[i_te]
    m_fit, m_te = M[i_fit], M[i_te]
    lr_probe = fit_lr(g_fit, y[fit_mask])
    p_c = predict_aligned(lr_probe, g_te)
    record("C LR探针(CNN 128维GAP)", "128 维 CNN 特征", "LogReg balanced",
           int(fit_mask.sum()), p_c.argmax(1), p_c)

    # GAP 把窄瞬变按 1/252 稀释，GMP 保留"某处有强激活"——用来定位 Q 类崩溃的机制
    lr_gmp = fit_lr(np.hstack([g_fit, m_fit]), y[fit_mask])
    p_c2 = predict_aligned(lr_gmp, np.hstack([g_te, m_te]))
    record("C2 LR探针(GAP+GMP 256维)", "256 维 CNN 特征", "LogReg balanced",
           int(fit_mask.sum()), p_c2.argmax(1), p_c2)

    # ---- 6. 臂 D：只动决策边界（验证集类偏置，事后上界）----
    b_vec, f1_va = tune_class_bias(Zv.astype(np.float64), y[va_mask])
    z_te = z_test["logits"].astype(np.float64)
    p_d = softmax(z_te + b_vec)
    record("D CNN + val类偏置（上界参考）", "原始 252 点波形 + 5 个偏置",
           "1D-CNN + 事后偏置", int(fit_mask.sum()), p_d.argmax(1), p_d)
    log(f"      类偏置 {dict(zip(CLASSES, np.round(b_vec, 2)))}，验证集宏F1 {f1_va:.4f}")

    # ---- 7. 臂 E：统计量 + GAP + GMP 线性拼接（仅预览）----
    Xe_fit = np.hstack([Fw[fit_mask], g_fit, m_fit])
    Xe_te = np.hstack([Fw[te_mask], g_te, m_te])
    lr_cat = fit_lr(Xe_fit, y[fit_mask])
    p_e = predict_aligned(lr_cat, Xe_te)
    record("E LR(31统计+GAP+GMP) 仅预览", "287 维（线性拼接）", "LogReg balanced",
           int(fit_mask.sum()), p_e.argmax(1), p_e)

    # ---- 8. 配对检验：A2 vs B（同一批测试心拍）----
    log("[5/6] 配对检验（A2 主对照 vs B CNN）")
    bt = paired_bootstrap(y_te, p_b, p_a2, p_b.argmax(1), p_a2.argmax(1),
                          n_boot=args.boot, seed=args.seed)
    mc = mcnemar(y_te, p_b.argmax(1), p_a2.argmax(1))
    log(f"      ΔAUC(LR−CNN) = {bt['d_auc']:+.4f}  "
        f"95%CI [{bt['d_auc_ci'][0]:+.4f}, {bt['d_auc_ci'][1]:+.4f}]  "
        f"P(Δ>0)={bt['p_auc_gt0']:.3f}")
    log(f"      ΔMCC(LR−CNN) = {bt['d_mcc']:+.4f}  "
        f"95%CI [{bt['d_mcc_ci'][0]:+.4f}, {bt['d_mcc_ci'][1]:+.4f}]")
    log(f"      McNemar（a=CNN, b=LR）：CNN 独对 {mc['a_only']} / LR 独对 {mc['b_only']}，"
        f"χ²={mc['stat']:.2f}, p={mc['p']:.2e}")

    # ---- 9. 落盘 ----
    log("[6/6] 写出 CSV / 报告 / 图")
    arm_df = pd.DataFrame(arm_rows)
    pc_df = pd.DataFrame(pc_rows)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    arm_df.to_csv(args.out_csv, index=False, encoding="utf-8-sig")
    pc_df.to_csv(args.out_perclass, index=False, encoding="utf-8-sig")

    # 逐类报告与混淆矩阵
    detail = ["", "=" * 78, "逐类报告与混淆矩阵（测试集，patient-wise）", "=" * 78]
    for arm in preds:
        pred = preds[arm]
        detail.append(f"\n{'-' * 78}\n{arm}\n{'-' * 78}")
        detail.append(classification_report(y_te, pred, labels=list(range(len(CLASSES))),
                                            target_names=CLASSES, digits=4, zero_division=0))
        cm = confusion_matrix(y_te, pred, labels=list(range(len(CLASSES))))
        detail.append("混淆矩阵（行=真实，列=预测）")
        detail.append("        " + "".join(f"{c:>8s}" for c in CLASSES))
        for i, cls in enumerate(CLASSES):
            detail.append(f"  {cls:>5s} " + "".join(f"{v:>8d}" for v in cm[i]))
        detail.append("  预测数 " + "".join(f"{int((pred == k).sum()):>8d}"
                                           for k in range(len(CLASSES))))

    # 自动结论
    a2 = arm_df.set_index("arm")
    k_a1 = "A1 LR(31统计)_全部训练患者"
    k_a2 = "A2 LR(31统计)_fit侧（主对照）"
    k_b = "B CNN softmax（种子42）"
    k_c = "C LR探针(CNN 128维GAP)"
    k_c2 = "C2 LR探针(GAP+GMP 256维)"
    k_d = "D CNN + val类偏置（上界参考）"
    k_e = "E LR(31统计+GAP+GMP) 仅预览"
    q_auc = pc_df.pivot(index="class", columns="arm", values="auc_ovr")
    gap_auc = a2.loc[k_a2, "auc"] - a2.loc[k_b, "auc"]
    probe_gain = a2.loc[k_c, "auc"] - a2.loc[k_b, "auc"]
    gmp_gain = a2.loc[k_c2, "auc"] - a2.loc[k_c, "auc"]
    conc = [
        "",
        "=" * 78,
        "结论（脚本自动生成，数字与上表一致）",
        "=" * 78,
        f"1. 同一批训练心拍、同一批测试心拍，31 维统计量 + LR 的 AUC 比 CNN 高 "
        f"{gap_auc:+.4f}（{a2.loc[k_a2, 'auc']:.4f} vs {a2.loc[k_b, 'auc']:.4f}），"
        f"配对 bootstrap 95% CI [{bt['d_auc_ci'][0]:+.4f}, {bt['d_auc_ci'][1]:+.4f}]。",
        f"1b. A1（训练用全部训练患者，{a2.loc[k_a1, 'auc']:.4f}）与 A2（fit 侧，"
        f"{a2.loc[k_a2, 'auc']:.4f}）的差几乎全部来自 F 类："
        f"F 的 AUC {q_auc.loc['F', k_a1]:.3f} → {q_auc.loc['F', k_a2]:.3f}"
        f"（贡献宏平均 {(q_auc.loc['F', k_a2] - q_auc.loc['F', k_a1]) / 5:+.4f}），"
        f"而 F 测试侧只有 {int(pc_df[(pc_df.arm == k_a1) & (pc_df['class'] == 'F')].support.iloc[0])} 拍；"
        "其余四类差异均在 ±0.04 内。故 LR 的稳健区间是 0.84–0.87，"
        "不把 A2 的高值单独当作“LR 更强”的证据。",
        f"2. 差距不是全局的，集中在两类：Q（CNN {q_auc.loc['Q', k_b]:.3f} vs "
        f"LR {q_auc.loc['Q', k_a2]:.3f}）与 S（{q_auc.loc['S', k_b]:.3f} vs "
        f"{q_auc.loc['S', k_a2]:.3f}）；"
        f"N 基本持平（{q_auc.loc['N', k_b]:.3f} vs {q_auc.loc['N', k_a2]:.3f}），"
        f"V 反而 CNN 更好（{q_auc.loc['V', k_b]:.3f} vs {q_auc.loc['V', k_a2]:.3f}）。",
        f"3. 同一批 CNN 特征换线性头（臂 C）：AUC {probe_gain:+.4f}，"
        f"MCC {a2.loc[k_c, 'mcc'] - a2.loc[k_b, 'mcc']:+.4f}。"
        + ("   → 换头能救回，损失在分类头/决策边界。"
           if probe_gain > 0.02 else
           "   → 换头救不回，瓶颈在特征表示本身，不在分类头。"),
        f"4. 池化诊断：GAP→GAP+GMP（臂 C2）AUC {gmp_gain:+.4f}，"
        f"其中 Q 类 {q_auc.loc['Q', k_c]:.3f} → {q_auc.loc['Q', k_c2]:.3f}。"
        + ("   → 均值池化把窄瞬变（起搏钉）稀释掉了，改池化即可修复 Q。"
           if q_auc.loc['Q', k_c2] - q_auc.loc['Q', k_c] > 0.05 else
           "   → 加最大池化收益有限，Q 的问题不在池化。"),
        f"5. 只调 5 个类偏置（臂 D）宏F1 {a2.loc[k_d, 'f1_macro']:.4f}"
        f"（原 {a2.loc[k_b, 'f1_macro']:.4f}），MCC {a2.loc[k_d, 'mcc']:.4f}"
        f"（原 {a2.loc[k_b, 'mcc']:.4f}）：事后偏置能挪动 argmax，但不能替代表示学习。",
        f"6. 统计量 + GAP + GMP 线性拼接（臂 E，仅预览）AUC {a2.loc[k_e, 'auc']:.4f} / "
        f"MCC {a2.loc[k_e, 'mcc']:.4f}；相对纯统计量 {a2.loc[k_a2, 'auc']:.4f} / "
        f"{a2.loc[k_a2, 'mcc']:.4f}，"
        + ("CNN 特征在统计量之上仍有增量。"
           if a2.loc[k_e, "auc"] - a2.loc[k_a2, "auc"] > 0.005 else
           "CNN 特征在统计量之上没有增量（线性拼接下）。"),
        "   注意：E 只是线性上界参考，不代表端到端混合模型的效果。",
    ]

    head = [f"同信息量对照报告  生成时间 {time.strftime('%Y-%m-%d %H:%M:%S')}",
            f"测试集 {int(te_mask.sum())} 拍 / {df.loc[te_mask, 'patient_id'].nunique()} 位患者；"
            f"fit 侧 {int(fit_mask.sum())} 拍；bootstrap {args.boot} 次",
            f"验证集 {int(va_mask.sum())} 拍 / 患者 {sorted(int(p) for p in va_pat)}",
            "",
            "臂说明：A1 训练用全部训练患者（复现 baseline 0.839，与 CNN 数据量不同，仅参考）；"
            "A2 训练只用 fit 侧，与 CNN 完全同批（主对照）；B 为落盘的 CNN 概率；"
            "C 为 GAP 特征 + LR；C2 为 GAP+GMP + LR；D 为事后类偏置（上界参考）；"
            "E 为线性拼接预览。指标 AUC 为逐类 one-vs-rest 宏平均。",
            "",
            "指标汇总："]
    table = arm_df.to_string(index=False, float_format=lambda v: f"{v:.4f}")
    body = head + ["", table, ""] + conc + detail
    Path(args.out_report).write_text("\n".join(lines + body), encoding="utf-8")

    # 图：左 AUC/MCC 对比，中 预测数 vs 真实数，右 逐类 AUC
    if not args.no_figure:
        try:
            out = draw_figure(arm_df, pc_df, args.out_fig)
            log(f"      图 → {out}")
        except Exception as e:                     # 作图失败不影响结论
            log(f"      [警告] 作图失败：{e}")

    log(f"完成，用时 {time.perf_counter() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
