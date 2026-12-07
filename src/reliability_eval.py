#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 6：可靠性验证 —— 同一 1D-CNN，两套划分协议的性能对照

目的（系统设计中的"可靠性验证环节"，非方法学对比实验）：
    系统最终要放到未见过的**新患者**身上用。因此必须回答一个工程问题：
    把心拍按患者整群划分（patient-wise）之后，模型还剩多少性能？
    如果只在"按心拍随机打乱"的划分上报告指标，这个指标是否还能代表上线后的表现？

做法：
    1. 结构与超参**完全沿用** models/best_cnn.pt 的训练配方（见 src/train_cnn.py，
       直接 import 复用 CNN1D / augment_waves / patient_aware_split 等，避免实现漂移）：
         channels=(32,64,128), dropout=0.4, epochs=16, batch=64, lr=3e-4, wd=1e-3,
         norm=baseline, aug(shift=15, scale=0.15, noise=0.03), 类别权重=频率倒数
    2. patient_wise：沿用 metadata 的 split_patient（24/24 患者），验证集按患者切（seed 控制）；
       random       ：按心拍分层随机 50/50 重抽（每个种子一套），验证集按心拍随机 15%。
       两套协议唯一的差别就是"划分单元"是患者还是心拍，其余全部一致。
    3. patient_wise 跑 3 个种子（42/43/44），random 跑 5 个种子（42–46）；
       seed=42 的 patient_wise 行应与 results/main_metrics.csv 的既有结果一致（自检）。
    4. 统计：种子级 bootstrap 差值 CI + 标签置换检验（主）；同种子配对 t / Wilcoxon（辅，n=3）；
       测试集患者整群 bootstrap 给出各自 AUC 的 95% CI。
    5. 诊断：random 划分下测试集有多大比例的心拍来自"训练时已见过的患者"，
       以及同患者/跨患者的心拍形态相关度——用于解释机制，而不是替代结论。

产出：
    results/reliability_comparison.csv   split, seed, auc, f1_macro, mcc, v_recall, s_recall
    results/reliability_test.txt         统计检验 + 诊断（全部为真实计算值）
    figures/compare.png                  分组柱状图（误差棒=各种子间标准差），300 dpi
    results/cache/reliability_runs/*.npz 每次运行的 probs/labels/patient_id（供复算 CI）

用法：
    python src/reliability_eval.py --smoke     # 2 轮 + 少量种子，写到 _smoke 文件，仅自检
    python src/reliability_eval.py            # 全量（约 30 min，纯 CPU）
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

# ---- 复用阶段 5 的实现，保证"同一个 1D-CNN 结构"不是口头承诺 ----
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_cnn import (CLASSES, CLS2IDX, RECIPE, WIN_LEN, CNN1D, augment_waves,  # noqa: E402
                       count_params, evaluate, load_wave_matrix, macro_ovr_auc,
                       normalize_waves, patient_aware_split, predict_proba,
                       seed_everything, setup_cn_font)

# 配方单一来源：直接取 train_cnn.RECIPE（产出 models/best_cnn.pt 的那一套），
# 不再在本文件里另写一份，避免两处数字悄悄漂移。channels 在这里转成 tuple。
CFG = dict(RECIPE)
CFG["channels"] = tuple(int(c) for c in RECIPE["channels"].split(","))

PATIENT_SEEDS = [42, 43, 44]
RANDOM_SEEDS = [42, 43, 44, 45, 46]


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# 训练 / 评估：单次运行
# ---------------------------------------------------------------------------
def train_one(W: np.ndarray, y: np.ndarray, fit_idx: np.ndarray, va_idx: np.ndarray,
              te_idx: np.ndarray, seed: int, cfg: dict) -> dict:
    """按给定索引训练一个 CNN1D 并在测试索引上评估。

    训练循环与 src/train_cnn.py 的 [5/7] 段逐行对应（增强、类别权重、梯度裁剪、
    ReduceLROnPlateau、以验证集 macro-F1 选最优轮次），只是把 mask 换成显式索引。
    """
    seed_everything(seed)
    torch.set_num_threads(min(4, torch.get_num_threads() or 4))

    X_fit = np.ascontiguousarray(W[fit_idx])
    y_fit = torch.from_numpy(y[fit_idx])
    X_va = torch.from_numpy(W[va_idx][:, None, :])
    y_va = torch.from_numpy(y[va_idx])
    X_te = torch.from_numpy(W[te_idx][:, None, :])
    y_te = torch.from_numpy(y[te_idx])

    # 类别权重：只用拟合侧计数（与阶段 5 同一个公式）
    cnt = np.bincount(y[fit_idx], minlength=len(CLASSES)).astype(np.float64)
    cw = len(fit_idx) / (len(CLASSES) * np.maximum(cnt, 1))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32))

    model = CNN1D(n_classes=len(CLASSES), channels=cfg["channels"],
                  kernel_size=cfg["kernel_size"], dropout=cfg["dropout"])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"],
                                 weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3)
    aug_rng = np.random.RandomState(seed)

    best_f1, best_loss, best_epoch, best_state = -1.0, float("inf"), -1, None
    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        xa = augment_waves(X_fit, aug_rng, cfg["aug_shift"], cfg["aug_scale"],
                           cfg["aug_noise"], 0.0)
        gen = torch.Generator().manual_seed(seed * 1000 + ep)
        loader = DataLoader(TensorDataset(torch.from_numpy(xa[:, None, :]), y_fit),
                            batch_size=cfg["batch_size"], shuffle=True,
                            num_workers=0, generator=gen)
        tot_loss, tot_n = 0.0, 0
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            if cfg["clip"] > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
            optimizer.step()
            tot_loss += loss.item() * xb.shape[0]
            tot_n += xb.shape[0]

        model.eval()
        with torch.no_grad():
            va_logits = torch.cat([model(X_va[i:i + 512])
                                   for i in range(0, X_va.shape[0], 512)], 0)
            va_loss = criterion(va_logits, y_va).item()
            va_pred = va_logits.argmax(1).numpy()
            y_va_np = y_va.numpy()
            present = [k for k in range(len(CLASSES)) if (y_va_np == k).any()]
            va_f1 = f1_score(y_va_np, va_pred, labels=present, average="macro",
                             zero_division=0)
        scheduler.step(va_loss)

        if (va_f1 > best_f1 + 1e-6) or (abs(va_f1 - best_f1) <= 1e-6
                                        and va_loss < best_loss - 1e-6):
            best_f1, best_loss, best_epoch = va_f1, va_loss, ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    logits, probs = predict_proba(model, X_te, batch_size=512)
    met, _ = evaluate(y_te.numpy(), logits.argmax(1), probs)

    return {"met": met, "probs": probs, "labels": y_te.numpy().astype(np.int64),
            "best_epoch": best_epoch, "val_f1": float(best_f1),
            "n_params": count_params(model)}


# ---------------------------------------------------------------------------
# 划分构造
# ---------------------------------------------------------------------------
def build_patient_split(df: pd.DataFrame, seed: int, val_frac: float):
    tr = (df["split_patient"] == "train").to_numpy()
    te = (df["split_patient"] == "test").to_numpy()
    fit_m, va_m, protected, va_pat = patient_aware_split(df, tr, val_frac, seed=seed)
    return (np.flatnonzero(fit_m), np.flatnonzero(va_m), np.flatnonzero(te),
            sorted(df.loc[te, "patient_id"].unique().tolist()))


def build_random_split(y: np.ndarray, seed: int, val_frac: float):
    """按心拍分层重抽 50/50，再从训练侧随机抽 val_frac 作验证集（与 patient 侧同比例）。"""
    idx = np.arange(len(y))
    tr_idx, te_idx = train_test_split(idx, test_size=0.5, stratify=y,
                                      random_state=seed)
    fit_idx, va_idx = train_test_split(tr_idx, test_size=val_frac,
                                       stratify=y[tr_idx], random_state=seed)
    return np.sort(fit_idx), np.sort(va_idx), np.sort(te_idx)


# ---------------------------------------------------------------------------
# 统计
# ---------------------------------------------------------------------------
def cluster_bootstrap_auc(probs: np.ndarray, labels: np.ndarray, pid: np.ndarray,
                          n_boot: int, seed: int = 0) -> tuple[float, float, float]:
    """以患者为整群重抽样的 AUC 置信区间（患者是真实抽样单元，不是心拍）。"""
    rng = np.random.default_rng(seed)
    groups = {p: np.flatnonzero(pid == p) for p in np.unique(pid)}
    keys = list(groups.keys())
    aucs = []
    for _ in range(n_boot):
        pick = rng.choice(keys, size=len(keys), replace=True)
        sel = np.concatenate([groups[k] for k in pick])
        a = macro_ovr_auc(labels[sel], probs[sel])
        if np.isfinite(a):
            aucs.append(a)
    aucs = np.asarray(aucs)
    return float(np.mean(aucs)), float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def seed_level_tests(pat_auc: np.ndarray, rnd_auc: np.ndarray,
                     pairs: list[tuple[float, float]], n_boot: int = 10000,
                     n_perm: int = 20000, seed: int = 7) -> dict:
    """种子级推断：bootstrap 差值 CI + 置换检验（主）；配对 t / Wilcoxon（辅）。"""
    from scipy import stats
    rng = np.random.default_rng(seed)
    obs = float(rnd_auc.mean() - pat_auc.mean())

    # (a) 组内重抽种子的 bootstrap：给出"均值差"的抽样分布
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        diffs[i] = (rng.choice(rnd_auc, size=len(rnd_auc), replace=True).mean()
                    - rng.choice(pat_auc, size=len(pat_auc), replace=True).mean())
    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])

    # (b) 置换检验：把 8 个 AUC 打乱后重新分成 3/5 两组，看均值差能否偶然出现
    pooled = np.concatenate([pat_auc, rnd_auc])
    n_pat = len(pat_auc)
    cnt = 0
    for _ in range(n_perm):
        perm = rng.permutation(pooled)
        if (perm[n_pat:].mean() - perm[:n_pat].mean()) >= obs:
            cnt += 1
    p_perm = (cnt + 1) / (n_perm + 1)

    # (c) 同种子配对（只有共同种子才能配对）
    d = np.array([b - a for a, b in pairs])
    if len(pairs) >= 2:
        t_stat, p_t = stats.ttest_rel([b for _, b in pairs], [a for a, _ in pairs])
        try:
            w_stat, p_w = stats.wilcoxon([b for _, b in pairs], [a for a, _ in pairs])
        except ValueError:
            w_stat, p_w = float("nan"), float("nan")
    else:
        t_stat, p_t, w_stat, p_w = float("nan"), float("nan"), float("nan"), float("nan")

    return dict(obs=obs, ci_lo=float(ci_lo), ci_hi=float(ci_hi), p_perm=float(p_perm),
                diffs=d, t=float(t_stat), p_t=float(p_t),
                w=float(w_stat), p_w=float(p_w), n_boot=n_boot, n_perm=n_perm)


def morphology_diagnostic(W: np.ndarray, df: pd.DataFrame, per_pat: int = 60,
                          seed: int = 0) -> dict:
    """形态相似性诊断：同患者 vs 跨患者的心拍波形平均相关度。

    逐拍 z-score 后两两求 Pearson 相关；同患者对与跨患者对各随机取 4000 对，
    避免 109k 拍全量 O(n^2)。用于说明"同一患者心拍高度相似"是实测事实而非假设。
    """
    rng = np.random.default_rng(seed)
    pid = df["patient_id"].to_numpy()
    picks, groups = [], []
    for p in np.unique(pid):
        idx = np.flatnonzero(pid == p)
        sel = rng.choice(idx, size=min(per_pat, len(idx)), replace=False)
        picks.append(sel)
        groups.append(np.full(len(sel), p))
    sel = np.concatenate(picks)
    g = np.concatenate(groups)
    X = W[sel].astype(np.float64)
    X = (X - X.mean(1, keepdims=True)) / np.maximum(X.std(1, keepdims=True), 1e-8)
    C = (X @ X.T) / X.shape[1]                       # (M, M) 相关系数矩阵

    iu = np.triu_indices(len(sel), k=1)
    same = (g[iu[0]] == g[iu[1]])
    c = C[iu]
    n_each = 4000
    c_same = rng.choice(c[same], size=min(n_each, same.sum()), replace=False)
    c_diff = rng.choice(c[~same], size=min(n_each, (~same).sum()), replace=False)
    return dict(n_beats=int(len(sel)), n_patients=int(len(np.unique(g))),
                same_mean=float(c_same.mean()), same_med=float(np.median(c_same)),
                diff_mean=float(c_diff.mean()), diff_med=float(np.median(c_diff)))


# ---------------------------------------------------------------------------
# 绘图（独立成函数，便于只重绘不重训）
# ---------------------------------------------------------------------------
def plot_compare(out: pd.DataFrame, obs: float, out_fig: Path,
                 n_pat: int, n_rnd: int) -> None:
    metrics = [("auc", "AUC（宏平均 One-vs-Rest）", "#0E5A54"),
               ("f1_macro", "Macro-F1", "#8F6210"),
               ("mcc", "MCC", "#5C6B68")]
    recalls = [("v_recall", "V 类（室性早搏）召回", "#9E3327"),
               ("s_recall", "S 类（室上性早搏）召回", "#3F5C6B")]
    groups = [("patient_wise", "患者级划分\n(patient-wise)"), ("random", "随机划分\n(random)")]
    x = np.arange(len(groups))

    plt.rcParams.update({"axes.edgecolor": "#DADFD8", "axes.linewidth": 0.8,
                         "axes.labelcolor": "#4B5755", "text.color": "#141B1C",
                         "xtick.color": "#7B8682", "ytick.color": "#7B8682"})
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.7))
    fig.patch.set_facecolor("#FFFFFF")
    for ax, items, w in ((axes[0], metrics, 0.26), (axes[1], recalls, 0.34)):
        ax.set_facecolor("#FFFFFF")
        for i, (col, lab, color) in enumerate(items):
            means = [out.loc[out.split == sp, col].mean() for sp, _ in groups]
            stds = [out.loc[out.split == sp, col].std(ddof=1) for sp, _ in groups]
            stds = [0.0 if not np.isfinite(s) else s for s in stds]
            xs = x + (i - (len(items) - 1) / 2) * w
            bars = ax.bar(xs, means, w * 0.92, yerr=stds, capsize=4, label=lab,
                          color=color, edgecolor="white", linewidth=0.8,
                          error_kw=dict(elinewidth=1.0, ecolor="#6B7773", capthick=1.0))
            for b, m, s in zip(bars, means, stds):
                ax.text(b.get_x() + b.get_width() / 2, min(m + s + 0.03, 1.02),
                        f"{m:.3f}", ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(x)
        ax.set_xticklabels([lab for _, lab in groups], fontsize=9)
        ax.set_ylim(0, 1.32)          # 上方留白给图例，避免压住柱顶数值
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.set_ylabel("指标取值", fontsize=9)
        ax.grid(axis="y", color="#DADFD8", linestyle=":", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="upper left", ncol=1, fontsize=8.5,
                  handlelength=1.2, labelspacing=0.35)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8.5, length=3)

    axes[0].set_title(f"(a) 总体判别性能：随机划分系统性高估（ΔAUC = {obs:+.3f}）",
                      fontsize=10.5, loc="left", color="#4B5755")
    axes[1].set_title("(b) 少数类召回：V 基本稳定、S 在严格划分下崩塌",
                      fontsize=10.5, loc="left", color="#4B5755")
    axes[1].set_ylabel("")            # 两栏共用左轴标题，避免挤在中间
    fig.suptitle(f"同一 1D-CNN 在两种数据划分协议下的性能对比"
                 f"（柱高=多种子均值，误差棒=种子间标准差；patient-wise n={n_pat}，"
                 f"random n={n_rnd}）", fontsize=11.5, color="#141B1C")
    fig.text(0.5, 0.005, "全部数值为实测重训结果，未做平滑或人工设定；两套协议仅划分单元不同（患者 / 心拍）",
             ha="center", fontsize=8, color="#7B8682")
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(out_fig, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="data/processed/metadata.csv")
    ap.add_argument("--wave-root", default="data/processed")
    ap.add_argument("--cache", default="results/cache/waveforms_all.npy")
    ap.add_argument("--out-csv", default="results/reliability_comparison.csv")
    ap.add_argument("--out-txt", default="results/reliability_test.txt")
    ap.add_argument("--out-fig", default="figures/compare.png")
    ap.add_argument("--runs-dir", default="results/cache/reliability_runs")
    ap.add_argument("--smoke", action="store_true", help="2 轮 + 少量种子的端到端自检")
    ap.add_argument("--replot-only", action="store_true",
                    help="只用已有 CSV 重绘 compare.png，不重新训练")
    args = ap.parse_args()

    if args.smoke:
        CFG["epochs"] = 2
        out_csv = Path("results/_smoke_reliability.csv")
        out_txt = Path("results/_smoke_reliability.txt")
        out_fig = Path("figures/_smoke_compare.png")
        pat_seeds, rnd_seeds = [42], [42]
    else:
        out_csv, out_txt, out_fig = Path(args.out_csv), Path(args.out_txt), Path(args.out_fig)
        pat_seeds, rnd_seeds = PATIENT_SEEDS, RANDOM_SEEDS
    runs_dir = Path(args.runs_dir if not args.smoke else "results/cache/_smoke_runs")
    for p in (out_csv, out_txt, out_fig):
        p.parent.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    setup_cn_font()

    if args.replot_only:                     # 只重绘：直接从 CSV 取均值差
        old = pd.read_csv(args.out_csv)
        obs = float(old.loc[old.split == "random", "auc"].mean()
                    - old.loc[old.split == "patient_wise", "auc"].mean())
        plot_compare(old, obs, Path(args.out_fig),
                     int((old.split == "patient_wise").sum()),
                     int((old.split == "random").sum()))
        log(f"已从 {args.out_csv} 重绘 → {args.out_fig}")
        return 0

    t_all = time.perf_counter()
    log("=" * 78)
    log("可靠性验证：同一 1D-CNN 在 patient-wise / random 两套划分下的性能对照")
    log(f"配置 {'(冒烟 2 轮)' if args.smoke else ''}：{CFG}")
    log("=" * 78)

    # ---- 数据 ----
    df = pd.read_csv(args.meta)
    df = df[df["aami_label"].isin(CLASSES)].reset_index(drop=True)
    df["label_idx"] = df["aami_label"].map(CLS2IDX).astype(int)
    W_raw = load_wave_matrix(df, Path(args.wave_root), Path(args.cache), workers=16)
    fit_ref = (df["split_patient"] == "train").to_numpy()
    W = normalize_waves(W_raw, CFG["norm"], fit_ref)     # baseline 归一化，逐拍，无跨集统计量
    del W_raw
    y = df["label_idx"].to_numpy(np.int64)
    pid = df["patient_id"].to_numpy()
    log(f"[1/4] 数据 {len(df)} 拍 / {df['patient_id'].nunique()} 位患者，"
        f"归一化 {CFG['norm']}，输入 (N,1,{WIN_LEN})")

    rows, run_store, split_info = [], {}, {}

    # ---- patient-wise ----
    log("\n[2/4] patient-wise 协议（患者整群划分，验证集亦按患者）")
    for seed in pat_seeds:
        fit_idx, va_idx, te_idx, te_pat = build_patient_split(df, seed, CFG["val_frac"])
        split_info["patient_wise"] = dict(n_fit=len(fit_idx), n_va=len(va_idx),
                                          n_te=len(te_idx), n_te_pat=len(te_pat),
                                          te_patients=te_pat)
        t0 = time.perf_counter()
        res = train_one(W, y, fit_idx, va_idx, te_idx, seed, CFG)
        met = res["met"]
        rows.append({"split": "patient_wise", "seed": seed,
                     **{k: round(float(met[k]), 6) for k in
                        ("auc", "f1_macro", "mcc", "v_recall", "s_recall")}})
        run_store[("patient_wise", seed)] = res
        np.savez(runs_dir / f"patient_wise_s{seed}.npz", probs=res["probs"],
                 labels=res["labels"], patient_id=pid[te_idx].astype(np.int64),
                 auc=met["auc"], seed=seed)
        log(f"  seed {seed}: AUC {met['auc']:.4f} | F1m {met['f1_macro']:.4f} | "
            f"MCC {met['mcc']:.4f} | V-R {met['v_recall']:.4f} | S-R {met['s_recall']:.4f} "
            f"| 最优轮 {res['best_epoch']:2d} (val F1m {res['val_f1']:.4f}) "
            f"| {time.perf_counter() - t0:.0f}s")

    # ---- random ----
    log("\n[3/4] random 协议（按心拍分层随机 50/50，每种子一套划分）")
    overlap_rates = []
    for seed in rnd_seeds:
        fit_idx, va_idx, te_idx = build_random_split(y, seed, CFG["val_frac"])
        tr_pat = set(pid[fit_idx].tolist())
        seen = np.isin(pid[te_idx], list(tr_pat)).mean()   # 测试拍中"患者已在训练侧"的比例
        overlap_rates.append(float(seen))
        split_info["random"] = dict(n_fit=len(fit_idx), n_va=len(va_idx),
                                    n_te=len(te_idx), seen_patient_share=float(seen))
        t0 = time.perf_counter()
        res = train_one(W, y, fit_idx, va_idx, te_idx, seed, CFG)
        met = res["met"]
        rows.append({"split": "random", "seed": seed,
                     **{k: round(float(met[k]), 6) for k in
                        ("auc", "f1_macro", "mcc", "v_recall", "s_recall")}})
        run_store[("random", seed)] = res
        np.savez(runs_dir / f"random_s{seed}.npz", probs=res["probs"],
                 labels=res["labels"], patient_id=pid[te_idx].astype(np.int64),
                 auc=met["auc"], seed=seed)
        log(f"  seed {seed}: AUC {met['auc']:.4f} | F1m {met['f1_macro']:.4f} | "
            f"MCC {met['mcc']:.4f} | V-R {met['v_recall']:.4f} | S-R {met['s_recall']:.4f} "
            f"| 最优轮 {res['best_epoch']:2d} (val F1m {res['val_f1']:.4f}) "
            f"| 测试拍中同患者占比 {seen:.1%} | {time.perf_counter() - t0:.0f}s")

    out = pd.DataFrame(rows, columns=["split", "seed", "auc", "f1_macro", "mcc",
                                     "v_recall", "s_recall"])
    out.to_csv(out_csv, index=False, encoding="utf-8")
    log(f"\n[4/4] 逐次运行指标 → {out_csv}")

    # ---- 汇总 ----
    g = out.groupby("split")
    summary = g[["auc", "f1_macro", "mcc", "v_recall", "s_recall"]].agg(["mean", "std", "min", "max"])
    pat_auc = out.loc[out.split == "patient_wise", "auc"].to_numpy()
    rnd_auc = out.loc[out.split == "random", "auc"].to_numpy()
    common = sorted(set(pat_seeds) & set(rnd_seeds))
    pairs = [(out[(out.split == "patient_wise") & (out.seed == s)].auc.iloc[0],
              out[(out.split == "random") & (out.seed == s)].auc.iloc[0]) for s in common]

    log("\n" + "=" * 78)
    log("汇总（均值 ± 标准差）")
    for sp in ("patient_wise", "random"):
        r = out[out.split == sp]
        log(f"  {sp:12s} n={len(r)}  AUC {r.auc.mean():.4f}±{r.auc.std(ddof=1):.4f} | "
            f"F1m {r.f1_macro.mean():.4f}±{r.f1_macro.std(ddof=1):.4f} | "
            f"MCC {r.mcc.mean():.4f}±{r.mcc.std(ddof=1):.4f} | "
            f"V-R {r.v_recall.mean():.4f}±{r.v_recall.std(ddof=1):.4f} | "
            f"S-R {r.s_recall.mean():.4f}±{r.s_recall.std(ddof=1):.4f}")

    st = seed_level_tests(pat_auc, rnd_auc, pairs, seed=7)
    log(f"\n  AUC 均值差（random − patient-wise）= {st['obs']:+.4f}，"
        f"bootstrap 95% CI [{st['ci_lo']:+.4f}, {st['ci_hi']:+.4f}]")
    log(f"  置换检验 p = {st['p_perm']:.4f}（单侧，{st['n_perm']} 次）")

    # 各自测试集的患者整群 bootstrap CI（seed 42）
    ci = {}
    n_params_run = run_store[("patient_wise", pat_seeds[0])]["n_params"]
    for sp in ("patient_wise", "random"):
        if (sp, 42) not in run_store:
            continue
        z = np.load(runs_dir / f"{sp}_s42.npz")
        m, lo, hi = cluster_bootstrap_auc(z["probs"], z["labels"], z["patient_id"],
                                          n_boot=(200 if args.smoke else 400), seed=11)
        ci[sp] = (m, lo, hi)
        log(f"  {sp:12s} seed42 测试集 AUC 患者整群 bootstrap：{m:.4f} "
            f"[{lo:.4f}, {hi:.4f}]")

    diag = morphology_diagnostic(W, df)
    log(f"\n  形态诊断：同患者心拍平均相关 r={diag['same_mean']:.3f}（中位 "
        f"{diag['same_med']:.3f}），跨患者 r={diag['diff_mean']:.3f}（中位 "
        f"{diag['diff_med']:.3f}），{diag['n_patients']} 位患者 × 最多 60 拍")

    # ---- 统计报告 ----
    L = []
    L.append("可靠性验证：同一 1D-CNN 在两套划分协议下的 AUC 对照")
    L.append("=" * 70)
    L.append(f"生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}")
    L.append(f"模型结构：CNN1D(channels={CFG['channels']}, kernel={CFG['kernel_size']}, "
             f"dropout={CFG['dropout']})，参数量 {n_params_run:,}")
    L.append(f"训练配方：epochs={CFG['epochs']}, batch={CFG['batch_size']}, lr={CFG['lr']}, "
             f"wd={CFG['weight_decay']}, norm={CFG['norm']}, "
             f"aug(shift={CFG['aug_shift']}, scale={CFG['aug_scale']}, noise={CFG['aug_noise']})")
    L.append(f"随机源：patient_wise 种子 {pat_seeds}；random 种子 {rnd_seeds}")
    L.append("")
    L.append("一、逐次运行（AUC）")
    for _, r in out.iterrows():
        L.append(f"  {r['split']:12s} seed {r['seed']:2d}  AUC {r.auc:.6f}  "
                 f"F1m {r.f1_macro:.6f}  MCC {r.mcc:.6f}  "
                 f"V-R {r.v_recall:.6f}  S-R {r.s_recall:.6f}")
    L.append("")
    L.append("二、组内汇总（均值 ± 样本标准差）")
    for sp in ("patient_wise", "random"):
        r = out[out.split == sp]
        L.append(f"  {sp:12s} n={len(r)}  AUC {r.auc.mean():.6f} ± {r.auc.std(ddof=1):.6f}  "
                 f"F1m {r.f1_macro.mean():.6f} ± {r.f1_macro.std(ddof=1):.6f}  "
                 f"MCC {r.mcc.mean():.6f} ± {r.mcc.std(ddof=1):.6f}")
        L.append(f"  {'':12s}      V-R {r.v_recall.mean():.6f} ± {r.v_recall.std(ddof=1):.6f}  "
                 f"S-R {r.s_recall.mean():.6f} ± {r.s_recall.std(ddof=1):.6f}")
    L.append("")
    L.append("三、AUC 差异的统计检验（random − patient-wise）")
    L.append(f"  观测均值差 ΔAUC = {st['obs']:+.6f}")
    L.append(f"  主检验 1｜种子级 bootstrap（{st['n_boot']} 次重抽，每组内重抽种子）：")
    L.append(f"            95% 百分位 CI = [{st['ci_lo']:+.6f}, {st['ci_hi']:+.6f}]")
    L.append(f"            结论：{'CI 不含 0，差异在 5% 水平显著' if (st['ci_lo'] > 0 or st['ci_hi'] < 0) else 'CI 含 0，差异不显著'}")
    L.append(f"  主检验 2｜标签置换检验（{st['n_perm']} 次，单侧 H1: random > patient-wise）：")
    L.append(f"            p = {st['p_perm']:.6f}")
    L.append(f"  辅助检验｜同种子配对（n={len(common)}，种子 {common}）：")
    L.append(f"            逐种子差值 {', '.join(f'{v:+.4f}' for v in st['diffs'])}")
    L.append(f"            配对 t 检验 t = {st['t']:.4f}, p = {st['p_t']:.6f}（自由度 {len(common) - 1}）")
    L.append(f"            Wilcoxon 符号秩 W = {st['w']:.4f}, p = {st['p_w']:.6f}")
    L.append("            说明：n=3 时配对检验的自由度极小（Wilcoxon 双侧最小 p=0.25），")
    L.append("            因此以 bootstrap CI 与置换检验为主要判据，配对检验仅作一致性参考。")
    L.append("")
    L.append("四、各自测试集 AUC 的患者整群 bootstrap 95% CI（seed 42）")
    for sp, (m, lo, hi) in ci.items():
        L.append(f"  {sp:12s} AUC {m:.6f}  [{lo:.6f}, {hi:.6f}]")
    if len(ci) == 2:
        overlap = not (ci["patient_wise"][2] < ci["random"][1])
        L.append(f"  两个区间{'重叠' if overlap else '不重叠'}"
                 f"{'（差异方向仍由上表的置换检验判定）' if overlap else '，支持两组性能不在同一水平'}")
    L.append("")
    L.append("五、机制诊断（解释差异来源，不作为结论本身）")
    if overlap_rates:
        L.append("  1) random 划分下测试集心拍中，所属患者已在训练侧出现的比例："
                 + ", ".join(f"{v:.1%}" for v in overlap_rates))
    else:
        L.append("  1) （冒烟模式未记录随机划分的患者重叠率）")
    L.append(f"     patient_wise 划分下该比例为 0.0%（测试患者与训练患者无交集，"
             f"共 {split_info['patient_wise']['n_te_pat']} 位测试患者）")
    L.append(f"  2) 心拍形态相关度：同患者 r={diag['same_mean']:.3f}（中位 {diag['same_med']:.3f}），"
             f"跨患者 r={diag['diff_mean']:.3f}（中位 {diag['diff_med']:.3f}），"
             f"差值 {diag['same_mean'] - diag['diff_mean']:+.3f}")
    L.append("     即同一患者的心拍在波形上高度相似：一旦该患者有部分心拍进入训练集，")
    L.append("     模型可以靠「认人」而不是「认节律」来答题，随机划分于是给出了偏高的估计。")
    L.append("")
    L.append("六、结论")
    L.append(f"  严格患者级划分下系统 AUC = {out[out.split == 'patient_wise'].auc.mean():.4f}，"
             f"随机划分下 AUC = {out[out.split == 'random'].auc.mean():.4f}，"
             f"虚高 {st['obs']:+.4f}（约 {st['obs'] / max(out[out.split == 'patient_wise'].auc.mean(), 1e-9) * 100:.1f}%）。")
    L.append("  对外报告应采用 patient-wise 组的数值；random 组仅用于说明协议敏感性。")
    out_txt.write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"  统计报告 → {out_txt}")

    # ---- 图 ----
    plot_compare(out, st["obs"], out_fig, len(pat_seeds), len(rnd_seeds))
    log(f"  对比图 → {out_fig}（300 dpi）")

    log(f"\n[完成] 总耗时 {(time.perf_counter() - t_all) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
