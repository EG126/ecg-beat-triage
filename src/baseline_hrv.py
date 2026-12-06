#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
轻量降级方案（fallback）：HRV/RR 统计特征 + 波形幅值统计特征 → 逻辑回归 / XGBoost。

设计目标
--------
主模型（深度网络）在 CPU 资源受限或不可用时，用一套"纯 CPU、毫秒级、可解释"的浅层
基线顶上。本脚本只做三件事：

1. 从单拍波形（252 点 @360 Hz）与 RR 间期序列里抽**统计特征**，不做卷积、不做模板匹配；
2. 训练两个模型：带类别权重的 LogisticRegression 与 XGBoost（CPU，hist）；
3. 在 patient-wise / random 两套划分上分别评估，并**逐条（batch=1）测量推理延迟**。

输出
----
- results/baseline_metrics.csv          必需字段（追加写入）
- results/classification_reports.txt    两个模型 × 两套划分的分类报告
- results/baseline_latency_detail.csv   端到端延迟（含特征抽取），补充证据

注意事项（背景见 notes/数据观察.md）
----------------------------------
* RR 特征自带"节律捷径"：V 类（室早）显著提前，单靠 rr_prev 就能捞回一部分。因此本
  基线的定位是"节律 + 形态统计"的**兜底**，其分数不能当作形态学能力的证据。
* rr_next 用了后一拍的位置（离线可得、实时不可得），单独成列，便于后续做消融。
* 特征抽取有两条通路：整条记录一次性滑窗（快，默认）与逐拍读 npy（慢，回退）。
  两条通路等价性由 --selftest 校验。

用法
----
python src/baseline_hrv.py                                    # 全量：两套划分 × 两个模型
python src/baseline_hrv.py --selftest                         # 校验向量化特征 ↔ 单条特征一致
python src/baseline_hrv.py --records 100,106,208 --latency-max 500   # 冒烟
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             matthews_corrcoef, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------------------------
# 全局常量：类别顺序固定，保证 csv / 报告 / 概率列一一对应
# ----------------------------------------------------------------------------
CLASSES = ["N", "S", "V", "F", "Q"]                  # AAMI EC57 五类
CLS2IDX = {c: i for i, c in enumerate(CLASSES)}
SEED = 42                                            # 固定随机种子
WIN_PRE = 90                                         # 窗口内 R 峰名义位置（预处理给定）
WIN_LEN = 252

# 特征列名（顺序即矩阵列序）
WAVE_NAMES = [
    "w_mean", "w_std", "w_min", "w_max", "w_ptp",
    "w_p05", "w_p25", "w_p50", "w_p75", "w_p95", "w_base",
    "w_r_amp", "w_q_dep", "w_s_dep", "w_s_over_r", "w_q_over_r", "w_above_r30",
    "d_mean", "d_std", "d_absmean", "d_max", "d_min", "d_ptp",
    "d_p50abs", "d_p90abs", "d_p99abs",
    "w_energy", "w_rms", "w_skew", "w_kurt", "w_zero_cross_d",
]
RR_NAMES = [
    "rr_prev", "rr_next", "rr_hr", "rr_ratio_np", "rr_delta_np", "rr_n_hist",
    "rr_mean", "rr_std", "rr_min", "rr_max",
    "rr_p05", "rr_p25", "rr_p50", "rr_p75", "rr_p95", "rr_cv",
    "rr_d_mean", "rr_d_std", "rr_d_min", "rr_d_max", "rr_d_absmean",
    "rr_sdsd", "rr_rmssd", "rr_pnn50", "rr_pnn20",
    "rr_z_prev", "rr_prev_over_mean",
]
ALL_NAMES = WAVE_NAMES + RR_NAMES


# ----------------------------------------------------------------------------
# 一、单条样本的特征（供端到端延迟测量与 self-test 使用）
# ----------------------------------------------------------------------------
def wave_features(w: np.ndarray, pre: int = WIN_PRE) -> dict:
    """单拍波形的幅值/形态统计特征（纯统计量，几十微秒/条）。"""
    n = w.shape[0]
    d = np.diff(w)

    # 以 R 峰前 30 点的中位数作为基线，减弱基线漂移
    base = float(np.median(w[:30]))
    # R 峰幅度：名义 R 位置 ±8 点内最大值（对齐抖动 1~2 点，留余量）
    lo, hi = max(0, pre - 8), min(n, pre + 9)
    r_amp = float(np.max(w[lo:hi]) - base)

    p5, p25, p50, p75, p95 = np.percentile(w, [5, 25, 50, 75, 95])
    dp50, dp90, dp99 = np.percentile(np.abs(d), [50, 90, 99])

    q_dep = float(np.min(w[:pre + 4]) - base)     # Q 波方向（R 前）最深点
    s_dep = float(np.min(w[pre:]) - base)         # S 波方向（R 后）最深点
    above = np.count_nonzero(w > base + 0.3 * r_amp)   # 宽度代理：超过 30% R 幅度的点数

    mean, std = float(np.mean(w)), float(np.std(w))
    z = (w - mean) / (std + 1e-6)

    return {
        "w_mean": mean, "w_std": std,
        "w_min": float(np.min(w)), "w_max": float(np.max(w)),
        "w_ptp": float(np.ptp(w)),
        "w_p05": float(p5), "w_p25": float(p25), "w_p50": float(p50),
        "w_p75": float(p75), "w_p95": float(p95), "w_base": base,
        "w_r_amp": r_amp, "w_q_dep": q_dep, "w_s_dep": s_dep,
        "w_s_over_r": s_dep / (abs(r_amp) + 1e-6),
        "w_q_over_r": q_dep / (abs(r_amp) + 1e-6),
        "w_above_r30": float(above),
        "d_mean": float(np.mean(d)), "d_std": float(np.std(d)),
        "d_absmean": float(np.mean(np.abs(d))),
        "d_max": float(np.max(d)), "d_min": float(np.min(d)),
        "d_ptp": float(np.ptp(d)),
        "d_p50abs": float(dp50), "d_p90abs": float(dp90), "d_p99abs": float(dp99),
        "w_energy": float(np.sum(w ** 2) / n), "w_rms": float(np.sqrt(np.mean(w ** 2))),
        "w_skew": float(np.mean(z ** 3)), "w_kurt": float(np.mean(z ** 4)),
        "w_zero_cross_d": float(np.count_nonzero(np.diff(np.signbit(d)))),
    }


def rr_features(rr_prev: float, rr_next: float, hist: np.ndarray) -> dict:
    """RR 间期统计特征；hist 为当前拍**之前**的 RR 序列（因果，最多 K 个）。"""
    h = hist[np.isfinite(hist)]
    f = {
        "rr_prev": rr_prev, "rr_next": rr_next,
        "rr_hr": 60.0 / rr_prev if np.isfinite(rr_prev) and rr_prev > 0 else np.nan,
        "rr_ratio_np": (rr_prev / rr_next) if (np.isfinite(rr_prev) and np.isfinite(rr_next)
                                                and rr_next > 0) else np.nan,
        "rr_delta_np": (rr_prev - rr_next) if (np.isfinite(rr_prev) and np.isfinite(rr_next)) else np.nan,
        "rr_n_hist": float(h.size),
    }
    if h.size >= 2:
        dh = np.diff(h)
        m, s = float(np.mean(h)), float(np.std(h))
        q05, q25, q50, q75, q95 = np.percentile(h, [5, 25, 50, 75, 95])
        f.update({
            "rr_mean": m, "rr_std": s,
            "rr_min": float(np.min(h)), "rr_max": float(np.max(h)),
            "rr_p05": float(q05), "rr_p25": float(q25), "rr_p50": float(q50),
            "rr_p75": float(q75), "rr_p95": float(q95), "rr_cv": s / (m + 1e-6),
            "rr_d_mean": float(np.mean(dh)), "rr_d_std": float(np.std(dh)),
            "rr_d_min": float(np.min(dh)), "rr_d_max": float(np.max(dh)),
            "rr_d_absmean": float(np.mean(np.abs(dh))),
            # 相邻 RR 差：SDSD 与 RMSSD
            "rr_sdsd": float(np.std(dh)), "rr_rmssd": float(np.sqrt(np.mean(dh ** 2))),
            "rr_pnn50": float(np.mean(np.abs(dh) > 0.05)),
            "rr_pnn20": float(np.mean(np.abs(dh) > 0.02)),
            "rr_z_prev": ((rr_prev - m) / (s + 1e-6)) if np.isfinite(rr_prev) else np.nan,
            "rr_prev_over_mean": (rr_prev / (m + 1e-6)) if np.isfinite(rr_prev) else np.nan,
        })
    else:
        for k in RR_NAMES[6:]:
            f[k] = np.nan
    return f


# ----------------------------------------------------------------------------
# 二、批量向量化特征（10 万拍级别必须走这条）
# ----------------------------------------------------------------------------
def wave_matrix(W: np.ndarray, pre: int = WIN_PRE) -> np.ndarray:
    """(B, 252) 波形矩阵 → (B, len(WAVE_NAMES)) 特征矩阵。与 wave_features 逐条等价。"""
    W = np.asarray(W, dtype=np.float64)
    d = np.diff(W, axis=1)
    ad = np.abs(d)

    base = np.median(W[:, :30], axis=1)
    lo, hi = max(0, pre - 8), min(W.shape[1], pre + 9)
    r_amp = W[:, lo:hi].max(axis=1) - base

    p = np.percentile(W, [5, 25, 50, 75, 95], axis=1)          # (5, B)
    dp = np.percentile(ad, [50, 90, 99], axis=1)               # (3, B)
    q_dep = W[:, :pre + 4].min(axis=1) - base
    s_dep = W[:, pre:].min(axis=1) - base
    above = (W > (base + 0.3 * r_amp)[:, None]).sum(axis=1)

    mean = W.mean(axis=1)
    std = W.std(axis=1)
    z = (W - mean[:, None]) / (std[:, None] + 1e-6)

    zc = (np.diff(np.signbit(d).astype(np.int8), axis=1) != 0).sum(axis=1)

    cols = np.column_stack([
        mean, std, W.min(axis=1), W.max(axis=1), np.ptp(W, axis=1),
        p[0], p[1], p[2], p[3], p[4], base,
        r_amp, q_dep, s_dep,
        s_dep / (np.abs(r_amp) + 1e-6), q_dep / (np.abs(r_amp) + 1e-6),
        above,
        d.mean(axis=1), d.std(axis=1), ad.mean(axis=1),
        d.max(axis=1), d.min(axis=1), np.ptp(d, axis=1),
        dp[0], dp[1], dp[2],
        (W ** 2).sum(axis=1) / W.shape[1], np.sqrt((W ** 2).mean(axis=1)),
        (z ** 3).mean(axis=1), (z ** 4).mean(axis=1),
        zc,
    ])
    return cols


def rr_matrix(H: np.ndarray, rr_prev: np.ndarray, rr_next: np.ndarray) -> np.ndarray:
    """H: (B, K) 历史 RR（升序、右侧为最近一拍，首拍位置补 NaN）→ (B, len(RR_NAMES))。"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        n_hist = np.sum(np.isfinite(H), axis=1).astype(float)
        mean = np.nanmean(H, axis=1) if H.size else np.full(len(H), np.nan)
        std = np.nanstd(H, axis=1) if H.size else np.full(len(H), np.nan)
        mn, mx = np.nanmin(H, axis=1), np.nanmax(H, axis=1)
        q = np.nanpercentile(H, [5, 25, 50, 75, 95], axis=1) if H.size else np.full((5, len(H)), np.nan)
        dh = np.diff(H, axis=1) if H.shape[1] >= 2 else np.full((len(H), 0), np.nan)
        d_mean = np.nanmean(dh, axis=1) if dh.size else np.full(len(H), np.nan)
        d_std = np.nanstd(dh, axis=1) if dh.size else np.full(len(H), np.nan)
        d_mn = np.nanmin(dh, axis=1) if dh.size else np.full(len(H), np.nan)
        d_mx = np.nanmax(dh, axis=1) if dh.size else np.full(len(H), np.nan)
        d_abs = np.nanmean(np.abs(dh), axis=1) if dh.size else np.full(len(H), np.nan)
        rmssd = np.sqrt(np.nanmean(dh ** 2, axis=1)) if dh.size else np.full(len(H), np.nan)
        pnn50 = np.nanmean(np.abs(dh) > 0.05, axis=1) if dh.size else np.full(len(H), np.nan)
        pnn20 = np.nanmean(np.abs(dh) > 0.02, axis=1) if dh.size else np.full(len(H), np.nan)

    # 历史不足 2 拍时，除 mean/min/max 外的统计量置 NaN，与单条实现保持一致
    enough = n_hist >= 2
    def mask(a):
        a = np.asarray(a, dtype=np.float64).copy()
        a[~enough] = np.nan
        return a

    std_m, mean_m = mask(std), mask(mean)
    cols = np.column_stack([
        rr_prev, rr_next,
        np.where(np.isfinite(rr_prev) & (rr_prev > 0), 60.0 / np.where(rr_prev > 0, rr_prev, 1), np.nan),
        np.where(np.isfinite(rr_prev) & np.isfinite(rr_next) & (rr_next > 0),
                 rr_prev / np.where(rr_next > 0, rr_next, 1), np.nan),
        np.where(np.isfinite(rr_prev) & np.isfinite(rr_next), rr_prev - rr_next, np.nan),
        n_hist,
        mean_m, std_m, mn, mx,
        mask(q[0]), mask(q[1]), mask(q[2]), mask(q[3]), mask(q[4]),
        mask(std_m / (mean_m + 1e-6)),
        mask(d_mean), mask(d_std), mask(d_mn), mask(d_mx), mask(d_abs),
        mask(d_std), mask(rmssd), mask(pnn50), mask(pnn20),
        np.where(np.isfinite(rr_prev), (rr_prev - mean_m) / (std_m + 1e-6), np.nan),
        np.where(np.isfinite(rr_prev), rr_prev / (mean_m + 1e-6), np.nan),
    ])
    return cols


# ----------------------------------------------------------------------------
# 三、数据装配：整条记录滑窗（快）或逐拍 npy（慢，回退）
# ----------------------------------------------------------------------------
def _load_record_signal(raw_dir: Path, record_id: int) -> np.ndarray:
    """用 wfdb 读取整条记录的物理信号（与 data/prepare_data.py 生成 npy 时同一通路）。"""
    import wfdb
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rec = wfdb.rdrecord(str(raw_dir / str(record_id)), physical=True)
    # 导联选择与预处理一致：优先 MLII，缺失则取 V5（102/104）
    names = [s.upper() for s in rec.sig_name]
    ch = names.index("MLII") if "MLII" in names else names.index("V5")
    return np.asarray(rec.p_signal[:, ch], dtype=np.float32)


def build_features(df: pd.DataFrame, root: Path, rr_window: int, raw_dir: Path | None = None,
                   verbose: bool = True) -> tuple[np.ndarray, list[str]]:
    """返回 (X float32 [n, 58], 列名)。逐记录滑窗，避免 10 万次小文件 I/O。"""
    n = len(df)
    X = np.empty((n, len(ALL_NAMES)), dtype=np.float32)
    df = df.reset_index(drop=True)

    order_by_rec = df.groupby("record_id", sort=False).indices  # {rid: 行号数组（已按行序）}
    t_load = 0.0
    done = 0
    for rid, rows in order_by_rec.items():
        rows = np.asarray(rows)
        g = df.iloc[rows]
        samp = g["r_peak_sample"].to_numpy(dtype=np.int64)
        fs = float(g["fs"].iloc[0])

        # --- 波形窗口
        if raw_dir is not None and (raw_dir / f"{rid}.hea").exists():
            t0 = time.perf_counter()
            sig = _load_record_signal(raw_dir, rid)
            t_load += time.perf_counter() - t0
            idx = samp[:, None] + np.arange(-WIN_PRE, WIN_PRE + WIN_LEN - 2 * WIN_PRE, dtype=np.int64)[None, :]
            idx = np.clip(idx, 0, sig.size - 1)
            W = sig[idx]
        else:                                    # 回退：逐拍读 npy
            W = np.stack([np.load(root / p) for p in g["waveform_path"].to_numpy()])

        # --- RR 历史矩阵（因果，升序；按 beat_index 对齐，不假设编号连续）
        bix = g["beat_index"].to_numpy(dtype=np.int64)
        r = samp.astype(float)
        rr_full = np.full(int(bix.max()) + 1 if bix.size else 1, np.nan)
        rr_full[bix[1:]] = np.diff(r) / fs
        pos = bix[:, None] + np.arange(-rr_window, 0)[None, :]
        H = np.where(pos >= 0, rr_full[np.clip(pos, 0, rr_full.size - 1)], np.nan)

        Xw = wave_matrix(W)
        Xr = rr_matrix(H, g["rr_prev"].to_numpy(dtype=float), g["rr_next"].to_numpy(dtype=float))
        X[rows, : len(WAVE_NAMES)] = Xw
        X[rows, len(WAVE_NAMES):] = Xr

        done += len(rows)
        if verbose and done % 20000 < len(rows):
            print(f"  [特征] {done}/{n} 拍 …", flush=True)

    if verbose:
        print(f"  [特征] 完成：{X.shape[0]} 行 × {X.shape[1]} 列；整条记录读取累计 {t_load:.1f} s")
    return X, list(ALL_NAMES)


# ----------------------------------------------------------------------------
# 四、评估与延迟
# ----------------------------------------------------------------------------
def macro_ovr_auc(y_true: np.ndarray, proba: np.ndarray) -> float:
    """one-vs-rest 宏平均 AUC：逐类二值化后取 AUC 再平均（避免已废弃的 multi_class 参数）。"""
    aucs = []
    for k in range(len(CLASSES)):
        yk = (y_true == k).astype(int)
        if yk.min() == yk.max():
            continue
        aucs.append(roc_auc_score(yk, proba[:, k]))
    return float(np.mean(aucs)) if aucs else float("nan")


def evaluate(y_true, y_pred, proba) -> tuple[dict, str]:
    rep = classification_report(y_true, y_pred, labels=list(range(len(CLASSES))),
                                target_names=CLASSES, digits=4, zero_division=0)
    met = {
        "auc": macro_ovr_auc(y_true, proba),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "acc": accuracy_score(y_true, y_pred),
        "v_recall": recall_score(y_true, y_pred, labels=[CLS2IDX["V"]], average="macro", zero_division=0),
        "s_recall": recall_score(y_true, y_pred, labels=[CLS2IDX["S"]], average="macro", zero_division=0),
    }
    return met, rep


def measure_latency(predict_one, n: int, max_n: int = 0) -> tuple[float, float, int]:
    """batch=1 逐条推理 → (均值 ms, p95 ms, 实际测量条数)。"""
    k = n if max_n <= 0 else min(n, max_n)
    lat = np.empty(k, dtype=np.float64)
    for i in range(k):
        t0 = time.perf_counter()
        predict_one(i)
        lat[i] = (time.perf_counter() - t0) * 1000.0
    return float(lat.mean()), float(np.percentile(lat, 95)), k


# ----------------------------------------------------------------------------
# 五、主流程
# ----------------------------------------------------------------------------
def selftest(df: pd.DataFrame, root: Path, raw_dir: Path, k: int = 200) -> int:
    """校验：向量化矩阵 ↔ 单条 dict 实现一致；记录级滑窗 ↔ npy 内容一致。

    注意 sample 必须是**整条记录**（beat_index 连续），否则 RR 历史无法复现，
    这与真实推理时"沿记录顺序逐拍预测"的前提一致。
    """
    recs = [r for r in (100, 106, 208) if r in set(df.record_id)] or list(df.record_id.unique())[:3]
    sub = df[df.record_id.isin(recs)].reset_index(drop=True)
    X, cols = build_features(sub, root, 10, raw_dir, verbose=False)
    rng = np.random.default_rng(SEED)
    pick = rng.choice(len(sub), size=min(k, len(sub)), replace=False)

    # 1) 矩阵特征 vs 单条特征
    rr_seq = {}
    for rid, g in df.groupby("record_id", sort=False):
        r = g["r_peak_sample"].to_numpy(float)
        rr_seq[rid] = np.concatenate(([np.nan], np.diff(r) / float(g["fs"].iloc[0])))
    bad = []
    for i in pick:
        row = sub.iloc[i]
        w = np.load(root / row.waveform_path).astype(np.float64)
        h = rr_seq[row.record_id][max(0, int(row.beat_index) - 10): int(row.beat_index)]
        f = wave_features(w)
        f.update(rr_features(row.rr_prev, row.rr_next, h))
        a = np.array([f[c] for c in cols], dtype=float)
        b = X[i].astype(float)
        if not np.allclose(a, b, rtol=1e-5, atol=1e-5, equal_nan=True):
            j = int(np.nanargmax(np.abs(a - b)))
            bad.append((int(i), cols[j], float(a[j]), float(b[j])))
    print(f"[selftest1] 向量化 vs 单条：{len(pick) - len(bad)}/{len(pick)} 一致"
          + (f"；不一致 {bad[:3]}" if bad else ""))

    # 2) 记录级滑窗 vs npy 文件
    if raw_dir is not None:
        diffs = []
        for i in pick[:40]:
            row = sub.iloc[i]
            w_npy = np.load(root / row.waveform_path)
            sig = _load_record_signal(raw_dir, int(row.record_id))
            s = int(row.r_peak_sample)
            diffs.append(float(np.max(np.abs(sig[s - WIN_PRE: s + WIN_LEN - WIN_PRE] - w_npy))))
        print(f"[selftest2] 记录滑窗 vs npy 最大绝对差：{max(diffs):.3e}")

    # 3) 数值健康度
    n_inf = int(np.isinf(X).sum())
    print(f"[selftest3] inf 数量 {n_inf}；NaN 占比 {np.isnan(X).mean() * 100:.2f}%；"
          f"形状 {X.shape}")
    return 0 if not bad and n_inf == 0 else 1


def main() -> int:
    p = argparse.ArgumentParser(description="HRV/RR 统计特征 + XGBoost 轻量基线（CPU）")
    p.add_argument("--metadata", default="data/processed/metadata.csv", help="元数据 csv")
    p.add_argument("--root", default="data/processed", help="波形 npy 根目录")
    p.add_argument("--raw", default="data/raw/mitdb", help="原始 WFDB 记录目录（记录级快速通路）")
    p.add_argument("--source", choices=["auto", "records", "npy"], default="auto",
                   help="波形来源：auto=有原始记录则整条读取，否则逐拍 npy")
    p.add_argument("--out", default="results/baseline_metrics.csv", help="指标 csv（追加）")
    p.add_argument("--report", default="results/classification_reports.txt", help="分类报告文本")
    p.add_argument("--latency-detail", default="results/baseline_latency_detail.csv",
                   help="端到端延迟明细 csv")
    p.add_argument("--rr-window", type=int, default=10, help="HRV 统计使用的历史 RR 个数")
    p.add_argument("--seed", type=int, default=SEED, help="随机种子")
    p.add_argument("--limit", type=int, default=0, help="仅取前 N 行（调试）")
    p.add_argument("--records", default="", help="仅用指定记录，逗号分隔（调试）")
    p.add_argument("--latency-max", type=int, default=0, help="延迟测量最多条数（0=全测试集）")
    p.add_argument("--e2e-samples", type=int, default=2000, help="端到端延迟抽样条数")
    p.add_argument("--cache", default="results/cache/baseline_features.npz",
                   help="特征缓存（空串禁用；仅全量时生效）")
    p.add_argument("--fresh", action="store_true", help="清空已有指标 csv 后重写")
    p.add_argument("--selftest", action="store_true", help="只做特征一致性自检")
    args = p.parse_args()

    np.random.seed(args.seed)
    root, meta_p = Path(args.root), Path(args.metadata)
    raw_dir = Path(args.raw) if args.source in ("auto", "records") else None
    if raw_dir is not None and not (raw_dir / "100.hea").exists():
        print(f"[提示] 原始记录目录 {raw_dir} 不可用，回退到逐拍 npy")
        raw_dir = None
    if not meta_p.exists():
        print(f"[错误] 找不到 {meta_p}", file=sys.stderr)
        return 2

    t_all = time.perf_counter()
    print(f"[1/5] 读取 {meta_p}")
    df = pd.read_csv(meta_p)
    if args.records:
        keep = {int(x) for x in args.records.split(",") if x.strip()}
        df = df[df["record_id"].isin(keep)]
    if args.limit > 0:
        df = df.iloc[: args.limit]
    df = df[df["aami_label"].isin(CLASSES)].reset_index(drop=True)
    y = df["aami_label"].map(CLS2IDX).to_numpy(dtype=np.int64)
    print(f"      {len(df)} 拍 / {df.patient_id.nunique()} 患者 / "
          f"类别 {df.aami_label.value_counts().to_dict()}")
    print(f"      波形来源：{'整条记录（wfdb）' if raw_dir is not None else '逐拍 npy'}")

    if args.selftest:
        return selftest(df, root, raw_dir)

    print(f"[2/5] 抽取特征（波形统计 + RR/HRV，窗口={args.rr_window}）")
    cache_p = None
    if args.cache and not args.records and args.limit == 0:
        cp = Path(args.cache)
        cache_p = cp.with_name(f"{cp.stem}_rr{args.rr_window}.npz")
    if cache_p is not None and cache_p.exists():
        z = np.load(cache_p, allow_pickle=False)
        if z["X"].shape[0] == len(df):
            X, cols = z["X"], [str(c) for c in z["cols"]]
            print(f"      命中缓存 {cache_p}（跳过波形遍历）")
        else:
            cache_p, X, cols = None, None, None
    else:
        X, cols = None, None
    if X is None:
        X, cols = build_features(df, root, args.rr_window, raw_dir)
        if cache_p is not None:
            cache_p.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache_p, X=X, cols=np.array(cols, dtype="<U32"))
            print(f"      特征已缓存 → {cache_p}")
    assert cols == ALL_NAMES
    print(f"      特征维度 {len(cols)}，缺失值占比 {np.isnan(X).mean() * 100:.2f}%")

    splits = [("patient_wise", "split_patient"), ("random", "split_random")]
    results, reports, lat_detail = [], [], []

    from xgboost import XGBClassifier

    for sname, scol in splits:
        tr = (df[scol] == "train").to_numpy()
        te = (df[scol] == "test").to_numpy()
        if tr.sum() == 0 or te.sum() == 0 or len(np.unique(y[tr])) < 2:
            print(f"\n[跳过] 划分 {sname}: 训练 {tr.sum()} / 测试 {te.sum()}，类别不足")
            continue
        Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
        print(f"\n[3/5] 划分 {sname}: 训练 {Xtr.shape[0]} / 测试 {Xte.shape[0]} 拍")
        print(f"      训练类别 { {CLASSES[k]: int(v) for k, v in zip(*np.unique(ytr, return_counts=True))} }")
        print(f"      测试类别 { {CLASSES[k]: int(v) for k, v in zip(*np.unique(yte, return_counts=True))} }")

        # 类别权重：多分类下 XGBoost 的 scale_pos_weight 不适用，用样本权重等价实现
        cnt = np.bincount(ytr, minlength=len(CLASSES)).astype(np.float64)
        cw = len(ytr) / (len(CLASSES) * np.maximum(cnt, 1))
        sample_w = cw[ytr]
        print("      类别权重 N/S/V/F/Q = " + " / ".join(f"{v:.2f}" for v in cw))

        # --- 模型 1：LogisticRegression(class_weight='balanced')
        lr = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", random_state=args.seed,
                                       max_iter=2000, solver="lbfgs")),
        ])
        t0 = time.perf_counter()
        lr.fit(Xtr, ytr)
        t_fit_lr = time.perf_counter() - t0

        # --- 模型 2：XGBoost（CPU hist；类别平衡用样本权重）
        xgb = XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            subsample=0.9, colsample_bytree=0.8, min_child_weight=1.0,
            reg_lambda=1.0, objective="multi:softprob", num_class=len(CLASSES),
            tree_method="hist", device="cpu", n_jobs=8,
            random_state=args.seed, eval_metric="mlogloss", verbosity=0,
        )
        t0 = time.perf_counter()
        xgb.fit(Xtr, ytr, sample_weight=sample_w)
        t_fit_xgb = time.perf_counter() - t0

        for mname, model, t_fit in (("logreg", lr, t_fit_lr), ("xgboost", xgb, t_fit_xgb)):
            t0 = time.perf_counter()
            proba = model.predict_proba(Xte)
            t_batch = time.perf_counter() - t0
            order = np.argsort(np.asarray(model.classes_))     # 概率列对齐到固定类别序
            proba = proba[:, order]
            pred = np.argmax(proba, axis=1)

            met, rep = evaluate(yte, pred, proba)

            lat_mean, lat_p95, lat_n = measure_latency(
                lambda i, _X=Xte, _m=model: _m.predict_proba(_X[i: i + 1]),
                Xte.shape[0], args.latency_max)

            print(f"      {mname:8s} AUC={met['auc']:.4f} F1m={met['f1_macro']:.4f} "
                  f"MCC={met['mcc']:.4f} ACC={met['acc']:.4f} "
                  f"V-R={met['v_recall']:.4f} S-R={met['s_recall']:.4f} | "
                  f"fit {t_fit:.1f}s 批量 {t_batch:.2f}s 单条 {lat_mean:.3f}ms@p95 {lat_p95:.3f}ms")

            results.append({"split": sname, "model": mname,
                            **{k: round(float(v), 6) for k, v in met.items()},
                            "latency_ms": round(lat_mean, 4),
                            "latency_p95_ms": round(lat_p95, 4)})
            reports.append(f"\n{'=' * 78}\n划分: {sname} | 模型: {mname}\n"
                           f"训练 {Xtr.shape[0]} / 测试 {Xte.shape[0]} 拍 | 样本权重 "
                           + "/".join(f"{c}:{v:.2f}" for c, v in zip(CLASSES, cw)) + "\n"
                           f"训练耗时 {t_fit:.1f}s；批量推理 {t_batch:.2f}s；"
                           f"单条延迟 {lat_mean:.3f} ms (p95 {lat_p95:.3f} ms, n={lat_n})\n" + rep)

            # --- 端到端延迟：读一条样本 + 抽特征 + 推理（抽样）
            if args.e2e_samples > 0:
                rng = np.random.default_rng(args.seed)
                idx = rng.choice(Xte.shape[0], size=min(args.e2e_samples, Xte.shape[0]), replace=False)
                te_rows = df[te].reset_index(drop=True)
                seq = {rid: np.concatenate(([np.nan], np.diff(g.r_peak_sample.to_numpy(float))
                                            / float(g.fs.iloc[0])))
                       for rid, g in te_rows.groupby("record_id", sort=False)}
                e2e = np.empty(len(idx))
                for j, i in enumerate(idx):
                    row = te_rows.iloc[i]
                    bi = int(row.beat_index)
                    t0 = time.perf_counter()
                    wv = np.load(root / row.waveform_path).astype(np.float64)
                    hist = seq[row.record_id][max(0, bi - args.rr_window): bi]
                    fv = wave_features(wv)
                    fv.update(rr_features(row.rr_prev, row.rr_next, hist))
                    model.predict_proba(np.array([[fv[c] for c in cols]], dtype=np.float32))
                    e2e[j] = (time.perf_counter() - t0) * 1000.0
                lat_detail.append({"split": sname, "model": mname, "n": len(idx),
                                   "e2e_mean_ms": round(float(e2e.mean()), 4),
                                   "e2e_p95_ms": round(float(np.percentile(e2e, 95)), 4)})
                print(f"               端到端(读npy+抽特征+推理) {e2e.mean():.3f} ms/条 "
                      f"(p95 {np.percentile(e2e, 95):.3f} ms)")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cols_out = ["split", "model", "auc", "f1_macro", "mcc", "acc",
                "v_recall", "s_recall", "latency_ms", "latency_p95_ms"]
    dfm = pd.DataFrame(results)[cols_out]
    if out.exists() and not args.fresh:
        dfm.to_csv(out, mode="a", header=False, index=False, encoding="utf-8")
    else:
        dfm.to_csv(out, index=False, encoding="utf-8")
    Path(args.report).write_text("".join(reports), encoding="utf-8")
    if lat_detail:
        pd.DataFrame(lat_detail).to_csv(args.latency_detail, index=False, encoding="utf-8")

    print(f"\n[4/5] 指标已写入 {out}")
    print(f"[5/5] 分类报告 {args.report}；端到端延迟明细 {args.latency_detail}")
    print(f"      总耗时 {time.perf_counter() - t_all:.1f}s")
    print("\n" + dfm.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
