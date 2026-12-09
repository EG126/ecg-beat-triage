#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 5：系统主推理模型 —— 轻量 1D-CNN（纯 CPU）

输入：data/processed 下的单导联心拍波形（N, 1, L），L=252（R 峰前 90 + 后 162 点，360 Hz）
输出：
    models/best_cnn.pt              验证集最优权重（含结构超参，供阶段 6/7 复用）
    results/main_metrics.csv        patient-wise 测试集指标，字段与阶段 3 完全一致
    results/test_logits.npy         测试集 logits / probs / labels（供阶段 6 校准与转诊规则）
    results/system_profile.csv      参数量、模型大小、训练耗时、单条推理延迟
    figures/training_curve.png      训练/验证 loss 与 accuracy 曲线（中文标注）

结构（见 notes/模型选择.md）：
    Conv1d(1→32)+BN+ReLU+MaxPool → Conv1d(32→64)+BN+ReLU+MaxPool →
    Conv1d(64→128)+BN+ReLU+MaxPool → AdaptiveAvgPool1d(1) → Dropout → Linear(128→5)
    * 保持 (N, C, L) 特征图输出，阶段 7 的 1D Grad-CAM 可直接挂在 features 上。

用法：
    python src/train_cnn.py --smoke                 # 每类 10 条冒烟测试
    python src/train_cnn.py                         # 全量训练 + 评估（默认即交付配方）
    python src/train_cnn.py --epochs 25 --threads 4 # 自定义轮数与线程

注意：所有超参默认值都取自模块级 RECIPE，它就是产出 models/best_cnn.pt 的那套配方
（16 轮 / batch 64 / lr 3e-4 / wd 1e-3 / dropout 0.4 / baseline 归一化 / aug 15-0.15-0.03）。
直接 `python src/train_cnn.py` 与仓库里的权重应当一致；改任何一个默认值都必须同步重训下游
（main_metrics、test_logits、校准温度、转诊阈值、Grad-CAM 统计）。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")  # 无界面后端，避免笔记本弹窗
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             matthews_corrcoef, recall_score, roc_auc_score)

# ----------------------------------------------------------------------------
# 常量：与阶段 1/3 保持一致
# ----------------------------------------------------------------------------
CLASSES = ["N", "S", "V", "F", "Q"]          # AAMI EC57 五类
CLS2IDX = {c: i for i, c in enumerate(CLASSES)}
WIN_PRE, WIN_POST = 90, 162                   # 与 data/processed/summary.json 一致
WIN_LEN = WIN_PRE + WIN_POST                  # 252

# ----------------------------------------------------------------------------
# 配方唯一来源：产出 models/best_cnn.pt 的那一次训练。
# 权重自带可核对的元信息（seed=42 / epochs=16 / best_epoch=11 / norm=baseline /
# class_weight / win 90-162），`torch.load('models/best_cnn.pt')` 即可对照；
# 学习率、权重衰减、增广强度等只写在本文件，仓库不依赖任何本地日志（*.log 不入库）。
# ----------------------------------------------------------------------------
# argparse 默认值、reliability_eval.py 的重训对照都从这里取值，
# 保证"README 命令跑出来的模型"与"仓库里交付的权重"是同一套配方。
RECIPE = dict(
    epochs=16, batch_size=64, lr=3e-4, weight_decay=1e-3, dropout=0.4,
    aug_shift=15, aug_scale=0.15, aug_noise=0.03, aug_warp=0.0,
    norm="baseline", clip=1.0, val_frac=0.15,
    channels="32,64,128", kernel_size=5, sched="plateau", seed=42,
)


# ----------------------------------------------------------------------------
# 一、工具函数
# ----------------------------------------------------------------------------
def seed_everything(seed: int = 42) -> None:
    """固定所有随机源，保证 CPU 上可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)          # 无 CUDA 时为空操作
    os.environ["PYTHONHASHSEED"] = str(seed)
    # CPU 上不强开 use_deterministic_algorithms：部分卷积后端会直接报错，
    # 手动播种 + num_workers=0 已足以在笔记本上复现。


def setup_cn_font() -> None:
    """图表中文字体（Windows 自带微软雅黑 / 黑体）。"""
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def log(msg: str) -> None:
    print(msg, flush=True)


# ----------------------------------------------------------------------------
# 二、数据载入
# ----------------------------------------------------------------------------
def load_wave_matrix(df: pd.DataFrame, root: Path, cache: Path | None,
                     use_cache: bool = True, workers: int = 16) -> np.ndarray:
    """按 metadata 行序载入波形，返回 (N, L) float32。

    109k 个小 npy 逐个读取在 Windows 上受文件系统延迟限制（约 12 ms/个，串行需 20 min），
    改为线程池并发读取隐藏 IO 延迟（np.load 读文件时释放 GIL）；
    第一次读完后缓存为单个大矩阵，后续运行直接命中。
    """
    n = len(df)
    if use_cache and cache is not None and cache.exists():
        try:
            arr = np.load(cache)
            if arr.shape[0] == n:
                log(f"  [数据] 命中波形缓存 {cache}：{arr.shape}")
                return arr.astype(np.float32, copy=False)
            log(f"  [数据] 缓存行数 {arr.shape[0]} ≠ {n}，重建")
        except Exception as e:  # 缓存损坏时静默重建
            log(f"  [数据] 缓存读取失败（{e}），重建")

    W = np.empty((n, WIN_LEN), dtype=np.float32)
    t0 = time.perf_counter()
    paths = [str(root / p) for p in df["waveform_path"].tolist()]

    def _read(p: str) -> np.ndarray:
        w = np.load(p).astype(np.float32).ravel()
        if w.shape[0] != WIN_LEN:
            raise ValueError(f"波形长度异常：{p} -> {w.shape[0]}，期望 {WIN_LEN}")
        return w

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for i, w in enumerate(ex.map(_read, paths, chunksize=64)):
            W[i] = w
            if (i + 1) % 20000 == 0:
                log(f"  [数据] {i + 1}/{n} …（{time.perf_counter() - t0:.1f} s）")
    log(f"  [数据] 载入 {n} 拍，用时 {time.perf_counter() - t0:.1f} s（{workers} 线程）")

    if use_cache and cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, W)
        log(f"  [数据] 波形已缓存 → {cache}")
    return W


def zscore_per_beat(W: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """逐拍 z-score：消除导联增益/电极偏置差异，保留形态。

    不使用全局标准化，避免把"某患者幅度大"这一与类别无关的信息当成特征。
    """
    mu = W.mean(axis=1, keepdims=True)
    sd = W.std(axis=1, keepdims=True)
    sd = np.maximum(sd, eps)
    return ((W - mu) / sd).astype(np.float32)


def normalize_waves(W: np.ndarray, mode: str, fit_mask: np.ndarray) -> np.ndarray:
    """按指定方式归一化波形。

    mode:
      perbeat  —— 逐拍 z-score（默认）。最稳健，但丢弃绝对幅度信息；
      baseline —— 只减每拍基线（前 30 点中位数），保留 mV 绝对幅度；
      global   —— 全数据集（训练侧）均值方差标准化，保留幅度但含患者增益差异；
      rpeak    —— 减每拍基线后再除以 R 峰幅度，使 R=1；与"Q/R、S/R 相对幅度"这类
                  手工特征的尺度不变性一致，跨患者更稳定。
    阶段 7 的 Grad-CAM 必须使用与训练一致的 mode，故 mode 写入模型 checkpoint。
    """
    if mode == "perbeat":
        return zscore_per_beat(W)
    if mode == "baseline":
        base = np.median(W[:, :30], axis=1, keepdims=True)
        return (W - base).astype(np.float32)
    if mode == "rpeak":
        base = np.median(W[:, :30], axis=1, keepdims=True)
        lo, hi = max(0, WIN_PRE - 8), min(W.shape[1], WIN_PRE + 9)
        ramp = (W[:, lo:hi].max(axis=1, keepdims=True) - base)
        ramp = np.maximum(ramp, 0.05)                 # 防止平线/低幅拍放大噪声
        return ((W - base) / ramp).astype(np.float32)
    if mode == "global":
        mu = float(W[fit_mask].mean())
        sd = float(max(W[fit_mask].std(), 1e-6))
        return ((W - mu) / sd).astype(np.float32)
    raise ValueError(f"未知归一化方式：{mode}")


def augment_waves(X: np.ndarray, rng: np.random.RandomState, shift: int = 10,
                  scale: float = 0.1, noise: float = 0.02, warp: float = 0.0,
                  chunk: int = 8192) -> np.ndarray:
    """训练集在线增强：随机时移 ±shift、幅度缩放 ±scale、高斯白噪声。

    仅训练时使用（验证/测试不增强）。病人之间电极位置、增益差异大，
    增强能显著缓解 patient-wise 下的过拟合。
    时移采用**边缘复制**填充而非 np.roll，避免 R 峰从窗口另一端绕回造成伪形态。
    """
    n, L = X.shape
    out = np.empty_like(X)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        blk = X[s:e].copy()
        b = e - s
        if scale > 0:
            blk *= rng.uniform(1 - scale, 1 + scale, size=(b, 1)).astype(np.float32)
        if shift > 0:
            sh = rng.randint(-shift, shift + 1, size=b)
            idx = np.clip(np.arange(L)[None, :] - sh[:, None], 0, L - 1)
            blk = np.take_along_axis(blk, idx, axis=1)
        if warp > 0:
            # 时域伸缩：模拟心率快慢变化与 QRS 宽度差异（以 R 峰位置为中心重采样）
            sp = rng.uniform(1 - warp, 1 + warp, size=(b, 1)).astype(np.float32)
            idx = ((np.arange(L, dtype=np.float32)[None, :] - WIN_PRE) * sp + WIN_PRE)
            blk = np.take_along_axis(blk, np.clip(idx, 0, L - 1).astype(np.int64), axis=1)
        if noise > 0:
            blk += rng.normal(0.0, noise, size=blk.shape).astype(np.float32)
        out[s:e] = blk
    return out


# ----------------------------------------------------------------------------
# 三、网络
# ----------------------------------------------------------------------------
def conv_block(cin: int, cout: int, k: int = 5) -> nn.Sequential:
    """一个卷积块：Conv1d + BatchNorm1d + ReLU + MaxPool1d。

    padding = k // 2 使卷积输出长度与输入一致（等价于 padding='same'），
    长度只由 MaxPool1d(2) 逐级减半：252 → 126 → 63 → 31。
    """
    return nn.Sequential(
        nn.Conv1d(cin, cout, kernel_size=k, stride=1, padding=k // 2, bias=True),
        nn.BatchNorm1d(cout),                 # num_features = 本块输出通道数
        nn.ReLU(inplace=True),
        nn.MaxPool1d(kernel_size=2, stride=2),
    )


class CNN1D(nn.Module):
    """轻量 1D-CNN：3 个卷积块 + 全局平均池化 + 全连接分类头。

    参数量 ≈ 5.3 万，纯 CPU 可训练；forward 可选返回最后一层特征图 (N, C, L')，
    供阶段 7 的 1D Grad-CAM 直接使用，无需改结构。
    """

    def __init__(self, n_classes: int = 5, channels: tuple[int, int, int] = (32, 64, 128),
                 kernel_size: int = 5, dropout: float = 0.3):
        super().__init__()
        c1, c2, c3 = channels
        self.features = nn.Sequential(
            conv_block(1, c1, kernel_size),
            conv_block(c1, c2, kernel_size),
            conv_block(c2, c3, kernel_size),
        )
        self.gap = nn.AdaptiveAvgPool1d(1)        # (N, c3, L') → (N, c3, 1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(c3, n_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        """x: (N, 1, L) → logits (N, n_classes)。"""
        h = self.features(x)                      # (N, C, L')，Grad-CAM 的目标层
        g = self.gap(h).flatten(1)                # (N, C)
        out = self.classifier(g)                  # (N, n_classes)
        if return_features:
            return out, h
        return out


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ----------------------------------------------------------------------------
# 四、评估（与阶段 3 baseline_hrv.py 同定义，保证可比）
# ----------------------------------------------------------------------------
def macro_ovr_auc(y_true: np.ndarray, proba: np.ndarray) -> float:
    """one-vs-rest 宏平均 AUC。"""
    aucs = []
    for k in range(len(CLASSES)):
        yk = (y_true == k).astype(int)
        if yk.min() == yk.max():
            continue
        aucs.append(roc_auc_score(yk, proba[:, k]))
    return float(np.mean(aucs)) if aucs else float("nan")


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray) -> tuple[dict, str]:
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


@torch.no_grad()
def predict_proba(model: nn.Module, x: torch.Tensor, batch_size: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """批量推理 → (logits, probs)，均为 numpy。"""
    model.eval()
    logits_all = []
    for i in range(0, x.shape[0], batch_size):
        logits_all.append(model(x[i:i + batch_size]))
    logits = torch.cat(logits_all, dim=0)
    probs = torch.softmax(logits, dim=1)
    return logits.numpy().astype(np.float32), probs.numpy().astype(np.float32)


def measure_latency(model: nn.Module, x: torch.Tensor, max_n: int = 0, warmup: int = 20) -> tuple[float, float, int]:
    """batch=1 逐条前向 → (均值 ms, p95 ms, 测量条数)。

    用 eval() + no_grad()，BatchNorm 走 running stats，模拟真实上线单条推理。
    """
    model.eval()
    k = x.shape[0] if max_n <= 0 else min(x.shape[0], max_n)
    k = max(k, 1)
    with torch.no_grad():
        for _ in range(min(warmup, k)):           # 预热，排除首次调用开销
            model(x[0:1])
        lat = np.empty(k, dtype=np.float64)
        for i in range(k):
            t0 = time.perf_counter()
            model(x[i:i + 1])
            lat[i] = (time.perf_counter() - t0) * 1000.0
    return float(lat.mean()), float(np.percentile(lat, 95)), k



def patient_aware_split(df: pd.DataFrame, tr_mask: np.ndarray, val_frac: float,
                        seed: int = 42, protect_share: float = 0.30
                        ) -> tuple[np.ndarray, np.ndarray, list, list]:
    """按患者切验证集，但把"稀有类主体患者"锁定在训练侧。

    背景：MIT-BIH 中 F 类 88% 的拍集中在患者 208、Q 类 99.7% 集中在患者 102。
    若随机按患者划分，会把这些患者整体划入验证集，训练侧该类样本几乎归零，
    类别权重暴涨到 200 以上、训练直接崩坏。这里先锁定"单患者承载 ≥ protect_share "
    "该类样本"的患者，再从其余患者中随机（固定种子）凑够验证集规模。
    """
    rows = df.loc[tr_mask]
    labels = rows["label_idx"].to_numpy()
    pats = rows["patient_id"].to_numpy()
    uniq = np.unique(pats)

    # 每患者每类计数
    tab = np.zeros((len(uniq), len(CLASSES)), dtype=np.int64)
    p2i = {p: i for i, p in enumerate(uniq)}
    np.add.at(tab, (np.array([p2i[p] for p in pats]), labels), 1)

    # 锁定稀有类主体患者
    protected = set()
    for k in range(len(CLASSES)):
        col = tab[:, k]
        tot = col.sum()
        if tot == 0:
            continue
        j = int(col.argmax())
        if col[j] >= protect_share * tot:
            protected.add(int(uniq[j]))

    beat_per_pat = tab.sum(1)
    target = int(val_frac * len(rows))
    cand = [int(p) for p in uniq if int(p) not in protected]
    rng = np.random.RandomState(seed)
    rng.shuffle(cand)

    va_pat, acc = [], 0
    for p in cand:
        if acc >= target:
            break
        va_pat.append(p)
        acc += int(beat_per_pat[p2i[p]])

    va_mask = tr_mask & np.isin(df["patient_id"].to_numpy(), va_pat)
    fit_mask = tr_mask & ~np.isin(df["patient_id"].to_numpy(), va_pat)
    return fit_mask, va_mask, sorted(protected), sorted(va_pat)


# ----------------------------------------------------------------------------
# 五、主流程
# ----------------------------------------------------------------------------
def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="轻量 1D-CNN 心拍五分类（纯 CPU）")
    p.add_argument("--meta", default="data/processed/metadata.csv", help="元数据 CSV")
    p.add_argument("--wave-root", default="data/processed", help="波形 npy 根目录")
    p.add_argument("--cache", default="results/cache/waveforms_all.npy", help="波形矩阵缓存路径")
    p.add_argument("--out-model", default="models/best_cnn.pt")
    p.add_argument("--out-metrics", default="results/main_metrics.csv")
    p.add_argument("--out-logits", default="results/test_logits.npy")
    p.add_argument("--out-profile", default="results/system_profile.csv")
    p.add_argument("--out-curve", default="figures/training_curve.png")
    p.add_argument("--out-report", default="results/cnn_report.txt")
    p.add_argument("--epochs", type=int, default=RECIPE["epochs"],
                   help="训练轮数（默认取 RECIPE，建议 15–30）")
    p.add_argument("--batch-size", type=int, default=RECIPE["batch_size"])
    p.add_argument("--lr", type=float, default=RECIPE["lr"])
    p.add_argument("--weight-decay", type=float, default=RECIPE["weight_decay"])
    p.add_argument("--dropout", type=float, default=RECIPE["dropout"])
    p.add_argument("--aug-shift", type=int, default=RECIPE["aug_shift"],
                   help="训练增强：随机时移幅度（采样点，0=关闭）")
    p.add_argument("--aug-scale", type=float, default=RECIPE["aug_scale"],
                   help="训练增强：幅度缩放比例（0=关闭）")
    p.add_argument("--aug-noise", type=float, default=RECIPE["aug_noise"],
                   help="训练增强：高斯噪声标准差（0=关闭）")
    p.add_argument("--clip", type=float, default=RECIPE["clip"], help="梯度裁剪 max_norm，0=不裁剪")
    p.add_argument("--aug-warp", type=float, default=RECIPE["aug_warp"],
                   help="训练增强：时域伸缩比例（0=关闭）")
    p.add_argument("--channels", default=RECIPE["channels"], help="三个卷积块的通道数")
    p.add_argument("--sched", choices=["plateau", "cosine"], default=RECIPE["sched"],
                   help="学习率调度")
    p.add_argument("--norm", choices=["perbeat", "baseline", "global", "rpeak"],
                   default=RECIPE["norm"],
                   help="波形归一化方式（perbeat=逐拍z-score, baseline=减基线保留幅度, global=全局标准化）")
    p.add_argument("--val-frac", type=float, default=RECIPE["val_frac"],
                   help="从训练患者中切出的验证患者比例")
    p.add_argument("--seed", type=int, default=RECIPE["seed"])
    p.add_argument("--threads", type=int, default=0, help="torch 线程数，0=自动（笔记本取 min(4, 核数)）")
    p.add_argument("--latency-max", type=int, default=0, help="延迟测量上限条数，0=全部测试集")
    p.add_argument("--smoke", action="store_true", help="冒烟模式：每类各 10 条，2 个 epoch")
    p.add_argument("--smoke-per-class", type=int, default=10)
    p.add_argument("--smoke-epochs", type=int, default=2)
    p.add_argument("--load-workers", type=int, default=16, help="波形并发读取线程数")
    p.add_argument("--no-cache", action="store_true", help="不读写波形缓存")
    return p


def main() -> int:
    args = build_argparser().parse_args()

    # --- 线程数：笔记本友好，默认限制在 4 线程 ---
    n_threads = args.threads if args.threads > 0 else min(4, os.cpu_count() or 4)
    torch.set_num_threads(n_threads)          # 只调 intra-op 线程；inter-op 需在并行工作前设置，此处不动

    seed_everything(args.seed)
    setup_cn_font()

    root = Path(args.wave_root)
    meta_p = Path(args.meta)
    out_model, out_metrics = Path(args.out_model), Path(args.out_metrics)
    out_logits, out_profile = Path(args.out_logits), Path(args.out_profile)
    out_curve, out_report = Path(args.out_curve), Path(args.out_report)

    if args.smoke:
        # 冒烟只验证"管线能跑通"，绝不写交付路径：
        # 否则 `--smoke` 会把 models/best_cnn.pt 与 results/main_metrics.csv 覆盖成玩具模型，
        # 而下游 trust_design.py / app.py 仍会当作正式产物读走（静默污染）。
        def _smoke_path(p: Path) -> Path:
            return p.with_name(f"{p.stem}_smoke{p.suffix}")

        out_model, out_metrics = _smoke_path(out_model), _smoke_path(out_metrics)
        out_logits, out_profile = _smoke_path(out_logits), _smoke_path(out_profile)
        out_curve, out_report = _smoke_path(out_curve), _smoke_path(out_report)
        log(f"  [冒烟] 产物改写到 *_smoke 路径，不触碰交付文件：{out_model}")
    for p in (out_model, out_metrics, out_logits, out_profile, out_curve, out_report):
        p.parent.mkdir(parents=True, exist_ok=True)

    log("=" * 78)
    log(f"1D-CNN 心拍五分类 | 设备 CPU | 线程 {n_threads} | 种子 {args.seed} | "
        f"{'冒烟' if args.smoke else '全量'}")
    log("=" * 78)

    # ---- 1. 读元数据，按 patient-wise 划分 ----
    df = pd.read_csv(meta_p)
    df = df[df["aami_label"].isin(CLASSES)].reset_index(drop=True)
    df["label_idx"] = df["aami_label"].map(CLS2IDX).astype(int)
    log(f"[1/7] 元数据 {len(df)} 拍，患者 {df['patient_id'].nunique()} 位")

    tr_mask = (df["split_patient"] == "train").to_numpy()
    te_mask = (df["split_patient"] == "test").to_numpy()
    if tr_mask.sum() == 0 or te_mask.sum() == 0:
        raise RuntimeError("patient_wise 划分缺训练或测试样本")

    if args.smoke:
        # 每类各取 k 条（训练/测试分别取），并丢掉不足 k 条的类以保证可训练
        rng = np.random.RandomState(args.seed)
        keep_tr, keep_te = [], []
        for c in range(len(CLASSES)):
            idx_tr = np.flatnonzero(tr_mask & (df["label_idx"].to_numpy() == c))
            idx_te = np.flatnonzero(te_mask & (df["label_idx"].to_numpy() == c))
            if len(idx_tr) == 0 or len(idx_te) == 0:
                log(f"  [冒烟] 类别 {CLASSES[c]} 样本不足，跳过")
                continue
            keep_tr.extend(rng.choice(idx_tr, min(args.smoke_per_class, len(idx_tr)), replace=False).tolist())
            keep_te.extend(rng.choice(idx_te, min(args.smoke_per_class, len(idx_te)), replace=False).tolist())
        tr_mask = np.zeros(len(df), dtype=bool)
        te_mask = np.zeros(len(df), dtype=bool)
        tr_mask[keep_tr] = True
        te_mask[keep_te] = True
        log(f"  [冒烟] 训练 {tr_mask.sum()} 拍 / 测试 {te_mask.sum()} 拍")

    # ---- 2. 载入波形 → (N, 1, L) ----
    use_cache = (not args.no_cache) and (not args.smoke)   # 冒烟读缓存没意义
    if args.smoke:
        sub = df.loc[tr_mask | te_mask].reset_index(drop=True)
        W_sub = load_wave_matrix(sub, root, None, use_cache=False, workers=args.load_workers)
        W_all = np.zeros((len(df), WIN_LEN), dtype=np.float32)
        W_all[np.flatnonzero(tr_mask | te_mask)] = W_sub
        W = normalize_waves(W_all, args.norm, tr_mask | te_mask)
        del W_all, W_sub
    else:
        W_raw = load_wave_matrix(df, root, Path(args.cache), use_cache=use_cache, workers=args.load_workers)
        log(f"  [数据] 归一化方式：{args.norm}")
        W = normalize_waves(W_raw, args.norm, tr_mask)
        del W_raw

    y = df["label_idx"].to_numpy(dtype=np.int64)
    patients = df["patient_id"].to_numpy()

    # 训练/验证按患者分组切分（稀有类主体患者锁定在训练侧，见函数注释）
    fit_mask, va_mask, protected, va_pat = patient_aware_split(
        df, tr_mask, args.val_frac, seed=args.seed)
    log(f"[2/7] patient-wise：拟合 {fit_mask.sum()} 拍 / 验证 {va_mask.sum()} 拍 / "
        f"测试 {te_mask.sum()} 拍；验证患者 {len(va_pat)} 位 {va_pat}")
    log(f"      稀有类主体患者锁定训练侧：{protected}")

    def make_tensor(mask: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.from_numpy(W[mask][:, None, :])            # (N, 1, L)
        t = torch.from_numpy(y[mask])
        return x, t

    X_fit_np = np.ascontiguousarray(W[fit_mask])          # (N, L) 供每轮在线增强
    y_fit = torch.from_numpy(y[fit_mask])
    X_va, y_va = make_tensor(va_mask)
    X_te, y_te = make_tensor(te_mask)
    log(f"       张量形状：拟合 ({X_fit_np.shape[0]}, 1, {WIN_LEN}) / 验证 {tuple(X_va.shape)} / "
        f"测试 {tuple(X_te.shape)}")
    assert X_va.shape[1:] == (1, WIN_LEN) and X_te.shape[1:] == (1, WIN_LEN), "输入必须是 (N, 1, 252)"

    # ---- 3. 类别权重（训练集频率倒数） ----
    cnt = np.bincount(y_fit.numpy(), minlength=len(CLASSES)).astype(np.float64)
    cw = len(y_fit) / (len(CLASSES) * np.maximum(cnt, 1))
    log("[3/7] 训练类别计数 " + " / ".join(f"{CLASSES[k]}:{int(cnt[k])}" for k in range(len(CLASSES))))
    log("      类别权重（频率倒数归一化）" + " / ".join(f"{CLASSES[k]}:{cw[k]:.2f}" for k in range(len(CLASSES))))
    class_weight = torch.tensor(cw, dtype=torch.float32)

    # ---- 4. 建模 ----
    chs = tuple(int(v) for v in args.channels.split(","))
    assert len(chs) == 3, "--channels 需 3 个整数"
    model = CNN1D(n_classes=len(CLASSES), channels=chs,
                  kernel_size=5, dropout=args.dropout)
    n_params = count_params(model)
    log(f"[4/7] CNN1D 参数量 {n_params:,}（约 {n_params / 1e3:.1f} k）")
    log(f"      结构：3 个卷积块 {chs} → GAP → Linear({chs[2]}, 5)")

    criterion = nn.CrossEntropyLoss(weight=class_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if args.sched == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=(args.smoke_epochs if args.smoke else args.epochs), eta_min=args.lr * 0.02)
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=3)

    aug_on = (args.aug_shift > 0 or args.aug_scale > 0 or args.aug_noise > 0 or args.aug_warp > 0)
    aug_rng = np.random.RandomState(args.seed)
    if aug_on:
        log(f"      训练增强：时移 ±{args.aug_shift} 点 / 幅度 ±{args.aug_scale:.0%} / "
            f"伸缩 ±{args.aug_warp:.0%} / 噪声 σ={args.aug_noise:.3f}（每轮重新采样）")

    # ---- 5. 训练 ----
    epochs = args.smoke_epochs if args.smoke else args.epochs
    hist = {"epoch": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_f1": []}
    best_f1, best_loss, best_epoch, best_state = -1.0, float("inf"), -1, None
    t_train0 = time.perf_counter()
    log(f"[5/7] 开始训练：{epochs} 轮，batch={args.batch_size}，lr={args.lr}，wd={args.weight_decay}")

    for ep in range(1, epochs + 1):
        model.train()
        xa = (augment_waves(X_fit_np, aug_rng, args.aug_shift, args.aug_scale,
                            args.aug_noise, args.aug_warp) if aug_on else X_fit_np)
        gen = torch.Generator().manual_seed(args.seed * 1000 + ep)   # 每轮洗牌顺序可复现
        train_loader = DataLoader(
            TensorDataset(torch.from_numpy(xa[:, None, :]), y_fit),
            batch_size=args.batch_size, shuffle=True, num_workers=0,
            generator=gen, drop_last=False)
        tot_loss, tot_correct, tot_n = 0.0, 0, 0
        for xb, yb in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            if ep == 1 and tot_n == 0:                       # 首轮首 batch 校验维度
                assert logits.shape == (xb.shape[0], len(CLASSES)), f"logits 形状异常 {tuple(logits.shape)}"
                assert xb.shape[1:] == (1, WIN_LEN), f"输入形状异常 {tuple(xb.shape)}"
            loss = criterion(logits, yb)
            loss.backward()
            if args.clip > 0:                                  # 类别权重悬殊，裁剪防振荡
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            optimizer.step()
            tot_loss += loss.item() * xb.shape[0]
            tot_correct += (logits.argmax(1) == yb).sum().item()
            tot_n += xb.shape[0]

        tr_loss, tr_acc = tot_loss / max(tot_n, 1), tot_correct / max(tot_n, 1)

        # 验证
        model.eval()
        with torch.no_grad():
            va_logits = torch.cat([model(X_va[i:i + 512]) for i in range(0, X_va.shape[0], 512)], 0)
            va_loss = criterion(va_logits, y_va).item()
            va_pred = va_logits.argmax(1).numpy()
        va_acc = accuracy_score(y_va.numpy(), va_pred)
        va_rec = [recall_score(y_va.numpy(), va_pred, labels=[k], average="macro", zero_division=0)
                  for k in range(len(CLASSES))]
        va_present = [k for k in range(len(CLASSES)) if (y_va.numpy() == k).any()]
        va_f1 = f1_score(y_va.numpy(), va_pred, labels=va_present, average="macro", zero_division=0)
        if args.sched == "cosine":
            scheduler.step()
        else:
            scheduler.step(va_loss)

        hist["epoch"].append(ep)
        hist["train_loss"].append(tr_loss)
        hist["train_acc"].append(tr_acc)
        hist["val_loss"].append(va_loss)
        hist["val_acc"].append(va_acc)
        hist["val_f1"].append(va_f1)

        mark = ""
        if (va_f1 > best_f1 + 1e-6) or (abs(va_f1 - best_f1) <= 1e-6 and va_loss < best_loss - 1e-6):
            best_f1, best_loss, best_epoch = va_f1, va_loss, ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            mark = "  ← 最优"
        log(f"  epoch {ep:3d}/{epochs}  train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
            f"val loss {va_loss:.4f} acc {va_acc:.4f} F1m {va_f1:.4f} "
            f"[R: {'/'.join(f'{v:.2f}' for v in va_rec)}]{mark}")

    train_time = time.perf_counter() - t_train0
    log(f"      训练完成，用时 {train_time:.1f} s；最优轮次 {best_epoch}（val macro-F1 {best_f1:.4f}）")

    # ---- 6. 保存最优模型 ----
    assert best_state is not None, "未产生最优权重"
    model.load_state_dict(best_state)
    model.eval()
    ckpt = {
        "state_dict": best_state,
        "arch": "CNN1D",
        "channels": list(chs),
        "kernel_size": 5,
        "dropout": args.dropout,
        "n_classes": len(CLASSES),
        "classes": CLASSES,
        "win_pre": WIN_PRE,
        "win_post": WIN_POST,
        "win_len": WIN_LEN,
        "norm": args.norm,
        "seed": args.seed,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "val_macro_f1": float(best_f1),
        "class_weight": cw.tolist(),
    }
    torch.save(ckpt, out_model)
    size_mb = out_model.stat().st_size / (1024 ** 2)
    log(f"[6/7] 最优模型已保存 → {out_model}（{size_mb:.3f} MB）")

    # ---- 7. 测试集评估 ----
    logits_te, proba_te = predict_proba(model, X_te, batch_size=512)
    pred_te = logits_te.argmax(1)
    y_te_np = y_te.numpy()
    met, rep = evaluate(y_te_np, pred_te, proba_te)
    lat_mean, lat_p95, lat_n = measure_latency(model, X_te, max_n=args.latency_max)

    log(f"[7/7] patient-wise 测试集（{len(y_te_np)} 拍，{len(np.unique(patients[te_mask]))} 位患者）")
    log(f"      AUC {met['auc']:.4f} | F1m {met['f1_macro']:.4f} | MCC {met['mcc']:.4f} | "
        f"ACC {met['acc']:.4f} | V-Recall {met['v_recall']:.4f} | S-Recall {met['s_recall']:.4f}")
    log(f"      单条延迟 {lat_mean:.3f} ms（p95 {lat_p95:.3f} ms，n={lat_n}）")
    log("\n" + rep)

    # 指标 CSV：字段与阶段 3 完全一致
    row = {"split": "patient_wise", "model": "cnn1d", **{k: round(float(v), 6) for k, v in met.items()},
           "latency_ms": round(lat_mean, 4), "latency_p95_ms": round(lat_p95, 4)}
    pd.DataFrame([row], columns=["split", "model", "auc", "f1_macro", "mcc", "acc",
                                 "v_recall", "s_recall", "latency_ms", "latency_p95_ms"]
                 ).to_csv(out_metrics, index=False, encoding="utf-8")

    # logits / 标签：dict 便于阶段 6 取用（np.load(..., allow_pickle=True).item()）
    np.save(out_logits, {
        "logits": logits_te,                       # (N, 5) 未归一化分数
        "probs": proba_te,                         # (N, 5) softmax 概率
        "labels": y_te_np.astype(np.int64),        # (N,) 0..4
        "label_names": np.array(CLASSES),
        "patient_id": patients[te_mask].astype(np.int64),
        "split": np.array("patient_wise"),
        "model": np.array("cnn1d"),
    })
    np.save(out_logits.with_name("test_labels.npy"), y_te_np.astype(np.int64))

    # 系统画像
    prof = pd.DataFrame([{
        "model": "cnn1d",
        "params": n_params,
        "model_file_mb": round(size_mb, 4),
        "train_time_s": round(train_time, 2),
        "epochs": epochs,
        "best_epoch": best_epoch,
        "latency_ms": round(lat_mean, 4),
        "latency_p95_ms": round(lat_p95, 4),
        "latency_n": lat_n,
        "device": "cpu",
        "n_threads": n_threads,
        "torch_version": torch.__version__,
        "input_shape": f"(N,1,{WIN_LEN})",
    }])
    prof.to_csv(out_profile, index=False, encoding="utf-8")

    # 分类报告留档
    out_report.write_text(
        f"1D-CNN patient-wise 测试集分类报告（{len(y_te_np)} 拍）\n"
        f"参数量 {n_params}；训练 {train_time:.1f} s；单条延迟 {lat_mean:.3f} ms\n"
        f"AUC={met['auc']:.4f} F1macro={met['f1_macro']:.4f} MCC={met['mcc']:.4f} ACC={met['acc']:.4f}\n\n"
        + rep, encoding="utf-8")

    # ---- 训练曲线（中文标题） ----
    ep_axis = hist["epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].plot(ep_axis, hist["train_loss"], "o-", color="#c0392b", label="训练集 loss")
    axes[0].plot(ep_axis, hist["val_loss"], "s--", color="#2c7fb8", label="验证集 loss")
    axes[0].axvline(best_epoch, color="gray", ls=":", lw=1, label=f"最优轮次 {best_epoch}")
    axes[0].set_title("1D-CNN 训练/验证 损失曲线")
    axes[0].set_xlabel("训练轮次 (epoch)")
    axes[0].set_ylabel("交叉熵损失（加权）")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.3)

    axes[1].plot(ep_axis, hist["train_acc"], "o-", color="#c0392b", label="训练集 准确率")
    axes[1].plot(ep_axis, hist["val_acc"], "s--", color="#2c7fb8", label="验证集 准确率")
    axes[1].plot(ep_axis, hist["val_f1"], "^:", color="#27ae60", label="验证集 Macro-F1")
    axes[1].axvline(best_epoch, color="gray", ls=":", lw=1)
    axes[1].set_title("1D-CNN 训练/验证 准确率曲线")
    axes[1].set_xlabel("训练轮次 (epoch)")
    axes[1].set_ylabel("准确率 / Macro-F1")
    axes[1].set_ylim(0, 1.02)
    axes[1].legend(frameon=False)
    axes[1].grid(alpha=0.3)

    fig.suptitle(f"阶段 5 主模型 1D-CNN（patient-wise，参数量 {n_params:,}）", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_curve, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log(f"[完成] 曲线 → {out_curve}；指标 → {out_metrics}；logits → {out_logits}；画像 → {out_profile}")

    # 冒烟模式把结构自检摘要打印出来
    if args.smoke:
        log(f"[自检] 输入 {tuple(X_te.shape)} → logits {logits_te.shape} → " 
            f"probs {proba_te.shape}，argmax 类别范围 {pred_te.min()}–{pred_te.max()}，"
            f"NaN={int(np.isnan(logits_te).sum())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
