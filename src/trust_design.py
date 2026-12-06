#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 7：系统可信度设计的两个核心模块 —— 概率校准 + 转诊决策

输入：
    models/best_cnn.pt              阶段 5 的 checkpoint（含 norm / win_pre 等元信息）
    results/test_logits.npy         测试集 logits / labels / patient_id
    data/processed/metadata.csv     用于**重放**训练时的验证集切分（温度只能在验证集上拟合）
    results/cache/waveforms_all.npy 波形大矩阵（阶段 5 缓存，供验证集前向与 Grad-CAM 取波形）

输出：
    results/calibration_metrics.csv 校准前后 ECE(15 bin) / Brier / NLL / ACC
    results/triage_rules.csv        选定的三档阈值与每档覆盖率、漏诊率、误转诊率、建议文案
    results/triage_curve.csv        阈值组合扫描（覆盖-漏诊权衡曲线，供选点复核）
    figures/reliability.png         可靠性图（中文标题）
    figures/gradcam_{N,V,S}_{1,2}.png  1D Grad-CAM 波形热图（标 R 峰、预测类别、风险等级）
    notes/calibration_triage_numbers.txt  运行时关键数字（写 notes 时逐条对照，避免记忆误差）

设计要点（写进 notes/转诊规则设计.md 的论据都来自本脚本真实输出）：
  1. 温度缩放只在**验证集**上拟合一个标量 T，测试集只做前向，不参与任何拟合；
  2. 风险分数用 s = 1 - P(N|校准后)：N 是"正常节律"，s 即"这一拍不是正常的概率"。
     不直接用 max(p) 分档，因为"高置信的 V"会被 max(p) 判成低风险 —— 临床上恰好相反；
  3. 三档阈值 = 两个分位点 (t_lo, t_hi)：**只在验证集上扫网格选点**，测试集只做一次性评估；
     `--select-on test` 仅用于复核"若用测试集选点会偏多少"，不是默认路径；
  4. Grad-CAM 挂最后一层卷积特征图（31 点），与训练同一归一化（baseline），
     实现方式见 notes/波形解读.md 引用的 1D 适配说明。

用法：
    python src/trust_design.py               # 全流程
    python src/trust_design.py --skip-cam    # 只跑校准 + 转诊（快速回归）
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import torch

# 复用阶段 5 / 6 的结构与预处理，保证"同一个模型"不是口头承诺
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_cnn import (CLASSES, CNN1D, WIN_LEN, WIN_PRE, log,  # noqa: E402
                       normalize_waves, patient_aware_split, predict_proba,
                       setup_cn_font)

N_BINS = 15                     # 任务书要求 15 个 bin
CLS2IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_N = CLS2IDX["N"]


# ---------------------------------------------------------------------------
# 一、载入
# ---------------------------------------------------------------------------
def load_model(ckpt_path: Path) -> tuple[CNN1D, dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = CNN1D(n_classes=ckpt["n_classes"], channels=tuple(ckpt["channels"]),
                  kernel_size=ckpt["kernel_size"], dropout=ckpt["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def rebuild_val_split(meta: Path, ckpt: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """重放阶段 5 的 patient-wise 验证集切分，返回 (W 归一化后矩阵, y, va_mask)。

    温度缩放必须在"训练时没见过、又不属于测试集"的验证集上拟合。
    切分函数与阶段 5 完全相同（import 复用），seed 也取自 checkpoint，
    因此这里得到的验证集与训练时逐条一致。
    """
    df = pd.read_csv(meta)
    df = df[df["aami_label"].isin(CLASSES)].reset_index(drop=True)
    df["label_idx"] = df["aami_label"].map(CLS2IDX).astype(int)
    tr_mask = (df["split_patient"] == "train").to_numpy()

    va_frac = float(ckpt.get("val_frac", 0.15))
    _, va_mask, protected, va_pat = patient_aware_split(
        df, tr_mask, va_frac, seed=int(ckpt.get("seed", 42)))
    log(f"[验证集重放] {va_mask.sum()} 拍 / {len(va_pat)} 位患者 {va_pat}（锁定训练侧 {protected}）")

    W_raw = np.load(Path("results/cache/waveforms_all.npy")).astype(np.float32)
    if W_raw.shape[0] != len(df):
        raise RuntimeError(f"波形缓存行数 {W_raw.shape[0]} ≠ 元数据 {len(df)}")
    W = normalize_waves(W_raw, ckpt["norm"], tr_mask)
    return W, df["label_idx"].to_numpy(np.int64), va_mask


# ---------------------------------------------------------------------------
# 二、概率校准（温度缩放）
# ---------------------------------------------------------------------------
def softmax_np(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(logits: np.ndarray, y: np.ndarray, T: float) -> float:
    p = softmax_np(logits / T)
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None))))


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """单标量温度 T：min_T NLL(logits / T)。凸性有保证（Guo et al., 2017），
    故一维有界搜索即可，无需迭代训练。"""
    res = minimize_scalar(lambda t: nll(logits, y, float(t)), bounds=(0.05, 20.0),
                          method="bounded", options={"xatol": 1e-6})
    T = float(res.x)
    return T, nll(logits, y, T)


def fit_temperature_ece(logits: np.ndarray, y: np.ndarray,
                        grid: np.ndarray | None = None) -> tuple[float, float]:
    """以**验证集 ECE** 为目标选温度（网格 + Brier 作为并列时的次级准则）。

    为什么不是只用 NLL：本模型的误校准是"两端相反"的——中段置信度偏低、
    最高置信箱反而准确率最低（见 reliability.png）。NLL 由少数极端错误主导，
    会把 T 推向 >1（整体变软），使中段更偏离对角线、ECE 反而上升；
    而系统下游用的是"概率分箱 / 阈值"语义，与 ECE 一致，故以 ECE 为主目标。
    两个目标的结果都会写进 calibration_metrics.csv，取舍留痕。
    """
    if grid is None:
        grid = np.arange(0.30, 3.001, 0.01)
    recs = []
    for T in grid:
        p = softmax_np(logits / T)
        e, _, _, _ = ece(p, y)
        recs.append((float(T), e, brier(p, y)))
    arr = np.array(recs)
    best_e = arr[:, 1].min()
    cand = arr[arr[:, 1] <= best_e + 1e-12]
    T = float(cand[np.argmin(cand[:, 2]), 0])          # ECE 并列时取 Brier 更小者
    return T, best_e


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = N_BINS) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """期望校准误差：按最大类概率等宽分箱，|acc - conf| 以箱内样本数加权。

    返回 (ECE, 各箱平均置信度, 各箱准确率, 各箱样本占比)。
    """
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y).astype(np.float64)
    bins = np.clip((conf * n_bins).astype(int), 0, n_bins - 1)
    e, confs, accs, shares = 0.0, [], [], []
    for b in range(n_bins):
        m = bins == b
        if not m.any():
            confs.append(np.nan); accs.append(np.nan); shares.append(0.0)
            continue
        c, a = conf[m].mean(), correct[m].mean()
        e += m.mean() * abs(a - c)
        confs.append(c); accs.append(a); shares.append(m.mean())
    return float(e), np.array(confs), np.array(accs), np.array(shares)


def brier(probs: np.ndarray, y: np.ndarray) -> float:
    """多分类 Brier：mean_i sum_c (p_ic - 1[y_i=c])^2。"""
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def calibration_diagnostics(p_before: np.ndarray, p_after: np.ndarray, y: np.ndarray,
                            out_dir: Path) -> dict:
    """把"ECE 为什么降不下去"拆成可复核的两张表：

    ① 分箱明细：每箱的置信度、准确率、样本占比、对 ECE 的贡献（占全部 ECE 的百分比）
    ② 按预测类：该类被判出多少拍、平均置信度、实际正确率 —— 高置信高分错的类一目了然
    """
    rows = []
    for b in range(N_BINS):
        rec = {"bin": b, "bin_left": round(b / N_BINS, 4)}
        contrib = {}
        for tag, p in (("before", p_before), ("after", p_after)):
            conf, pred = p.max(1), p.argmax(1)
            correct = (pred == y)
            m = np.clip((conf * N_BINS).astype(int), 0, N_BINS - 1) == b
            if m.any():
                e_b = float(m.mean() * abs(correct[m].mean() - conf[m].mean()))
                contrib[tag] = e_b
                rec.update({f"{tag}_n": int(m.sum()), f"{tag}_conf": round(float(conf[m].mean()), 4),
                            f"{tag}_acc": round(float(correct[m].mean()), 4),
                            f"{tag}_share": round(float(m.mean()), 4),
                            f"{tag}_ece_contrib": round(e_b, 6)})
            else:
                contrib[tag] = 0.0
        rows.append(rec)
    bins_df = pd.DataFrame(rows)
    tot_b = sum(contrib_b for contrib_b in [r.get("before_ece_contrib", 0.0) for r in rows])
    tot_a = sum(r.get("after_ece_contrib", 0.0) for r in rows)
    bins_df["before_contrib_pct"] = (bins_df.get("before_ece_contrib", 0.0) / max(tot_b, 1e-9) * 100).round(2)
    bins_df["after_contrib_pct"] = (bins_df.get("after_ece_contrib", 0.0) / max(tot_a, 1e-9) * 100).round(2)
    bins_df.to_csv(out_dir / "reliability_bins.csv", index=False, encoding="utf-8")

    cls_rows = []
    pred = p_before.argmax(1)
    for k, name in enumerate(CLASSES):
        m = pred == k
        if not m.any():
            continue
        cls_rows.append({"pred_class": name, "n_pred": int(m.sum()),
                         "share": round(float(m.mean()), 4),
                         "mean_conf": round(float(p_before[m].max(1).mean()), 4),
                         "acc": round(float((y[m] == k).mean()), 4),
                         "true_class_if_wrong": "、".join(
                             f"{CLASSES[j]}{(y[m] == j).sum()}"
                             for j in np.argsort(-np.bincount(y[m], minlength=len(CLASSES)))[:3]
                             if j != k and (y[m] == j).sum() > 0)})
    cls_df = pd.DataFrame(cls_rows)
    cls_df.to_csv(out_dir / "calibration_by_pred_class.csv", index=False, encoding="utf-8")
    worst = cls_df.sort_values("mean_conf", ascending=False).iloc[0]
    top_bin = bins_df.sort_values("before_ece_contrib", ascending=False).iloc[0]
    return {"worst_class": str(worst["pred_class"]), "worst_class_conf": float(worst["mean_conf"]),
            "worst_class_acc": float(worst["acc"]), "worst_class_n": int(worst["n_pred"]),
            "top_bin": int(top_bin["bin"]), "top_bin_conf": float(top_bin["before_conf"]),
            "top_bin_acc": float(top_bin["before_acc"]),
            "top_bin_share": float(top_bin["before_share"]),
            "top_bin_contrib_pct": float(top_bin["before_contrib_pct"])}



def calibration_table(logits: np.ndarray, y: np.ndarray, variants: list[tuple[str, float, str]],
                      split: str) -> list[dict]:
    """variants: [(stage 标签, T, 目标函数)]"""
    rows = []
    for stage, tt, obj in variants:
        p = softmax_np(logits / tt)
        e, _, _, _ = ece(p, y)
        rows.append({
            "split": split, "stage": stage, "objective": obj,
            "temperature": round(tt, 4), "n": int(len(y)),
            "acc": round(float((p.argmax(1) == y).mean()), 6),
            "mean_conf": round(float(p.max(1).mean()), 6),
            "ece_15bin": round(e, 6),
            "brier": round(brier(p, y), 6),
            "nll": round(nll(logits, y, tt), 6),
        })
    return rows


# ---------------------------------------------------------------------------
# 三、转诊决策（风险分层）
# ---------------------------------------------------------------------------
def tier_stats(score: np.ndarray, pred: np.ndarray, y: np.ndarray,
               t_lo: float, t_hi: float) -> dict:
    """score = 1 - P(N) ∈ [0,1]，越大越"不正常"。

    低风险 s <= t_lo | 中风险 t_lo < s <= t_hi | 高风险 s > t_hi

    漏诊率   = 低风险组中真实非 N 的比例（任务书定义；自动判读档里的异常）
    误转诊率 = 高风险组中真实 N 的比例（白转的）
    另外把漏诊按真实类别拆开：低风险档里的非 N 拍倒底是 S（房早，多属良性）
    还是 V/Q（室性来源，真正要命），这决定了 7% 这个数字该怎么读。
    """
    n = len(y)
    low, high = score <= t_lo, score > t_hi
    mid = ~low & ~high
    abnormal = y != IDX_N
    n_ab = int(abnormal.sum())
    n_low = int(low.sum()) or 1

    rec = {
        "t_lo": round(float(t_lo), 4), "t_hi": round(float(t_hi), 4),
        "cov_low": round(float(low.mean()), 4),
        "cov_mid": round(float(mid.mean()), 4),
        "cov_high": round(float(high.mean()), 4),
        "miss_low": round(float(abnormal[low].mean()) if low.any() else np.nan, 4),
        # 任务书口径之外的补充：这一档里"被判成 N、其实不是 N"的比例（真正的放行错误）
        "miss_wrong_low": round(float((low & (pred == IDX_N) & abnormal).sum() / n_low), 4),
        "abn_missed_share": round(float((low & abnormal).sum() / n_ab), 4),
        "false_ref": round(float((~abnormal)[high].mean()) if high.any() else np.nan, 4),
        "abn_recall_high": round(float((high & abnormal).sum() / n_ab), 4),
        "abn_flagged": round(float(((mid | high) & abnormal).sum() / n_ab), 4),
        "pred_n_share_low": round(float((pred[low] == IDX_N).mean()) if low.any() else np.nan, 4),
        "n": int(n),
    }
    for name, k in (("S", CLS2IDX["S"]), ("V", CLS2IDX["V"]),
                    ("F", CLS2IDX["F"]), ("Q", CLS2IDX["Q"])):
        rec[f"miss_low_{name}"] = round(float((low & (y == k)).sum() / n_low), 4)
    return rec


def scan_grid(score: np.ndarray, pred: np.ndarray, y: np.ndarray,
              lo_grid: np.ndarray, hi_grid: np.ndarray) -> pd.DataFrame:
    rows = []
    for t_lo in lo_grid:
        for t_hi in hi_grid:
            if t_hi <= t_lo:
                continue
            rows.append(tier_stats(score, pred, y, float(t_lo), float(t_hi)))
    return pd.DataFrame(rows)


def select_operating_point(curve: pd.DataFrame, target_cov: float = 0.80,
                           target_p_n_high: float = 0.05) -> tuple[dict, dict]:
    """两个阈值各由一条**部署侧**约束定下来，且只用验证集选点，测试集不参与：

    ① t_lo（低风险/自动判读）：容量约束。人工复核只留得下 20%，故取覆盖最接近
       target_cov（默认 80%）的那一档 —— 这是任务书要求的运营口径。
    ② t_hi（高风险/尽快转诊）：语义约束。要求"模型认为该拍异常的概率 >= 95%"，
       即校准后 P(N) <= 0.05 才叫"尽快转诊"，故 t_hi = 1 - 0.05 = 0.95。
       不用覆盖率定 t_hi：本模型在异常拍上概率极陡（P(N) 大量 < 1e-3），
       用"转诊容量 10%"去切会切到 P(N)<=1e-4 的极端尾巴，把"p=0.99 的室早"挤出高风险档。
    选点只用阈值与覆盖率，漏诊率/误转诊率是**事后的测量**，不参与选点。

    传进来的 curve 必须是**验证集**扫描结果（调用方保证）。覆盖率虽然不用标签，
    但若用测试集的分数分布去量覆盖率，等于把测试集的分布信息带进超参，
    最终报出来的"覆盖 80%"就成了构造出来的结果，同集上的漏诊率也会被乐观偏置。
    """
    row_lo = curve.iloc[int(np.argmin(np.abs(curve["cov_low"].to_numpy() - target_cov)))]
    t_lo_sel = float(row_lo["t_lo"])
    sub = curve[np.isclose(curve["t_lo"], t_lo_sel)].copy()
    sub = sub[sub["t_hi"] > t_lo_sel]
    row = sub.iloc[int(np.argmin(np.abs(sub["t_hi"].to_numpy() - (1.0 - target_p_n_high))))]
    meta = {"t_lo_target_cov": target_cov, "t_hi_target_p_n": target_p_n_high,
            "false_ref_sanity_ok": bool(row["false_ref"] <= 0.25)}
    return row.to_dict(), meta


def triage_rules_frame(op: dict) -> pd.DataFrame:
    """三档规则的"可直接落纸"版本：阈值条件 + 建议文案。"""
    p_lo = 1.0 - op["t_lo"]      # 低风险下界：P(N) >= p_lo
    p_hi = 1.0 - op["t_hi"]      # 高风险上界：P(N) <= p_hi
    comp = "、".join(f"{k} {op[f'miss_low_{k}']*100:.2f}%"
                    for k in ("S", "V", "F", "Q") if op.get(f"miss_low_{k}", 0) > 1e-6)
    return pd.DataFrame([
        {"tier": "低风险", "risk_score_rule": "s <= t_lo",
         "condition": f"校准后 P(N) >= {p_lo:.3g}",
         "threshold_t_lo": op["t_lo"], "threshold_t_hi": op["t_hi"],
         "coverage": op["cov_low"],
         "miss_rate_in_tier": op["miss_low"],
         "miss_wrong_in_tier": op["miss_wrong_low"],
         "miss_composition": comp,
         "abn_share_of_all": op["abn_missed_share"],
         "false_referral_in_tier": np.nan,
         "action": "自动判读并归档：输出五分类标签与校准概率，不进入人工队列",
         "rationale": (f"覆盖 {op['cov_low']*100:.1f}% 心跳（其中判为 N 的占 "
                       f"{op['pred_n_share_low']*100:.1f}%）；组内真实异常占 "
                       f"{op['miss_low']*100:.2f}%（{comp}），"
                       f"合计占全部异常的 {op['abn_missed_share']*100:.1f}%")},
        {"tier": "中风险", "risk_score_rule": "t_lo < s <= t_hi",
         "condition": f"{p_hi:.3g} < 校准后 P(N) < {p_lo:.3g}",
         "threshold_t_lo": op["t_lo"], "threshold_t_hi": op["t_hi"],
         "coverage": op["cov_mid"], "miss_rate_in_tier": np.nan, "miss_wrong_in_tier": np.nan,
         "miss_composition": "", "abn_share_of_all": np.nan,
         "false_referral_in_tier": np.nan,
         "action": "建议门诊复查：48–72 h 内复查静息心电图或 24 h 动态心电图，由医师判读",
         "rationale": ("模型把握不足以自动放行，形态证据又未达到“尽快转诊”的语义阈值；"
                       "本模型概率分布两端堆积，这一档天然很薄")},
        {"tier": "高风险", "risk_score_rule": "s > t_hi",
         "condition": f"校准后 P(N) <= {p_hi:.3g}",
         "threshold_t_lo": op["t_lo"], "threshold_t_hi": op["t_hi"],
         "coverage": op["cov_high"], "miss_rate_in_tier": np.nan, "miss_wrong_in_tier": np.nan,
         "miss_composition": "", "abn_share_of_all": op["abn_recall_high"],
         "false_referral_in_tier": op["false_ref"],
         "action": "建议尽快转诊：心内科就诊并携带原始心电图与热图，由医师结合症状决定处理",
         "rationale": (f"覆盖 {op['cov_high']*100:.1f}% 心跳；组内真实异常占 "
                       f"{(1-op['false_ref'])*100:.1f}%，抓到全部异常的 "
                       f"{op['abn_recall_high']*100:.1f}%")},
    ])


# ---------------------------------------------------------------------------
# 四、图：可靠性图
# ---------------------------------------------------------------------------
def plot_reliability(y: np.ndarray, logits: np.ndarray, T_ece: float, T_nll: float,
                     out: Path) -> dict:
    curves = [
        ("校准前（T=1）", 1.0, "#7f8c8d", "o-"),
        (f"按 ECE 选点 T={T_ece:.2f}（部署）", T_ece, "#1f6fb4", "s-"),
        (f"按 NLL 选点 T={T_nll:.2f}（对照）", T_nll, "#c0392b", "^-"),
    ]
    stats = []
    for name, T, _, _ in curves:
        p = softmax_np(logits / T)
        e, c, a, _ = ece(p, y)
        stats.append({"name": name, "T": T, "p": p, "conf": c, "acc": a,
                      "ece": e, "brier": brier(p, y)})

    setup_cn_font()
    fig = plt.figure(figsize=(7.6, 8.4), dpi=200)
    gs = fig.add_gridspec(2, 1, height_ratios=[3.0, 1.1], hspace=0.34)
    ax = fig.add_subplot(gs[0])
    axh = fig.add_subplot(gs[1])

    ax.plot([0, 1], [0, 1], "--", color="0.35", lw=1.2, label="理想校准（y = x）", zorder=1)
    for s, (_, _, color, style) in zip(stats, curves):
        lw = 2.4 if "部署" in s["name"] else 1.6
        ax.plot(s["conf"], s["acc"], style, color=color, lw=lw, ms=5,
                label=f"{s['name']}：ECE={s['ece']:.4f}，Brier={s['brier']:.4f}", zorder=3)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_ylabel("实际准确率")
    ax.set_title(f"可靠性图：温度缩放前后（patient-wise 测试集 n={len(y)}，15 bin）\n"
                 f"ECE {stats[0]['ece']:.4f} → {stats[1]['ece']:.4f}（部署）"
                 f"｜Brier {stats[0]['brier']:.4f} → {stats[1]['brier']:.4f}",
                 fontsize=11)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    ax.grid(alpha=0.25, ls=":")

    w = 1.0 / N_BINS
    conf_b = stats[0]["p"].max(1)
    bins = np.clip((conf_b * N_BINS).astype(int), 0, N_BINS - 1)
    shares = np.array([(bins == b).mean() for b in range(N_BINS)])
    axh.bar(np.arange(N_BINS) * w + w / 2, shares, width=w * 0.88, color="0.62")
    axh.set_xlim(0, 1)
    axh.set_xlabel("预测置信度")
    axh.set_ylabel("样本占比")
    axh.set_title("置信度分布（各箱样本量即 ECE 中的权重）", fontsize=9)
    axh.grid(alpha=0.2, ls=":", axis="y")

    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return {"ece_before": stats[0]["ece"], "ece_after": stats[1]["ece"],
            "brier_before": stats[0]["brier"], "brier_after": stats[1]["brier"],
            "ece_after_nll": stats[2]["ece"], "brier_after_nll": stats[2]["brier"],
            "conf_before": float(stats[0]["p"].max(1).mean()),
            "conf_after": float(stats[1]["p"].max(1).mean()),
            "acc": float((stats[0]["p"].argmax(1) == y).mean())}


# ---------------------------------------------------------------------------
# 五、1D Grad-CAM
# ---------------------------------------------------------------------------
def gradcam_1d(model: CNN1D, x: np.ndarray, cls: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """一维 Grad-CAM：把最后一层卷积特征图 (C, L') 上"对目标类得分贡献"的部分投影回波形。

    与 2D 版本一一对应（1D 适配见 notes/波形解读.md）：
        A (C, L') = features(x)
        α_c = mean_{t} ∂y^c/∂A_c,t          ← 全局平均池化，把时间轴压掉，得到通道权重
        L = ReLU( Σ_c α_c A_c )             ← 只保留正贡献
    这层特征图只有 31 点（252 经 3 次 MaxPool(2)），故时间分辨率约 8 个原始采样点，
    上采样到 252 点只为叠图，不代表得到更高分辨率。
    """
    model.zero_grad()
    xb = torch.from_numpy(x[None, None, :]).float().requires_grad_(True)
    logits, feats = model(xb, return_features=True)      # feats: (1, C, L')
    score = logits[0, cls]
    grads = torch.autograd.grad(score, feats)[0]         # (1, C, L')
    alpha = grads.mean(dim=2, keepdim=True)              # (1, C, 1)
    cam = torch.relu((alpha * feats).sum(dim=1)).squeeze(0).detach().numpy()
    cam_up = np.interp(np.linspace(0, len(cam) - 1, WIN_LEN), np.arange(len(cam)), cam)
    if cam_up.max() > 0:
        cam_up = cam_up / cam_up.max()
    probs = torch.softmax(logits.detach(), dim=1).squeeze(0).numpy()
    return cam_up.astype(np.float32), cam, probs.astype(np.float32)


def qrs_half_width(cls: int) -> int:
    """QRS 区半宽（采样点，360 Hz）。

    正常 QRS < 120 ms ≈ 43 点，取 ±22 点（±61 ms）；
    室性/无法分类（V、Q）的 QRS 常 >= 120 ms，故取 ±43 点（±120 ms）覆盖宽大复合波，
    否则"权重是否落在 QRS"会被窄窗口系统性低估。
    """
    return 43 if cls in (CLS2IDX["V"], CLS2IDX["Q"]) else 22


def plot_gradcam(wave: np.ndarray, cam: np.ndarray, probs: np.ndarray, pred: int,
                 true: int, tier: str, out: Path, tag: str) -> dict:
    setup_cn_font()
    cmap = LinearSegmentedColormap.from_list(
        "cam", ["#08306b", "#2c7fb8", "#7fcdbb", "#ffffb2", "#fd8d3c", "#d7301f"])
    fig, ax = plt.subplots(figsize=(7.6, 3.5), dpi=200)
    t = np.arange(WIN_LEN)
    lo, hi = float(wave.min()) - 0.12, float(wave.max()) + 0.12
    # 用 RGBA 叠图：CAM 为 0 的位置完全透明，只有注意力所在处上色，
    # 否则整幅图被色图铺满，波形反而看不清。
    rgba = cmap(np.clip(cam, 0, 1))
    rgba[..., 3] = np.clip(cam, 0, 1) ** 0.7 * 0.85
    ax.imshow(rgba[None, :, :], aspect="auto", extent=(0, WIN_LEN - 1, lo, hi),
              origin="lower", zorder=0, interpolation="bilinear")
    ax.plot(t, wave, color="#111111", lw=1.15, zorder=3)

    hw = qrs_half_width(pred)
    qs, qe = WIN_PRE - hw, WIN_PRE + hw
    ax.axvspan(qs, qe, color="0.45", alpha=0.07, zorder=1)
    ax.axvline(WIN_PRE, color="#2e7d32", ls="--", lw=1.2, zorder=4)
    ax.text(WIN_PRE + 4, hi - 0.10 * (hi - lo), "R 峰", color="#2e7d32",
            fontsize=8.5, va="top", zorder=6)
    ax.text(qs + 3, hi - 0.02 * (hi - lo), f"QRS 区（±{hw / 360 * 1000:.0f} ms）",
            fontsize=7.5, color="0.30", va="top", zorder=6)
    ax.set_xlim(0, WIN_LEN - 1); ax.set_ylim(lo, hi)
    ax.set_xlabel("采样点（360 Hz，0 = R 峰前 250 ms）")
    ax.set_ylabel("幅值（mV，减基线后）")
    ax.set_title(f"{tag}｜预测 {CLASSES[pred]}（p={probs[pred]:.3f}）｜真实 {CLASSES[true]}"
                 f"｜风险等级：{tier}", fontsize=10.5)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=ax, pad=0.015, fraction=0.035)
    cb.set_label("Grad-CAM 权重", fontsize=8.5)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)

    peak = int(np.argmax(cam))
    inside = float(cam[max(0, qs):qe].sum() / max(cam.sum(), 1e-9))
    return {"file": out.name, "pred": CLASSES[pred], "true": CLASSES[true],
            "p_true": float(probs[true]), "p_pred": float(probs[pred]),
            "tier": tier, "cam_peak_offset_samples": peak - WIN_PRE,
            "cam_peak_offset_ms": round((peak - WIN_PRE) / 360 * 1000, 1),
            "cam_mass_in_qrs": round(inside, 3)}


def risk_tier_of(score: float, t_lo: float, t_hi: float) -> str:
    if score <= t_lo:
        return "低风险（自动判读）"
    if score <= t_hi:
        return "中风险（门诊复查）"
    return "高风险（尽快转诊）"


# ---------------------------------------------------------------------------
# 六、主流程
# ---------------------------------------------------------------------------
def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="概率校准 + 三档转诊决策 + 1D Grad-CAM")
    p.add_argument("--ckpt", default="models/best_cnn.pt")
    p.add_argument("--meta", default="data/processed/metadata.csv")
    p.add_argument("--test-logits", default="results/test_logits.npy")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--fig-dir", default="figures")
    p.add_argument("--target-cov", type=float, default=0.80, help="低风险档的目标覆盖率")
    p.add_argument("--target-p-n-high", type=float, default=0.05,
                   help="高风险档的语义阈值：校准后 P(N) <= 该值才判尽快转诊")
    p.add_argument("--cam-per-class", type=int, default=2, help="每个类别取几条样例做热图")
    p.add_argument("--select-on", choices=["val", "test"], default="val",
                   help="阈值选点用的集合：val=验证集（默认，方法学正确）；"
                        "test=测试集（仅用于复核覆盖率的构造偏置，不应作为报告口径）")
    p.add_argument("--skip-cam", action="store_true")
    return p


def main() -> int:
    args = build_argparser().parse_args()
    t0 = time.perf_counter()
    torch.set_num_threads(min(4, torch.get_num_threads() or 4))
    out_dir, fig_dir = Path(args.out_dir), Path(args.fig_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    (Path("notes")).mkdir(exist_ok=True)
    report: dict = {}

    log("=" * 78)
    log("阶段 7：概率校准 + 三档转诊决策 + 1D Grad-CAM")
    log("=" * 78)

    # ---- 1. 模型与数据 ----
    model, ckpt = load_model(Path(args.ckpt))
    log(f"[1/5] 载入 {args.ckpt}：norm={ckpt['norm']}，win={ckpt['win_len']}，"
        f"类={ckpt['classes']}，最优轮次 {ckpt['best_epoch']}")

    te = np.load(args.test_logits, allow_pickle=True).item()
    z_te, y_te = te["logits"].astype(np.float64), te["labels"].astype(np.int64)
    log(f"      测试集 {len(y_te)} 拍，{len(np.unique(te['patient_id']))} 位患者")

    W, y_va_all, va_mask = rebuild_val_split(Path(args.meta), ckpt)
    X_va = torch.from_numpy(W[va_mask][:, None, :])
    z_va, _ = predict_proba(model, X_va, batch_size=512)
    z_va = z_va.astype(np.float64)
    y_va = y_va_all[va_mask]
    log(f"      验证集 logits {z_va.shape}")

    # ---- 2. 温度缩放 ----
    T_nll, nll_va_T = fit_temperature(z_va, y_va)
    nll_va_1 = nll(z_va, y_va, 1.0)
    T, ece_va_T = fit_temperature_ece(z_va, y_va)
    log(f"[2/5] 温度拟合（验证集）：NLL 目标 T={T_nll:.4f}（NLL {nll_va_1:.4f}→{nll_va_T:.4f}）")
    ece_va_1 = ece(softmax_np(z_va), y_va)[0]
    log(f"      ECE 目标 T={T:.4f}（验证集 ECE {ece_va_1:.4f}→{ece_va_T:.4f}）← 部署值")

    variants = [("before", 1.0, "none"),
                ("after_ece", T, "minimize_val_ece"),
                ("after_nll", T_nll, "minimize_val_nll")]
    rows = calibration_table(z_va, y_va, variants, "val") + \
        calibration_table(z_te, y_te, variants, "test")
    cal_df = pd.DataFrame(rows)
    cal_df.to_csv(out_dir / "calibration_metrics.csv", index=False, encoding="utf-8")
    log("      校准指标：")
    for r in rows:
        log(f"        [{r['split']:4s}/{r['stage']:9s}] T={r['temperature']:>6.3f} "
            f"ACC={r['acc']:.4f} conf={r['mean_conf']:.4f} ECE={r['ece_15bin']:.4f} "
            f"Brier={r['brier']:.4f} NLL={r['nll']:.4f}")

    diag = calibration_diagnostics(softmax_np(z_te), softmax_np(z_te / T), y_te, out_dir)
    log(f"      诊断：预测 {diag['worst_class']} 类 {diag['worst_class_n']} 拍，平均置信 "
        f"{diag['worst_class_conf']:.3f} 但正确率只有 {diag['worst_class_acc']:.3f}；"
        f"最高贡献箱 #{diag['top_bin']}（conf {diag['top_bin_conf']:.3f} / acc {diag['top_bin_acc']:.3f}，"
        f"占 {diag['top_bin_share']*100:.1f}%，贡献 ECE 的 {diag['top_bin_contrib_pct']:.0f}%）")

    rel = plot_reliability(y_te, z_te, T, T_nll, fig_dir / "reliability.png")
    log(f"      可靠性图 → {fig_dir / 'reliability.png'}")
    report.update({"temperature_ece": T, "temperature_nll": T_nll,
                   "nll_val_before": nll_va_1, "nll_val_after_nll": nll_va_T,
                   "diagnosis": diag, **rel})

    # ---- 3. 风险分层 ----
    p_te = softmax_np(z_te / T)
    score = 1.0 - p_te[:, IDX_N]                    # 风险分数 s（测试集，仅用于评估）
    pred_te = p_te.argmax(1)

    # 选点集与评估集必须分开：t_lo 由覆盖率定，覆盖率虽不依赖标签，
    # 但用测试集的分数分布去量覆盖率，等于把测试集信息带进超参（同集漏诊率随之乐观偏置）。
    # 故默认在验证集上选点，测试集只做一次性评估。
    p_va_cal = softmax_np(z_va / T)
    score_va = 1.0 - p_va_cal[:, IDX_N]
    pred_va = p_va_cal.argmax(1)

    # s 在两端堆积（N 拍 s≈0，明确异常 s≈1），网格在 0.95 以上加密，便于读出
    # "P(N) <= 0.05" 这条语义阈值附近的覆盖率变化。
    lo_grid = np.round(np.arange(0.00, 0.96, 0.02), 4)
    hi_grid = np.round(np.r_[np.arange(0.00, 0.95, 0.01), np.arange(0.95, 1.0, 0.005)], 4)

    curve_va = scan_grid(score_va, pred_va, y_va, lo_grid, hi_grid)
    curve_va.to_csv(out_dir / "triage_curve_val.csv", index=False, encoding="utf-8")
    curve_te = scan_grid(score, pred_te, y_te, lo_grid, hi_grid)
    curve_te.to_csv(out_dir / "triage_curve.csv", index=False, encoding="utf-8")

    sel_curve = curve_va if args.select_on == "val" else curve_te
    op_sel, meta_sel = select_operating_point(sel_curve, args.target_cov, args.target_p_n_high)
    t_lo, t_hi = float(op_sel["t_lo"]), float(op_sel["t_hi"])

    # 阈值来自选点集，指标一律在测试集上重测（op 只用于报告，不回流选点）
    op = tier_stats(score, pred_te, y_te, t_lo, t_hi)
    rules = triage_rules_frame(op)
    rules.to_csv(out_dir / "triage_rules.csv", index=False, encoding="utf-8")

    sel_file = (out_dir / "triage_curve_val.csv") if args.select_on == "val" \
        else (out_dir / "triage_curve.csv")
    log(f"[3/5] 阈值选点：在{'验证集' if args.select_on == 'val' else '测试集'}上扫描 "
        f"{len(sel_curve)} 组 → 选点文件 {sel_file}（另一份仅供回看）")
    log(f"      t_lo={t_lo:.2f}（目标覆盖 {args.target_cov:.0%}，选点集实测 "
        f"{op_sel['cov_low']*100:.1f}%）  t_hi={t_hi:.2f}（语义 P(N)<={args.target_p_n_high:g}）；"
        f"测试集误转诊 {op['false_ref']*100:.1f}% "
        f"{'通过' if op['false_ref'] <= 0.25 else '未通过'} ≤25% 检查")
    log(f"      测试集实测覆盖：低 {op['cov_low']*100:.1f}% | 中 {op['cov_mid']*100:.1f}% | "
        f"高 {op['cov_high']*100:.1f}%")
    log(f"      漏诊率（低风险组内异常占比）{op['miss_low']*100:.2f}% = 全部异常拍的 "
        f"{op['abn_missed_share']*100:.2f}%；构成："
        + " ".join(f"{k}:{op[f'miss_low_{k}']*100:.2f}%" for k in ("S", "V", "F", "Q")))
    log(f"      误转诊率（高风险组内 N 占比）{op['false_ref']*100:.2f}%；"
        f"高风险档抓到全部异常的 {op['abn_recall_high']*100:.2f}%，"
        f"中+高两档合计 {op['abn_flagged']*100:.2f}%")
    log(f"      三档规则 → {out_dir / 'triage_rules.csv'}")
    for r in rules.itertuples():
        log(f"        {r.tier}：{r.condition}，覆盖 {r.coverage*100:.1f}% → {r.action[:26]}…")
    report.update({"t_lo": op["t_lo"], "t_hi": op["t_hi"], "cov_low": op["cov_low"],
                   "cov_mid": op["cov_mid"], "cov_high": op["cov_high"],
                   "miss_low": op["miss_low"], "false_ref": op["false_ref"],
                   "abn_missed_share": op["abn_missed_share"],
                   "abn_recall_high": op["abn_recall_high"],
                   "abn_flagged": op["abn_flagged"], "p_n_low": 1 - op["t_lo"],
                   "pred_n_share_low": op["pred_n_share_low"],
                   "miss_comp": {k: op[f"miss_low_{k}"] for k in ("S", "V", "F", "Q")},
                   "p_n_high": 1 - op["t_hi"],
                   "t_lo_select_split": args.select_on,
                   "cov_low_on_select_split": op_sel["cov_low"],
                   "false_ref_sanity_ok": bool(op["false_ref"] <= 0.25)})

    # ---- 4. Grad-CAM ----
    cam_rows = []
    if not args.skip_cam:
        # 用测试集掩码取回波形（metadata 行序与 logits 行序一致，见 train_cnn.py 的 np.save）
        df = pd.read_csv(args.meta)
        df = df[df["aami_label"].isin(CLASSES)].reset_index(drop=True)
        te_mask = (df["split_patient"] == "test").to_numpy()
        Wte = W[te_mask]
        assert len(Wte) == len(p_te), f"测试波形 {len(Wte)} ≠ logits {len(p_te)}"

        for cls_name in ("N", "V", "S"):
            c = CLS2IDX[cls_name]
            cand = np.flatnonzero((y_te == c) & (pred_te == c))
            if len(cand) == 0:
                cand = np.flatnonzero(y_te == c)
            # 选"典型"样例：正确识别中置信度最接近该类中位数者，避免挑到 p≈1.000 的极端点
            med = float(np.median(p_te[cand, c]))
            pick = cand[np.argsort(np.abs(p_te[cand, c] - med))][:args.cam_per_class]
            for k, i in enumerate(pick, start=1):
                cam, cam_raw, probs = gradcam_1d(model, Wte[i], int(pred_te[i]))
                tier = risk_tier_of(float(score[i]), op["t_lo"], op["t_hi"])
                out = fig_dir / f"gradcam_{cls_name}_{k}.png"
                info = plot_gradcam(Wte[i], cam, probs, int(pred_te[i]), int(y_te[i]),
                                    tier, out, f"{cls_name} 样例 {k}（第 {i} 拍，患者 "
                                               f"{int(te['patient_id'][i])}）")
                info.update({"sample_idx": int(i), "patient_id": int(te["patient_id"][i]),
                             "cam_len_feature": int(len(cam_raw))})
                cam_rows.append(info)
                log(f"      [热图] {out.name}: 预测 {info['pred']} p={info['p_pred']:.3f} | "
                    f"{tier} | CAM 峰偏移 {info['cam_peak_offset_ms']:+.0f} ms | "
                    f"QRS 区内权重占比 {info['cam_mass_in_qrs']*100:.0f}%")
        pd.DataFrame(cam_rows).to_csv(out_dir / "gradcam_summary.csv", index=False, encoding="utf-8")
        report["cam"] = cam_rows

        # 6 张图只是样例；"注意力是否落在 QRS"要用分布回答，故在 300 条随机正确拍上做统计
        rng = np.random.RandomState(42)
        ok = np.flatnonzero(pred_te == y_te)
        sel = rng.choice(ok, size=min(300, len(ok)), replace=False)
        loc_rows = []
        for i in sel:
            cam, _, _ = gradcam_1d(model, Wte[i], int(pred_te[i]))
            hw = qrs_half_width(int(pred_te[i]))
            peak = int(np.argmax(cam))
            qs, qe = WIN_PRE - hw, WIN_PRE + hw
            loc_rows.append({
                "sample_idx": int(i), "pred": CLASSES[int(pred_te[i])],
                "true": CLASSES[int(y_te[i])],
                "cam_peak_offset_ms": round((peak - WIN_PRE) / 360 * 1000, 1),
                "cam_mass_in_qrs": round(float(cam[qs:qe].sum() / max(cam.sum(), 1e-9)), 4),
                "qrs_window_share": round((qe - qs) / WIN_LEN, 4),
                "within_qrs_window": bool(abs(peak - WIN_PRE) <= hw),
            })
        loc = pd.DataFrame(loc_rows)
        loc.to_csv(out_dir / "gradcam_localization.csv", index=False, encoding="utf-8")
        agg = {
            "n_beats": int(len(loc)),
            "share_peak_in_qrs": round(float(loc["within_qrs_window"].mean()), 4),
            "median_abs_offset_ms": round(float(loc["cam_peak_offset_ms"].abs().median()), 1),
            "mean_qrs_mass": round(float(loc["cam_mass_in_qrs"].mean()), 4),
            "mean_qrs_window_share": round(float(loc["qrs_window_share"].mean()), 4),
            "by_pred": {k: {"n": int(v), "peak_in_qrs": round(float(
                loc[loc["pred"] == k]["within_qrs_window"].mean()), 3)}
                for k, v in loc["pred"].value_counts().items()},
        }
        report["cam_localization"] = agg
        log(f"      [定位统计] {agg['n_beats']} 条随机正确拍：峰落在 QRS 窗内 "
            f"{agg['share_peak_in_qrs']*100:.1f}%，QRS 窗内权重 {agg['mean_qrs_mass']:.3f}"
            f"（窗宽占比 {agg['mean_qrs_window_share']:.3f}，随机水平）"
            f"，峰偏移中位 |{agg['median_abs_offset_ms']:.0f}| ms")
    log(f"[4/5] 热图 {len(cam_rows)} 张 → {fig_dir}/gradcam_*.png")

    # ---- 5. 关键数字落盘，供写 notes 时逐条核对 ----
    report["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    report["elapsed_s"] = round(time.perf_counter() - t0, 1)
    with open("notes/calibration_triage_numbers.txt", "w", encoding="utf-8") as f:
        f.write("本文件由 src/trust_design.py 自动生成，所有数字均来自真实运行。\n")
        f.write(f"运行时间 {report['timestamp']}，耗时 {report['elapsed_s']} s\n\n")
        f.write(json.dumps(report, ensure_ascii=False, indent=2))
    log(f"[5/5] 关键数字 → notes/calibration_triage_numbers.txt（耗时 {report['elapsed_s']} s）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
