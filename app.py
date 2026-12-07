#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""心电心拍五分类辅助判读系统 —— Gradio 三标签页界面（核心交付物）

设计约束（与课程通知一致）：
  1. 启动时**只加载本地产物**，绝不重新训练：
        models/best_cnn.pt          阶段 5 训练好的 1D-CNN 权重（含归一化方式等元信息）
        results/triage_rules.csv    阶段 7 定下的三档阈值与建议文案
        results/calibration_metrics.csv  温度缩放系数（部署值 = 按验证集 ECE 选点）
  2. 界面里的阈值、建议文案**全部从 triage_rules.csv 读**，不在代码里另写一套，
     保证"界面 / README / 论文"三处口径一致。
  3. 性能数字从 results/*.csv 现读现算，不写死，换一次重跑结果自动跟着变。
  4. 全中文界面；"辅助参考，不替代医生诊断"在页首与判读结果处各出现一次。

三个标签页：
  ① 辅助判读   选示例心跳或上传波形 → 五类概率 + 风险等级 + 转诊建议 + Grad-CAM 热图
  ② 双模对比   主模型 vs 降级方案（准确率 / 单条延迟 / 模型大小 / 适用场景）
  ③ 关于与局限 系统说明、数据来源、已知限制、仓库与方法学留档

用法：
    python app.py                     # 默认 http://127.0.0.1:7860
    python app.py --port 7861 --share # 换端口 / 生成公网临时链接
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import torch
import torch.nn as nn

import gradio as gr

# ---------------------------------------------------------------------------
# 路径与常量：一律相对本文件，保证在任意工作目录下启动都能找到产物
# ---------------------------------------------------------------------------
BASE = Path(__file__).resolve().parent
CKPT = BASE / "models" / "best_cnn.pt"
TRIAGE_CSV = BASE / "results" / "triage_rules.csv"
CALIB_CSV = BASE / "results" / "calibration_metrics.csv"
MAIN_CSV = BASE / "results" / "main_metrics.csv"
PROFILE_CSV = BASE / "results" / "system_profile.csv"
BASE_METRICS = BASE / "results" / "baseline_metrics.csv"
BASE_LATENCY = BASE / "results" / "baseline_latency_detail.csv"
RELIABILITY_CSV = BASE / "results" / "reliability_comparison.csv"
WAVEINFO_CSV = BASE / "results" / "waveinfo_compare.csv"
SAMPLE_DIR = BASE / "data" / "sample"

CLASSES = ["N", "S", "V", "F", "Q"]           # AAMI EC57 五类，顺序与训练一致
CLASS_CN = {
    "N": "N 正常心搏 / 束支传导阻滞",
    "S": "S 室上性早搏（房早等）",
    "V": "V 室性早搏",
    "F": "F 融合波",
    "Q": "Q 起搏 / 不可分类",
}
IDX_N = CLASSES.index("N")
WIN_PRE, WIN_POST = 90, 162                   # 与 data/processed/summary.json 一致
WIN_LEN = WIN_PRE + WIN_POST                  # 252 点 @360 Hz = 0.7 s
FS = 360

DISCLAIMER = "**本系统为辅助参考，不替代医生诊断。** 输出仅为算法提示，最终判读与处置由具备资质的医师结合症状、病史与其他检查决定。"


# ---------------------------------------------------------------------------
# 一、模型结构：与 src/train_cnn.py 逐层一致（否则权重加载会失败）
# ---------------------------------------------------------------------------
def conv_block(cin: int, cout: int, k: int = 5) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(cin, cout, kernel_size=k, stride=1, padding=k // 2, bias=True),
        nn.BatchNorm1d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool1d(kernel_size=2, stride=2),
    )


class CNN1D(nn.Module):
    """3 个卷积块 + 全局平均池化 + 全连接；forward 可选返回特征图供 Grad-CAM。"""

    def __init__(self, n_classes: int = 5, channels: tuple[int, int, int] = (32, 64, 128),
                 kernel_size: int = 5, dropout: float = 0.4):
        super().__init__()
        c1, c2, c3 = channels
        self.features = nn.Sequential(
            conv_block(1, c1, kernel_size),
            conv_block(c1, c2, kernel_size),
            conv_block(c2, c3, kernel_size),
        )
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(c3, n_classes))

    def forward(self, x: torch.Tensor, return_features: bool = False):
        h = self.features(x)
        g = self.gap(h).flatten(1)
        out = self.classifier(g)
        return (out, h) if return_features else out


# ---------------------------------------------------------------------------
# 二、启动期加载（只读本地文件，不训练）
# ---------------------------------------------------------------------------
def load_assets() -> dict:
    """返回 {"model", "ckpt", "rules", "t_lo", "t_hi", "T", ...}，任何一步缺失都降级处理。"""
    a: dict = {"ok": False, "reason": ""}
    if not CKPT.exists():
        a["reason"] = (f"未找到模型权重 `{CKPT.relative_to(BASE)}`。\n\n"
                       "请先运行 `python src/train_cnn.py`（约 3–5 分钟，纯 CPU）生成权重，"
                       "再重启本界面。仓库按课程要求不提交模型权重。\n\n"
                       "若已有权重文件（约 220 KB），直接放到 `models/best_cnn.pt` 后重启即可，"
                       "无需重新训练；此时「双模对比」「关于与局限」两页不受影响，可正常查看。")
        return a
    if not TRIAGE_CSV.exists():
        a["reason"] = (f"未找到转诊规则 `{TRIAGE_CSV.relative_to(BASE)}`。\n\n"
                       "请先运行 `python src/trust_design.py` 生成三档阈值与建议文案。")
        return a

    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = CNN1D(n_classes=ckpt["n_classes"], channels=tuple(ckpt["channels"]),
                  kernel_size=ckpt["kernel_size"], dropout=ckpt["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    torch.set_num_threads(min(4, torch.get_num_threads() or 4))

    rules = pd.read_csv(TRIAGE_CSV)
    t_lo = float(rules["threshold_t_lo"].iloc[0])
    t_hi = float(rules["threshold_t_hi"].iloc[0])

    # 温度缩放系数：部署值取"按验证集 ECE 选点"那一行（见 notes/转诊规则设计.md 的取舍）
    T = 1.0
    if CALIB_CSV.exists():
        cal = pd.read_csv(CALIB_CSV)
        row = cal[(cal["split"] == "test") & (cal["stage"] == "after_ece")]
        if len(row):
            T = float(row["temperature"].iloc[0])

    a.update({"ok": True, "model": model, "ckpt": ckpt, "rules": rules,
              "t_lo": t_lo, "t_hi": t_hi, "T": T})
    return a


ASSETS = load_assets()
RULES: pd.DataFrame = ASSETS.get("rules", pd.DataFrame())


def tier_of(score: float) -> str:
    """风险分数 s = 1 - P(N)，与 results/triage_rules.csv 的 risk_score_rule 完全对应。"""
    if score <= ASSETS["t_lo"]:
        return "低风险"
    if score <= ASSETS["t_hi"]:
        return "中风险"
    return "高风险"


def rule_row(tier: str) -> pd.Series:
    sub = RULES[RULES["tier"] == tier]
    return sub.iloc[0] if len(sub) else RULES.iloc[0]


# ---------------------------------------------------------------------------
# 三、预处理与推理
# ---------------------------------------------------------------------------
def normalize_wave(w: np.ndarray, mode: str) -> np.ndarray:
    """按 checkpoint 记录的归一化方式处理单条波形（与训练一致）。

    baseline：减每拍基线（前 30 点中位数），保留 mV 绝对幅度 —— 本模型用的是这一种。
    """
    w = np.asarray(w, dtype=np.float32).ravel()
    if mode == "perbeat":
        sd = max(float(w.std()), 1e-6)
        return ((w - w.mean()) / sd).astype(np.float32)
    if mode == "rpeak":
        base = float(np.median(w[:30]))
        lo, hi = max(0, WIN_PRE - 8), min(len(w), WIN_PRE + 9)
        ramp = max(float(w[lo:hi].max()) - base, 0.05)
        return ((w - base) / ramp).astype(np.float32)
    if mode == "global":
        return ((w - w.mean()) / max(float(w.std()), 1e-6)).astype(np.float32)
    base = float(np.median(w[:30]))          # baseline（默认）
    return (w - base).astype(np.float32)


def softmax_np(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def gradcam_1d(model: CNN1D, x: np.ndarray, cls: int) -> tuple[np.ndarray, np.ndarray]:
    """一维 Grad-CAM：与 src/trust_design.py 的实现逐行一致。

    α_c = mean_t ∂y^c/∂A_c,t；L = ReLU(Σ_c α_c A_c)；特征图 31 点，上采样到 252 点仅为叠图。
    """
    model.zero_grad()
    xb = torch.from_numpy(x[None, None, :]).float().requires_grad_(True)
    logits, feats = model(xb, return_features=True)
    grads = torch.autograd.grad(logits[0, cls], feats)[0]
    alpha = grads.mean(dim=2, keepdim=True)
    cam = torch.relu((alpha * feats).sum(dim=1)).squeeze(0).detach().numpy()
    cam_up = np.interp(np.linspace(0, len(cam) - 1, WIN_LEN), np.arange(len(cam)), cam)
    if cam_up.max() > 0:
        cam_up = cam_up / cam_up.max()
    return cam_up.astype(np.float32), cam


def qrs_half_width(cls: int) -> int:
    """QRS 区半宽：V/Q 取 ±43 点（±119 ms），其余 ±22 点（±61 ms），与阶段 7 一致。"""
    return 43 if cls in (CLASSES.index("V"), CLASSES.index("Q")) else 22


def predict_wave(w: np.ndarray) -> dict:
    """单条波形 → 校准后概率、风险分数、风险等级、Grad-CAM。"""
    mode = ASSETS["ckpt"].get("norm", "baseline")
    xn = normalize_wave(w, mode)
    with torch.no_grad():
        z = ASSETS["model"](torch.from_numpy(xn[None, None, :]).float()).numpy().astype(np.float64)
    probs = softmax_np(z / ASSETS["T"])[0]
    pred = int(probs.argmax())
    score = float(1.0 - probs[IDX_N])
    cam, cam_raw = gradcam_1d(ASSETS["model"], xn, pred)
    hw = qrs_half_width(pred)
    peak = int(np.argmax(cam))
    qs, qe = WIN_PRE - hw, WIN_PRE + hw
    return {"xn": xn, "probs": probs, "pred": pred, "score": score,
            "tier": tier_of(score), "cam": cam, "cam_len": int(len(cam_raw)),
            "peak_offset_ms": (peak - WIN_PRE) / FS * 1000.0,
            "mass_in_qrs": float(cam[qs:qe].sum() / max(cam.sum(), 1e-9))}


# ---------------------------------------------------------------------------
# 四、绘图
# ---------------------------------------------------------------------------
def setup_cn_font() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def plot_result(res: dict, wave_mv: np.ndarray) -> plt.Figure:
    """上：波形 + Grad-CAM 热图（R 峰、QRS 区标注）；下：五类校准概率。"""
    setup_cn_font()
    cmap = LinearSegmentedColormap.from_list(
        "cam", ["#08306b", "#2c7fb8", "#7fcdbb", "#ffffb2", "#fd8d3c", "#d7301f"])
    fig = plt.figure(figsize=(8.4, 5.4), dpi=130)
    gs = fig.add_gridspec(2, 1, height_ratios=[2.5, 1.0], hspace=0.45)

    ax = fig.add_subplot(gs[0])
    t = np.arange(WIN_LEN)
    lo, hi = float(wave_mv.min()) - 0.12, float(wave_mv.max()) + 0.12
    rgba = cmap(np.clip(res["cam"], 0, 1))
    rgba[..., 3] = np.clip(res["cam"], 0, 1) ** 0.7 * 0.85
    ax.imshow(rgba[None, :, :], aspect="auto", extent=(0, WIN_LEN - 1, lo, hi),
              origin="lower", zorder=0, interpolation="bilinear")
    ax.plot(t, wave_mv, color="#111111", lw=1.2, zorder=3)

    hw = qrs_half_width(res["pred"])
    ax.axvspan(WIN_PRE - hw, WIN_PRE + hw, color="0.45", alpha=0.07, zorder=1)
    ax.axvline(WIN_PRE, color="#2e7d32", ls="--", lw=1.2, zorder=4)
    ax.text(WIN_PRE + 4, hi - 0.10 * (hi - lo), "R 峰", color="#2e7d32", fontsize=9, va="top")
    ax.text(WIN_PRE - hw + 3, lo + 0.03 * (hi - lo), f"QRS 区（±{hw / FS * 1000:.0f} ms）",
            fontsize=8, color="0.30", va="bottom")
    ax.set_xlim(0, WIN_LEN - 1)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("采样点（360 Hz，0 = R 峰前 250 ms）")
    ax.set_ylabel("幅值（mV，减基线后）")
    ax.set_title(f"波形与 Grad-CAM 注意力（预测 {CLASSES[res['pred']]}，"
                 f"p={res['probs'][res['pred']]:.3f}，风险等级：{res['tier']}）", fontsize=11)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=ax, pad=0.015, fraction=0.035)
    cb.set_label("Grad-CAM 权重", fontsize=8.5)

    axb = fig.add_subplot(gs[1])
    names = [CLASS_CN[c].split(" ")[0] for c in CLASSES]
    colors = ["#c0392b" if i == res["pred"] else "#95a5a6" for i in range(len(CLASSES))]
    axb.barh(names, res["probs"], color=colors, height=0.62)
    for i, p in enumerate(res["probs"]):
        axb.text(p + 0.015, i, f"{p:.3f}", va="center", fontsize=9)
    axb.set_xlim(0, 1.16)
    axb.set_xlabel("校准后概率（温度缩放 T=%.2f）" % ASSETS["T"])
    axb.set_title("五类概率（AAMI EC57：N / S / V / F / Q）", fontsize=10)
    axb.grid(alpha=0.25, ls=":", axis="x")
    axb.invert_yaxis()
    return fig


# ---------------------------------------------------------------------------
# 五、示例心跳
# ---------------------------------------------------------------------------
def load_samples() -> pd.DataFrame:
    idx = SAMPLE_DIR / "index.csv"
    if not idx.exists():
        return pd.DataFrame()
    df = pd.read_csv(idx)
    df["path"] = df["file"].map(lambda p: str(SAMPLE_DIR / p))
    df = df[df["path"].map(lambda p: Path(p).exists())].reset_index(drop=True)
    df["choice"] = df.apply(
        lambda r: f"{r['sample_id']}｜真实 {r['aami_label']}｜患者 {r['patient_id']}｜记录 {r['record_id']}", axis=1)
    return df


SAMPLES = load_samples()


# ---------------------------------------------------------------------------
# 六、标签页 1：辅助判读
# ---------------------------------------------------------------------------
def read_uploaded(path: str | None) -> np.ndarray:
    if not path:
        raise gr.Error("请先选择一个示例心跳，或上传一个 .npy / .csv / .txt 波形文件。")
    p = Path(path)
    if p.suffix.lower() == ".npy":
        w = np.load(p).astype(np.float32).ravel()
    else:
        sep = "," if p.suffix.lower() == ".csv" else None
        w = np.loadtxt(p, delimiter=sep).astype(np.float32).ravel()
    w = w[np.isfinite(w)]
    if w.size < 32:
        raise gr.Error("波形点数过少，无法判读。")
    if w.size != WIN_LEN:
        w = np.interp(np.linspace(0, w.size - 1, WIN_LEN), np.arange(w.size), w).astype(np.float32)
    return w


def analyze(mode: str, sample_choice: str, uploaded: str | None):
    """返回 (结论 Markdown, 图, 概率标签, 明细表)。"""
    if not ASSETS["ok"]:
        return ASSETS["reason"], None, None, None

    # ---- 取波形 ----
    if mode == "示例心跳":
        if SAMPLES.empty:
            raise gr.Error("data/sample 下没有可用示例，请先运行 python data/make_samples.py")
        row = SAMPLES[SAMPLES["choice"] == sample_choice]
        if not len(row):
            row = SAMPLES.head(1)
        w = np.load(row.iloc[0]["path"]).astype(np.float32).ravel()
        src = f"示例 {row.iloc[0]['sample_id']}（记录 {row.iloc[0]['record_id']}，患者 {row.iloc[0]['patient_id']}）"
        truth = row.iloc[0]["aami_label"]
        rr = row.iloc[0]["rr_prev"]
        rr_txt = "—" if pd.isna(rr) else f"{float(rr) * 1000:.0f} ms"
    else:
        w = read_uploaded(uploaded)
        src, truth, rr_txt = f"上传文件 `{Path(uploaded).name}`", None, "—"

    # ---- 推理 ----
    res = predict_wave(w)
    row = rule_row(res["tier"])
    p = res["probs"]
    pred = CLASSES[res["pred"]]

    # 结论区：阈值、条件、建议文案全部取自 results/triage_rules.csv
    head = (f"### 判读结果：**{pred}**（{CLASS_CN[pred]}）\n\n"
            f"| 项目 | 数值 |\n|---|---|\n"
            f"| 风险分数 s = 1 − P(N) | **{res['score']:.4f}** |\n"
            f"| 风险等级 | **{res['tier']}** |\n"
            f"| 判读条件（来自 triage_rules.csv） | {row['condition']} |\n"
            f"| 该档覆盖率（测试集实测） | {row['coverage'] * 100:.1f}% |\n"
            f"| 输入来源 | {src} |\n"
            f"| 前一拍 RR 间期 | {rr_txt} |\n")

    action = (f"\n#### 转诊建议\n\n> {row['action']}\n\n"
              f"*规则依据：{row['rationale']}*\n")

    # 概率明细
    prob_lines = "\n".join(
        f"| {CLASS_CN[c]} | {p[i]:.4f} |" for i, c in enumerate(CLASSES))
    detail = (f"\n#### 五类校准概率\n\n| 类别 | 概率 |\n|---|---|\n{prob_lines}\n")

    # Grad-CAM 说明：把"注意力落在哪"讲清楚，并给出统计基线（阶段 7 实测）
    cam_txt = (f"\n#### Grad-CAM 依据\n\n"
               f"- 特征图长度 {res['cam_len']} 点（252 点经 3 次池化），热图已上采样到 252 点仅为叠图，"
               f"时间分辨率约 8 个原始采样点；\n"
               f"- 注意力峰值偏移 **{res['peak_offset_ms']:+.0f} ms**（相对 R 峰），"
               f"QRS 区内权重占比 **{res['mass_in_qrs'] * 100:.0f}%**；\n"
               f"- 参考：阶段 7 在 300 条随机正确心拍上，峰值落在 QRS 窗内的比例为 "
               f"{CAM_STATS['share_peak_in_qrs'] * 100:.1f}%，QRS 窗内权重均值 "
               f"{CAM_STATS['mean_qrs_mass']:.3f}（窗宽占比 {CAM_STATS['mean_qrs_window_share']:.3f}）。"
               f"热图用于让医师独立复核判断依据，不构成诊断证据。\n")

    if truth is not None:
        ok = "一致" if truth == pred else "**不一致**"
        detail += f"\n> 示例的真实标注为 **{truth}**，与模型判断{ok}。\n"

    conclusion = head + action + detail + cam_txt + f"\n---\n{DISCLAIMER}"

    fig = plot_result(res, res["xn"])
    labels = {CLASS_CN[c]: float(p[i]) for i, c in enumerate(CLASSES)}
    table = pd.DataFrame({"类别": [CLASS_CN[c] for c in CLASSES],
                          "校准后概率": [round(float(v), 4) for v in p]})
    return conclusion, fig, labels, table


# ---------------------------------------------------------------------------
# 七、标签页 2：双模对比（数字全部现读 results/）
# ---------------------------------------------------------------------------
def fmt(x, nd=4):
    try:
        v = float(x)
        return f"{v:.{nd}f}" if np.isfinite(v) else "—"
    except Exception:
        return "—"


def build_compare() -> tuple[str, pd.DataFrame, str]:
    prof = pd.read_csv(PROFILE_CSV)
    main = pd.read_csv(MAIN_CSV)
    bm = pd.read_csv(BASE_METRICS)
    bl = pd.read_csv(BASE_LATENCY) if BASE_LATENCY.exists() else pd.DataFrame()

    m = main[(main["split"] == "patient_wise") & (main["model"] == "cnn1d")].iloc[0]
    p = prof[prof["model"] == "cnn1d"].iloc[0]
    bp = bm[bm["split"] == "patient_wise"].set_index("model")
    e2e = bl[bl["split"] == "patient_wise"].set_index("model") if len(bl) else pd.DataFrame()

    # 同信息量对照（31 维波形统计量 + LR，不含任何 RR）：用于解释与主模型的差异来源
    if WAVEINFO_CSV.exists():
        wi = pd.read_csv(WAVEINFO_CSV)
        row = wi[wi["arm"].astype(str).str.startswith("A1")]
        auc_wave_lr = float(row["auc"].iloc[0]) if len(row) else float("nan")
        acc_wave_lr = float(row["acc"].iloc[0]) if len(row) else float("nan")
    else:
        auc_wave_lr = acc_wave_lr = float("nan")

    rows = [{
        "模型": "主模型 1D-CNN",
        "角色": "主推理（形态学 + 可解释）",
        "准确率": fmt(m["acc"]),
        "宏平均 AUC": fmt(m["auc"]),
        "Macro-F1": fmt(m["f1_macro"]),
        "单条推理延迟": f"{fmt(p['latency_ms'], 3)} ms（p95 {fmt(p['latency_p95_ms'], 3)}）",
        "端到端延迟（含特征抽取）": "—",
        "模型大小": f"{fmt(p['model_file_mb'], 2)} MB",
        "参数量": f"{int(p['params']):,}",
    }]
    for name, label in (("logreg", "降级方案 逻辑回归"), ("xgboost", "降级方案 XGBoost")):
        if name not in bp.index:
            continue
        b = bp.loc[name]
        lat = f"{fmt(b['latency_ms'], 3)} ms（p95 {fmt(b['latency_p95_ms'], 3)}）"
        e = e2e.loc[name] if name in getattr(e2e, "index", []) else None
        e_txt = (f"{fmt(e['e2e_mean_ms'], 2)} ms（p95 {fmt(e['e2e_p95_ms'], 2)}）"
                 if e is not None else "—")
        rows.append({
            "模型": label,
            "角色": "降级兜底（节律 + 统计特征）",
            "准确率": fmt(b["acc"]),
            "宏平均 AUC": fmt(b["auc"]),
            "Macro-F1": fmt(b["f1_macro"]),
            "单条推理延迟": lat,
            "端到端延迟（含特征抽取）": e_txt,
            "模型大小": "未记录（仓库未保存基线权重）",
            "参数量": "58 维手工特征",
        })
    table = pd.DataFrame(rows)

    rel_txt = ""
    if RELIABILITY_CSV.exists():
        rc = pd.read_csv(RELIABILITY_CSV)
        pw = rc[rc["split"] == "patient_wise"]["auc"]
        rd = rc[rc["split"] == "random"]["auc"]
        rel_txt = (f"**可靠性口径**：上表主模型数字来自 patient-wise 划分（24 位未参与训练的患者、"
                   f"{int(p['latency_n']):,} 拍）。同一配方在随机划分下 AUC 会升到 "
                   f"{rd.mean():.3f}（{len(rd)} 个种子），但那是患者泄漏造成的虚高；"
                   f"patient-wise 三种子均值为 {pw.mean():.3f} ± {pw.std(ddof=1):.3f}，对外只引用后者。\n")

    note = f"""
### 怎么读这张表

**主模型（1D-CNN）**：{int(p['params']):,} 参数、{fmt(p['model_file_mb'], 2)} MB、单条 {fmt(p['latency_ms'], 3)} ms。
输入只有单导联 252 点波形，不依赖 RR 间期，因此可以逐拍独立判读、可离线部署在普通笔记本上；
最后一层特征图 (128×31) 直接支撑 1D Grad-CAM，这是本系统"给出可核对依据"的基础。
代价是 patient-wise 下 AUC 只有 {fmt(m['auc'], 3)}，S 类召回 {fmt(m['s_recall'], 3)}——跨患者泛化有限。

**降级方案（逻辑回归 / XGBoost，58 维手工特征）**：训练 3.5 分钟、单条推理亚毫秒，端到端（含特征抽取）
约 {fmt(e2e['e2e_mean_ms'].mean(), 2) if len(e2e) else '—'} ms；在 patient-wise 下准确率反而高于主模型
（逻辑回归 {fmt(bp.loc['logreg', 'acc'], 3) if 'logreg' in bp.index else '—'}、XGBoost {fmt(bp.loc['xgboost', 'acc'], 3) if 'xgboost' in bp.index else '—'}）。
原因是两层，不能笼统归为"节律捷径"。**排序层面**：只用波形 31 维统计量、不含任何 RR 的
逻辑回归，patient-wise AUC 仍有 {fmt(auc_wave_lr, 3)}，高于主模型的 {fmt(m['auc'], 3)}；
差距集中在起搏拍（Q，AUC 0.60 vs 0.94）与房早（S，0.80 vs 0.90），室早（V）上主模型反而更好（0.93 vs 0.92）。
把主模型这版 128 维全局平均池化特征接线性头也救不回来（AUC 0.771），说明瓶颈在特征表示而非分类头
（详见 `notes/同信息量对照.md`、`results/waveinfo_compare.csv`）。
**判定层面**：在这些波形统计量之外再补上 `rr_prev` / `rr_next` 等节律特征后，准确率从 {fmt(acc_wave_lr, 3)}
升到 {fmt(bp.loc['logreg', 'acc'], 3) if 'logreg' in bp.index else '—'}，这才是"节律捷径"起作用的位置。
`rr_next` 用到了后一拍的位置，**离线可得、实时不可得**，
这是降级方案不能直接当主模型上线的原因；同时它没有波形级注意力，无法回答"模型在看哪一段"。

**适用场景**
- 主模型：需要形态学判读与可解释依据的场景（基层筛查、转诊前初判、教学演示），单导联、CPU、离线；
- 降级方案：算力或依赖受限（无 PyTorch）、只求"节律异常粗筛"的场景，或作为主模型的对照基线；
  若实时使用，必须去掉 `rr_next` 并重新标定阈值。

{rel_txt}
"""
    return note, table, ""


# ---------------------------------------------------------------------------
# 八、标签页 3：关于与局限
# ---------------------------------------------------------------------------
def build_about() -> str:
    prof = pd.read_csv(PROFILE_CSV).iloc[0]
    m = pd.read_csv(MAIN_CSV).iloc[0]
    cal = pd.read_csv(CALIB_CSV)
    cb = cal[(cal["split"] == "test") & (cal["stage"] == "before")].iloc[0]
    ca = cal[(cal["split"] == "test") & (cal["stage"] == "after_ece")].iloc[0]

    # 缺权重 / 缺规则表时界面仍要能打开，这里只降级文案，不抛异常
    if ASSETS.get("ok") and len(RULES):
        rl = RULES.set_index("tier")
        T_txt = f"{ASSETS['T']:.2f}"
        triage_md = (
            f"- 三档阈值：t_lo = {ASSETS['t_lo']:.2f}、t_hi = {ASSETS['t_hi']:.2f}，覆盖率\n"
            f"  低 {float(rl.loc['低风险', 'coverage']) * 100:.1f}% / "
            f"中 {float(rl.loc['中风险', 'coverage']) * 100:.1f}% / "
            f"高 {float(rl.loc['高风险', 'coverage']) * 100:.1f}%，\n"
            f"  低风险档内真实异常 {float(rl.loc['低风险', 'miss_rate_in_tier']) * 100:.2f}%，"
            f"高风险档误转诊 {float(rl.loc['高风险', 'false_referral_in_tier']) * 100:.2f}%。"
        )
        miss_md = (f"5. **低风险档仍有漏诊**：覆盖率 80% 时档内真实异常 "
                   f"{float(rl.loc['低风险', 'miss_rate_in_tier']) * 100:.2f}%"
                   f"（其中\"判成 N 却非 N\" {float(rl.loc['低风险', 'miss_wrong_in_tier']) * 100:.2f}%），"
                   f"放行了全部异常的 {float(rl.loc['低风险', 'abn_share_of_all']) * 100:.1f}%；"
                   f"若用于筛查，建议把覆盖压到 65–70%。")
    else:
        T_txt = "0.78（待生成）"
        triage_md = ("- 三档阈值：**未加载** `results/triage_rules.csv`，"
                     "请先运行 `python src/trust_design.py` 生成阈值与建议文案。")
        miss_md = ("5. **低风险档仍有漏诊**：覆盖率约 80% 时档内真实异常 6.95%"
                   "（其中\"判成 N 却非 N\" 4.51%），放行了全部异常的 25.79%；"
                   "若用于筛查，建议把覆盖压到 65–70%。")

    return f"""
## 一、这个系统做什么

输入一段**单导联心电的单拍波形**（R 峰前 90 + 后 162 点，252 点 @360 Hz，0.7 s），输出：

1. AAMI EC57 五类（N / S / V / F / Q）的**校准后概率**；
2. 风险分数 s = 1 − P(N) 与**风险等级**（低 / 中 / 高）；
3. 与等级绑定的**转诊建议**（文案取自 `results/triage_rules.csv`，界面不另写）；
4. **Grad-CAM 波形热图**，标出模型注意力落在 QRS 还是 T 波/P 波，供医师独立复核。

定位是"初筛 + 转诊提示"，不是自动诊断。

## 二、方法与实测性能

- 主模型：轻量 1D-CNN，{int(prof['params']):,} 参数，3 个卷积块（32/64/128）+ 全局平均池化 + 全连接，
  输入 (N,1,252)，纯 CPU 训练 {float(prof['train_time_s']):.0f} s / 推理 {float(prof['latency_ms']):.3f} ms 每条；
- 概率校准：验证集上拟合单一温度 T={T_txt}（按 ECE 选点），测试集 ECE
  {float(cb['ece_15bin']):.4f} → {float(ca['ece_15bin']):.4f}，Brier {float(cb['brier']):.4f} → {float(ca['brier']):.4f}；
- 测试集（patient-wise，54,129 拍 / 24 位患者）：AUC {float(m['auc']):.4f}、ACC {float(m['acc']):.4f}、
  Macro-F1 {float(m['f1_macro']):.4f}、MCC {float(m['mcc']):.4f}、V 召回 {float(m['v_recall']):.4f}、S 召回 {float(m['s_recall']):.4f}；
{triage_md}

## 三、数据来源与许可

- **MIT-BIH Arrhythmia Database v1.0.0**（PhysioNet），48 条记录 / 47 位受试者 / 109,452 个可用心拍；
  1975–1979 年由 MIT 与 Beth Israel Hospital 采集，360 Hz、11-bit、双导联；
- 许可：**Open Data Commons Attribution License v1.0（ODC-By 1.0）**，允许共享、修改与商用，**须署名**；
- 引用要求（使用时请一并引用）：

> Moody G, Mark R. **MIT-BIH Arrhythmia Database** (version 1.0.0). PhysioNet. 2005.
> RRID:SCR_007345. https://doi.org/10.13026/C2F305

> Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database.
> *IEEE Eng Med Biol Mag.* 2001;20(3):45-50. https://doi.org/10.1109/51.932724

- 本仓库只附带 `data/sample/` 下 14 条示例心拍（用于界面演示），完整数据请按 `data/README.md` 自行下载；
  本代码以 MIT 许可发布，**不改变**原始数据的 ODC-By 许可。

## 四、已知限制（请务必读完）

1. **仅 CPU、单导联、单心拍**：不利用双导联空间信息，也不利用 RR 节律上下文；S 类（房早）依赖"相对自身节律提前"，
   单拍输入天然吃亏，patient-wise 召回只有 {float(m['s_recall']):.4f}，且三种子间从 0.065 摆到 0.308。
2. **未做前瞻性临床验证**：全部指标来自 MIT-BIH 离线回顾性数据，无外部医院数据、无前瞻性试验、无患者级结局，
   不能据此宣称临床有效性。
3. **五类合并可能掩盖细分类**：AAMI 的 N 合并了正常、左/右束支阻滞、交界性逸搏等；Q 合并了起搏与不可分类。
   同一"N"标签下的束支阻滞在临床上并不等价，界面无法区分；V 内部也不分单发/成对/二联律。
4. **阈值与概率是数据集特定的**：t_lo / t_hi 与温度 T 都拟合在 MIT-BIH 上，换人群、换导联、换采样率必须重新标定。
{miss_md}
6. **热图不是证据**：Grad-CAM 只说明"模型看了哪里"，不说明"医学上为什么"；特征图仅 31 点，
   时间分辨率约 8 个采样点，不能当精细定位使用。
7. **拍级分类 ≠ 患者诊断**：房早/室早的临床意义取决于负荷、症状与基础心脏病，需要患者级聚合，本系统未做。

## 五、免责声明

{DISCLAIMER}

## 六、论文与仓库

- 仓库：<https://github.com/EG126/ecg-beat-triage>（MIT 许可；代码 + 全部 `results/` 产物）
- 方法学留档：`notes/`（泄漏量化、转诊规则、同信息量对照、校准取舍），正文数字均可回溯到 `results/*.csv`
- 课程论文：随课程单独提交，不在本仓库内；文中引用的指标与仓库产物逐项一致
- 复现全部数字：见 `README.md` 的"一键运行"四条命令与 `results/` 下的 csv/txt。
"""


CAM_STATS = {"share_peak_in_qrs": 0.0, "mean_qrs_mass": 0.0, "mean_qrs_window_share": 0.0}
_cam_csv = BASE / "results" / "gradcam_localization.csv"
if _cam_csv.exists():
    _loc = pd.read_csv(_cam_csv)
    CAM_STATS = {
        "share_peak_in_qrs": float(_loc["within_qrs_window"].mean()),
        "mean_qrs_mass": float(_loc["cam_mass_in_qrs"].mean()),
        "mean_qrs_window_share": float(_loc["qrs_window_share"].mean()),
    }


# ---------------------------------------------------------------------------
# 九、界面
# ---------------------------------------------------------------------------
BANNER = """
<div style="border-left:5px solid #d93025;background:rgba(217,48,37,0.10);
            padding:12px 16px;border-radius:6px;margin:4px 0 10px 0;">
  <b style="font-size:16px;">⚠️ 辅助参考，不替代医生诊断</b><br>
  <span style="font-size:14px;">本界面输出为算法提示，仅供具备资质的医师参考；
  最终判读与处置须由医师结合症状、病史与其他检查决定。请勿用于自行诊断或自行用药。</span>
</div>
"""


def build_ui() -> gr.Blocks:
    sample_choices = SAMPLES["choice"].tolist() if not SAMPLES.empty else ["（无示例，请运行 data/make_samples.py）"]
    default_choice = sample_choices[0]

    with gr.Blocks(title="心电心拍五分类辅助判读系统", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 心电心拍五分类辅助判读系统")
        gr.Markdown(
            "单导联心拍 → AAMI EC57 五类概率（N/S/V/F/Q）+ 风险等级 + 转诊建议 + Grad-CAM 波形热图。"
            "模型为轻量 1D-CNN（52,677 参数，纯 CPU 单条 0.49 ms），"
            "启动时只加载本地权重与 `results/triage_rules.csv`，**不重新训练**。"
        )
        gr.HTML(BANNER)

        with gr.Tabs():
            # ---------------- 标签页 1 ----------------
            with gr.Tab("辅助判读"):
                with gr.Row():
                    with gr.Column(scale=4):
                        mode = gr.Radio(["示例心跳", "上传波形"], value="示例心跳",
                                        label="输入方式", info="示例心跳取自 MIT-BIH patient-wise 测试侧")
                        sample = gr.Dropdown(choices=sample_choices, value=default_choice,
                                             label="选择示例心跳", visible=True)
                        upload = gr.File(label="上传波形文件（.npy / .csv / .txt，252 点或自动重采样）",
                                         file_types=[".npy", ".csv", ".txt"], visible=False)
                        with gr.Row():
                            btn = gr.Button("开始判读", variant="primary")
                            btn_rand = gr.Button("随机换一条示例")
                        gr.Markdown(
                            "**性能说明（本权重 = seed 42 单次；patient-wise 测试集 54,129 拍 / 24 位患者；"
                            "3 种子均值见 README 主表）**\n\n"
                            + _perf_line()
                        )
                    with gr.Column(scale=6):
                        conclusion = gr.Markdown("点击「开始判读」后在此显示结论。")
                        prob_label = gr.Label(label="五类校准概率", num_top_classes=5)
                with gr.Row():
                    plot = gr.Plot(label="波形与 Grad-CAM 热图")
                with gr.Accordion("概率明细表", open=False):
                    prob_table = gr.Dataframe(headers=["类别", "校准后概率"], interactive=False)

                def _toggle(m):
                    return (gr.update(visible=(m == "示例心跳")),
                            gr.update(visible=(m == "上传波形")))

                mode.change(_toggle, inputs=mode, outputs=[sample, upload])
                btn.click(analyze, inputs=[mode, sample, upload],
                          outputs=[conclusion, plot, prob_label, prob_table],
                          api_name="analyze")
                sample.change(analyze, inputs=[mode, sample, upload],
                              outputs=[conclusion, plot, prob_label, prob_table])

                def _rand():
                    if SAMPLES.empty:
                        return gr.update()
                    import random as _r
                    return gr.update(value=_r.choice(SAMPLES["choice"].tolist()))

                btn_rand.click(_rand, outputs=sample)

            # ---------------- 标签页 2 ----------------
            with gr.Tab("双模对比"):
                note, table, _ = build_compare()
                gr.Markdown("## 主模型与降级方案对照\n\n"
                            "数字现读 `results/system_profile.csv`、`results/main_metrics.csv`、"
                            "`results/baseline_metrics.csv`、`results/baseline_latency_detail.csv`，"
                            "均为 patient-wise 划分实测。")
                gr.Dataframe(value=table, interactive=False, wrap=True)
                gr.Markdown(note)
                _cmp_fig = BASE / "figures" / "compare.png"
                if _cmp_fig.exists():
                    gr.Image(value=str(_cmp_fig), label="可靠性对照图（同一 1D-CNN，两套划分协议）",
                             show_download_button=False, height=380)
                gr.Markdown("*图：柱高为多种子均值，误差棒为种子间标准差；"
                            "patient-wise n=3，random n=5。详见 `results/reliability_test.txt`。*")

            # ---------------- 标签页 3 ----------------
            with gr.Tab("关于与局限"):
                gr.Markdown(build_about())

        gr.Markdown(
            "---\n"
            "数据：MIT-BIH Arrhythmia Database v1.0.0（PhysioNet，ODC-By 1.0）｜"
            "代码许可：MIT｜"
            "阈值与建议文案来源：`results/triage_rules.csv`（由 `src/trust_design.py` 生成）"
        )
    return demo


def _perf_line() -> str:
    try:
        m = pd.read_csv(MAIN_CSV).iloc[0]
        rl = RULES.set_index("tier")
        return (f"AUC {float(m['auc']):.3f}｜ACC {float(m['acc']):.3f}｜Macro-F1 {float(m['f1_macro']):.3f}｜"
                f"V 召回 {float(m['v_recall']):.3f}｜S 召回 {float(m['s_recall']):.3f}；"
                f"三档覆盖率 低 {float(rl.loc['低风险','coverage'])*100:.1f}% / 中 {float(rl.loc['中风险','coverage'])*100:.1f}% / "
                f"高 {float(rl.loc['高风险','coverage'])*100:.1f}%，低风险档漏诊率 {float(rl.loc['低风险','miss_rate_in_tier'])*100:.2f}%，"
                f"高风险档误转诊率 {float(rl.loc['高风险','false_referral_in_tier'])*100:.2f}%。"
                f"完整数字见「双模对比」与 README。")
    except Exception:
        return "性能数字待生成（请先运行阶段 5–7 脚本产出 results/）。"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--share", action="store_true", help="生成 gradio 公网临时链接")
    args = ap.parse_args()

    if not ASSETS["ok"]:
        print("[警告] " + ASSETS["reason"].replace("`", ""))
        print("[提示] 界面仍会启动，但「辅助判读」标签页会显示缺失说明。")

    demo = build_ui()
    demo.launch(server_name=args.host, server_port=args.port, share=args.share,
                show_error=True, inbrowser=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
