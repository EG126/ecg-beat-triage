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
  ③ 关于与局限 系统说明、数据来源、评估口径与已知限制

用法：
    python app.py                     # 默认 http://127.0.0.1:7860
    python app.py --port 7861 --share # 换端口 / 生成公网临时链接

云上（魔搭创空间 / Hugging Face Space，sdk: gradio）：平台会注入自己的环境变量并跑在容器里，
此时默认监听 0.0.0.0 与平台端口（容器检测见 _default_host）；显式 --host/--port 仍然优先。
"""
from __future__ import annotations

import argparse
import os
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
# 上传波形必须正好是 WIN_LEN 点。模型不知道输入的真实采样率与 R 峰位置，任何"拉成 252 点"
# 的重采样都会改掉时基（1.4 s 被压成 0.7 s、QRS 宽度减半），概率与横轴标注同时失真，
# 因此宁可拒收并说明原因，也不做静默插值。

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
    """返回 {"model", "ckpt", "rules", "t_lo", "t_hi", "T", ...}。

    权重、转诊阈值表、校准温度三者缺任一项都返回 ok=False，由「辅助判读」显示缺失说明。

    温度必须硬失败：t_lo / t_hi 是在 T=0.78 校准后的分数上定的，缺 T 时若退回 1.0，
    档位仍按旧阈值切，判读结论会错而且界面看不出来——所以它和权重同级，不做静默降级。
    其余 results/*.csv 缺失只降级对应区块（见 _PERF_HTML / build_ui 的兜底），不影响启动。
    """
    a: dict = {"ok": False, "reason": "", "missing": ""}
    if not CKPT.exists():
        a["missing"] = "ckpt"
        a["reason"] = (f"未找到模型权重 `{CKPT.relative_to(BASE)}`。\n\n"
                       "仓库随代码附带这个权重（约 220 KB）；缺失通常是 clone 不完整或本地被清理过。"
                       "本地重训：`python src/train_cnn.py`（约 3–5 分钟，纯 CPU，需先准备 data/processed）。")
        return a
    if not TRIAGE_CSV.exists():
        a["missing"] = "rules"
        a["reason"] = (f"未找到转诊规则 `{TRIAGE_CSV.relative_to(BASE)}`。\n\n"
                       "请先运行 `python src/trust_design.py` 生成三档阈值与建议文案。")
        return a

    if not CALIB_CSV.exists():
        a["missing"] = "calib"
        a["reason"] = (f"未找到校准参数 `{CALIB_CSV.relative_to(BASE)}`。\n\n"
                       "三档阈值是在校准后（T=0.78）的风险分数上定的；缺温度时若按 T=1.0 判读，"
                       "档位与覆盖率都会失真，因此这里不降级、直接停用判读。\n"
                       "请重跑 `python src/trust_design.py` 生成校准表。")
        return a

    cal = pd.read_csv(CALIB_CSV)
    cal_row = cal[(cal["split"] == "test") & (cal["stage"] == "after_ece")]
    if not len(cal_row):
        a["missing"] = "calib"
        a["reason"] = (f"`{CALIB_CSV.relative_to(BASE)}` 里没有 split=test × stage=after_ece 这一行，"
                       "取不到部署温度 T。\n\n"
                       "请确认第三列口径未被改动，或重跑 `python src/trust_design.py`。")
        return a
    T = float(cal_row["temperature"].iloc[0])

    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = CNN1D(n_classes=ckpt["n_classes"], channels=tuple(ckpt["channels"]),
                  kernel_size=ckpt["kernel_size"], dropout=ckpt["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    torch.set_num_threads(min(4, torch.get_num_threads() or 4))

    rules = pd.read_csv(TRIAGE_CSV)
    t_lo = float(rules["threshold_t_lo"].iloc[0])
    t_hi = float(rules["threshold_t_hi"].iloc[0])

    # T 已在上面取到并校验过（部署值 = 按验证集 ECE 选点那一行，取舍见 notes/转诊规则设计.md）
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
# Linux 容器（如 HF Space）默认没有中文字体：matplotlib 会把汉字画成方框，只在 stderr
# 留一条 "Glyph missing" 警告，界面上完全看不出来。这里先挑一个真实存在的字体；
# 一个都没有就把图内标签切成英文，保证图和数值仍然可读。
CJK_CANDIDATES = ("Noto Sans CJK SC", "Noto Sans CJK JP", "Source Han Sans SC",
                  "AR PL UMing CN", "WenQuanYi Zen Hei", "WenQuanYi Micro Hei",
                  "Microsoft YaHei", "SimHei", "PingFang SC")


def _pick_cn_font() -> str | None:
    try:
        from matplotlib import font_manager

        have = {f.name for f in font_manager.fontManager.ttflist}
    except Exception:
        return None
    return next((n for n in CJK_CANDIDATES if n in have), None)


CJK_FONT = _pick_cn_font()


def setup_cn_font() -> None:
    fallback = [CJK_FONT] if CJK_FONT else []
    plt.rcParams["font.sans-serif"] = fallback + ["DejaVu Sans", "Arial", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False


def _t(cn: str, en: str) -> str:
    """有中文字体用中文标签，没有则退回英文，避免整张图变豆腐块。"""
    return cn if CJK_FONT else en


def plot_result(res: dict, wave_mv: np.ndarray) -> plt.Figure:
    """上：波形 + Grad-CAM 热图（R 峰、QRS 区标注）；下：五类校准概率。"""
    setup_cn_font()
    paper = "#FFFFFF"
    ink = "#17252B"
    sub = "#56666B"
    faint = "#7B898D"
    rule = "#DCE3E1"
    teal = "#0C6B64"
    muted = "#CBD5D2"
    plt.rcParams.update({
        "axes.edgecolor": rule, "axes.linewidth": 0.8,
        "axes.labelcolor": sub, "text.color": ink,
        "xtick.color": faint, "ytick.color": faint,
    })
    cmap = LinearSegmentedColormap.from_list(
        "cam", [paper, "#CFE9E4", "#8FC9C0", teal])
    fig = plt.figure(figsize=(9.4, 5.15), dpi=150)
    fig.patch.set_facecolor(paper)
    gs = fig.add_gridspec(2, 1, height_ratios=[2.5, 1.0], hspace=0.60,
                          left=0.08, right=0.925, top=0.89, bottom=0.12)

    ax = fig.add_subplot(gs[0])
    ax.set_facecolor(paper)
    t = np.arange(WIN_LEN)
    lo, hi = float(wave_mv.min()) - 0.12, float(wave_mv.max()) + 0.12
    rgba = cmap(np.clip(res["cam"], 0, 1))
    rgba[..., 3] = np.clip(res["cam"], 0, 1) ** 0.7 * 0.82
    ax.imshow(rgba[None, :, :], aspect="auto", extent=(0, WIN_LEN - 1, lo, hi),
              origin="lower", zorder=0, interpolation="bilinear")
    ax.plot(t, wave_mv, color=ink, lw=1.25, zorder=3)

    hw = qrs_half_width(res["pred"])
    ax.axvspan(WIN_PRE - hw, WIN_PRE + hw, color=sub, alpha=0.06, zorder=1)
    ax.axvline(WIN_PRE, color=teal, ls=(0, (4, 3)), lw=1.0, zorder=4)
    ax.text(WIN_PRE + 4, hi - 0.08 * (hi - lo), _t("R 峰", "R peak"),
            color=teal, fontsize=9, va="top")
    ax.text(WIN_PRE - hw + 3, lo + 0.02 * (hi - lo), f"QRS ±{hw / FS * 1000:.0f} ms",
            fontsize=8.5, color=faint, va="bottom")
    ax.set_xlim(0, WIN_LEN - 1)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(_t("采样点（360 Hz；0 = R 峰前 250 ms）",
                     "Sample index (360 Hz; 0 = 250 ms before R peak)"), fontsize=9)
    ax.set_ylabel(_t("幅值 mV（减基线）", "Amplitude (mV, baseline removed)"), fontsize=9)
    ax.set_title(_t(f"波形与 Grad-CAM 注意力  /  预测 {CLASSES[res['pred']]} "
                    f"(p={res['probs'][res['pred']]:.3f})  /  {res['tier']}",
                    f"ECG beat & Grad-CAM  /  pred {CLASSES[res['pred']]} "
                    f"(p={res['probs'][res['pred']]:.3f})  /  {TIER_EN.get(res['tier'], res['tier'])}"),
                 fontsize=10.5, loc="left", pad=10, color=sub)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8.5, length=3)
    ax.grid(axis="y", color=rule, ls=":", lw=0.65, alpha=0.9)
    ax.set_axisbelow(True)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=ax, pad=0.012, fraction=0.022, aspect=26)
    cb.set_label("Grad-CAM", fontsize=8, color=faint)
    cb.ax.tick_params(labelsize=7.5, length=2, colors=faint)
    cb.outline.set_visible(False)

    axb = fig.add_subplot(gs[1])
    axb.set_facecolor(paper)
    fill = [teal if i == res["pred"] else muted for i in range(len(CLASSES))]
    axb.barh(CLASSES, res["probs"], color=fill, height=0.52, zorder=2)
    for i, v in enumerate(res["probs"]):
        axb.text(v + 0.012, i, f"{v:.3f}", va="center", fontsize=8.5,
                 color=ink if i == res["pred"] else faint,
                 fontweight="bold" if i == res["pred"] else "normal")
    axb.set_xlim(0, 1.10)
    axb.set_xlabel(_t(f"校准后概率（温度缩放 T={ASSETS['T']:.2f}）",
                      f"Calibrated probability (temperature T={ASSETS['T']:.2f})"), fontsize=9)
    axb.set_yticks(range(len(CLASSES)))
    axb.set_yticklabels(CLASSES, fontsize=9)
    axb.invert_yaxis()
    for s in ("top", "right", "left"):
        axb.spines[s].set_visible(False)
    axb.tick_params(labelsize=8.5, length=0)
    axb.grid(axis="x", color=rule, ls=":", lw=0.65, alpha=0.9)
    axb.set_axisbelow(True)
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
    if w.size != WIN_LEN:
        raise gr.Error(
            f"波形是 {w.size} 点，本模型只接受正好 {WIN_LEN} 点（以 R 峰为中心、"
            f"R 峰前 {WIN_PRE} 点 / 后 {WIN_POST} 点，按 360 Hz 即 0.7 s）的单拍切片。\n"
            f"不做自动重采样：模型不知道你的采样率与 R 峰位置，硬拉成 {WIN_LEN} 点会改掉时基，"
            f"概率和横轴标注都会失真。请先按 {WIN_LEN} 点切好再上传，"
            f"或改用「示例心跳」查看完整判读流程。")
    return w.astype(np.float32)


def analyze(mode: str, sample_choice: str, uploaded: str | None):
    """返回 (判读结果卡 HTML, 图)。"""
    if not ASSETS["ok"]:
        what = {"ckpt": "缺少模型权重", "rules": "缺少转诊规则表",
                "calib": "缺少校准参数"}.get(ASSETS.get("missing"), "缺少运行所需文件")
        return (f'<div class="rp-report"><div class="rp-empty"><h3>{what}</h3>'
                f'<p>{ASSETS["reason"].replace(chr(10), "<br>")}</p></div></div>'), gr.update(visible=False)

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

    # 结果卡：阈值、条件、建议文案全部取自 results/triage_rules.csv
    conclusion = report_html(res, src, truth, rr_txt, row)
    fig = plot_result(res, res["xn"])
    return conclusion, gr.update(value=fig, visible=True)


# ---------------------------------------------------------------------------
# 七、标签页 2：双模对比（数字全部现读 results/）
# ---------------------------------------------------------------------------
def fmt(x, nd=4):
    try:
        v = float(x)
        return f"{v:.{nd}f}" if np.isfinite(v) else "—"
    except Exception:
        return "—"


TIER_CLS = {"低风险": "low", "中风险": "mid", "高风险": "high"}
TIER_EN = {"低风险": "low risk", "中风险": "mid risk", "高风险": "high risk"}


def report_html(res: dict, src: str, truth, rr_txt: str, row: pd.Series) -> str:
    """按“结论 → 证据 → 方法学脚注”组织单次判读报告。"""
    tier, pred = res["tier"], CLASSES[res["pred"]]
    p = res["probs"]
    cls = TIER_CLS.get(tier, "mid")

    if CAM_STATS.get("ok"):
        cam_ref = (f"300 条随机正确心拍上，峰值落入 QRS 窗的比例 "
                   f"{CAM_STATS['share_peak_in_qrs'] * 100:.1f}%，窗内权重均值 "
                   f"{CAM_STATS['mean_qrs_mass']:.3f}（窗宽占比 "
                   f"{CAM_STATS['mean_qrs_window_share']:.3f}），按类拆分见 README；"
                   f"热图只说明模型关注的位置，供医师独立复核，不构成诊断证据")
    else:
        cam_ref = ("`results/gradcam_localization.csv` 缺失，逐类定位统计不可用；"
                   "热图本身仍按当前波形计算，只说明模型关注的位置，不构成诊断证据")

    rows = []
    for i, c in enumerate(CLASSES):
        v = float(p[i])
        on = " on" if i == res["pred"] else ""
        rows.append(
            f'<div class="rp-prow{on}"><span class="k">{c}</span>'
            f'<span class="track"><span class="fill" style="width:{v * 100:.2f}%"></span></span>'
            f'<span class="v">{v:.4f}</span></div>')

    truth_txt = '<span class="rp-na">无标注</span>'
    if truth is not None:
        same = truth == pred
        truth_txt = (f'<span class="{"rp-match" if same else "rp-mismatch"}">{truth} · '
                     f'{"一致" if same else "不一致"}</span>')

    # 规则档位看的是 P(N)，argmax 看的是最大类别概率，两者可以不一致：
    # P(N)=0.16 但 S=0.56 时仍进低风险档。这种卡片必须点明，否则"低风险/自动归档"
    # 会和右侧的预测类别 S 互相打脸。
    flag = ""
    if tier == "低风险" and pred != "N":
        flag = (f'<p class="rp-flag"><b>档位与类别不一致：</b>概率最高的类别是 {pred}'
                f'（{float(p[res["pred"]]):.3f}），但 P(N) = {float(p[IDX_N]):.3f} 仍高于低风险阈值 '
                f'{ASSETS["t_lo"]:.2f}，所以按规则落入低风险档。'
                f'该档实测仍含 {float(row["miss_rate_in_tier"]) * 100:.2f}% 的真实异常，'
                f'不能读作"正常"。</p>')

    return f"""
<div class="rp-report {cls}">
  <section class="rp-decision">
    <div class="rp-decision-main">
      <span class="rp-label">三档转诊结论</span>
      <div class="rp-tierline"><strong class="rp-tier">{tier}</strong><span>{row['condition']}</span></div>
      <p class="rp-action">{row['action']}</p>
      {flag}
    </div>
    <div class="rp-pred">
      <span class="rp-label">模型预测类别</span>
      <strong class="rp-class">{pred}</strong>
      <span class="rp-class-cn">{CLASS_CN[pred][2:]}</span>
      <span class="rp-p">校准概率 <b>{float(p[res['pred']]):.3f}</b></span>
    </div>
  </section>

  <section class="rp-evidence">
    <div class="rp-section-head"><h3>判读证据</h3><span>五类概率 · 温度缩放 T={ASSETS['T']:.2f}</span></div>
    <div class="rp-evidence-grid">
      <div class="rp-probs">{''.join(rows)}</div>
      <dl class="rp-keyfacts">
        <div><dt>风险分数 s = 1 − P(N)</dt><dd>{res['score']:.4f}</dd></div>
        <div><dt>该档覆盖率 · 测试集</dt><dd>{row['coverage'] * 100:.1f}%</dd></div>
        <div><dt>示例真实标注</dt><dd>{truth_txt}</dd></div>
      </dl>
    </div>
    <div class="rp-cam-brief"><span>下图热图定位</span> 峰值相对 R 峰
      <b>{res['peak_offset_ms']:+.0f} ms</b>，QRS 窗内权重占比 <b>{res['mass_in_qrs'] * 100:.0f}%</b>。
    </div>
  </section>

  <details class="rp-details">
    <summary>输入与规则明细</summary>
    <dl class="rp-facts">
      <div class="rp-fact wide"><dt>输入来源</dt><dd>{src}</dd></div>
      <div class="rp-fact"><dt>前一拍 RR 间期</dt><dd>{rr_txt}</dd></div>
      <div class="rp-fact"><dt>判读条件</dt><dd>{row['condition']}</dd></div>
      <div class="rp-fact wide"><dt>规则依据</dt><dd>{row['rationale']}</dd></div>
    </dl>
  </details>
  <details class="rp-details">
    <summary>方法学与热图限制</summary>
    <div class="rp-method">特征图仅 {res['cam_len']} 点（经 3 次池化），上采样到 {WIN_LEN} 点只为叠图，
      时间分辨率约 {WIN_LEN // max(res['cam_len'], 1)} 个原始采样点。参考：{cam_ref}。
  </details>
  <div class="rp-foot"><b>辅助参考，不替代医生诊断。</b>
    最终判读与处置须由具备资质的医师结合症状、病史与其他检查决定。</div>
</div>
"""


def build_compare() -> tuple[str, pd.DataFrame, str]:
    prof = pd.read_csv(PROFILE_CSV)
    main = pd.read_csv(MAIN_CSV)
    bm = pd.read_csv(BASE_METRICS)
    bl = pd.read_csv(BASE_LATENCY) if BASE_LATENCY.exists() else pd.DataFrame()

    m = main[(main["split"] == "patient_wise") & (main["model"] == "cnn1d")].iloc[0]
    p = prof[prof["model"] == "cnn1d"].iloc[0]
    bp = bm[bm["split"] == "patient_wise"].set_index("model")
    e2e = bl[bl["split"] == "patient_wise"].set_index("model") if len(bl) else pd.DataFrame()
    rc = pd.read_csv(RELIABILITY_CSV)
    pw = rc[rc["split"] == "patient_wise"]
    rd = rc[rc["split"] == "random"]
    auc_pw_mean, auc_pw_std = pw["auc"].mean(), pw["auc"].std(ddof=1)
    auc_rd_mean, auc_rd_std = rd["auc"].mean(), rd["auc"].std(ddof=1)
    s_recall_mean = pw["s_recall"].mean()
    s_recall_lo, s_recall_hi = pw["s_recall"].min(), pw["s_recall"].max()

    # 同信息量对照（31 维波形统计量 + LR，不含任何 RR）：用于解释与主模型的差异来源。
    # 统一取臂 A2：它和 CNN 用同一批 45,250 条训练心拍 fit，才是同信息量的比较；
    # 臂 A1（全部 55,323 条训练心拍）只留在 README 的表里作旁证，界面不混用两臂数字。
    wi = pd.read_csv(WAVEINFO_CSV)
    row = wi[wi["arm"].astype(str).str.startswith("A2")]
    auc_wave_lr = float(row["auc"].iloc[0]) if len(row) else float("nan")
    acc_wave_lr = float(row["acc"].iloc[0]) if len(row) else float("nan")
    a1_row = wi[wi["arm"].astype(str).str.startswith("A1")]
    acc_wave_lr_a1 = float(a1_row["acc"].iloc[0]) if len(a1_row) else float("nan")
    c_row = wi[wi["arm"].astype(str).str.startswith("C ")]
    auc_cnn_probe = float(c_row["auc"].iloc[0]) if len(c_row) else float("nan")
    per = pd.read_csv(BASE / "results" / "waveinfo_perclass.csv")

    def _class_auc(prefix: str, cls: str) -> float:
        q = per[per["arm"].astype(str).str.startswith(prefix) & (per["class"] == cls)]
        return float(q["auc_ovr"].iloc[0]) if len(q) else float("nan")

    # 表格用自建 HTML：7 列在 1240px 容器里放得下，模型名与角色分两行，避免 Gradio 表格折行
    def _tr(name: str, role: str, auc: str, acc: float, f1: float,
            lat: float, lat_p95: float, e2e: str, size: str, size_sub: str,
            main: bool = False) -> str:
        cls = ' class="main"' if main else ""
        b = (lambda s: f"<b>{s}</b>") if main else (lambda s: s)
        return (
            f'<tr{cls}><td class="model">{name}<span>{role}</span></td>'
            f'<td class="n">{b(auc)}</td>'
            f'<td class="n">{b(fmt(acc))}</td>'
            f'<td class="n">{b(fmt(f1))}</td>'
            f'<td class="n">{fmt(lat, 3)} ms<span>p95 {fmt(lat_p95, 3)}</span></td>'
            f'<td class="n">{e2e}</td>'
            f'<td class="n">{size}<span>{size_sub}</span></td></tr>')

    auc_main_txt = f"{auc_pw_mean:.4f} ± {auc_pw_std:.4f}"
    trs = [_tr("1D-CNN", "主推理 · 形态学 + 可解释", auc_main_txt, float(m["acc"]),
              float(m["f1_macro"]), float(p["latency_ms"]), float(p["latency_p95_ms"]),
              "—", f"{fmt(p['model_file_mb'], 2)} MB", f"{int(p['params']):,} 参数", main=True)]
    for name, label in (("logreg", "逻辑回归"), ("xgboost", "XGBoost")):
        if name not in bp.index:
            continue
        b = bp.loc[name]
        e = e2e.loc[name] if name in getattr(e2e, "index", []) else None
        e_txt = (f"{fmt(e['e2e_mean_ms'], 2)} ms<span>p95 {fmt(e['e2e_p95_ms'], 2)}</span>"
                 if e is not None else "—")
        trs.append(_tr(f"降级 · {label}", "节律 + 统计特征，无波形注意力",
                       fmt(b["auc"]), float(b["acc"]), float(b["f1_macro"]),
                       float(b["latency_ms"]), float(b["latency_p95_ms"]),
                       e_txt, "未入库", "手工特征"))

    table = ('<div class="rp-table"><table class="rp-mtable"><thead><tr>'
             '<th>模型</th><th class="n">AUC</th><th class="n">ACC</th><th class="n">Macro-F1</th>'
             '<th class="n">单条延迟</th><th class="n">端到端</th><th class="n">规模</th>'
             "</tr></thead><tbody>" + "".join(trs) + "</tbody></table></div>")

    rel_txt = (f"主模型行 AUC 为 patient-wise {len(pw)} 种子均值 ± 标准差；"
               f"同一配方在随机划分下为 {auc_rd_mean:.4f} ± {auc_rd_std:.4f}"
               f"（{len(rd)} 个种子），差异来自患者泄漏，不对外引用随机划分结果。")
    train_min = float(p["train_time_s"]) / 60

    note = f"""
### 怎么读这张表

#### 主模型（1D-CNN）

{int(p['params']):,} 参数、{fmt(p['model_file_mb'], 2)} MB、单条 {fmt(p['latency_ms'], 3)} ms。
输入只有单导联 {WIN_LEN} 点波形，不依赖 RR 间期，因此可以逐拍独立判读、可离线部署在普通笔记本上；
最后一层特征图直接支撑 1D Grad-CAM，这是本系统"给出可核对依据"的基础。

代价是 patient-wise 下 AUC 为 {auc_pw_mean:.4f}，S 类召回三种子均值 {s_recall_mean:.3f}
（范围 {s_recall_lo:.3f}–{s_recall_hi:.3f}）——跨患者泛化有限。

#### 降级方案（逻辑回归 / XGBoost，手工统计特征）

本权重训练 {train_min:.1f} 分钟、单条推理亚毫秒，端到端（含特征抽取）约
{fmt(e2e['e2e_mean_ms'].mean(), 2) if len(e2e) else '—'} ms。
在 patient-wise 下准确率反而高于主模型：逻辑回归
{fmt(bp.loc['logreg', 'acc'], 3) if 'logreg' in bp.index else '—'}、
XGBoost {fmt(bp.loc['xgboost', 'acc'], 3) if 'xgboost' in bp.index else '—'}。
原因分两层，不能笼统归为"节律捷径"。

#### 第一层：排序能力

只用波形统计量、不含任何 RR 的逻辑回归（臂 A2，与 CNN 同批训练心拍），
patient-wise AUC 仍有 {fmt(auc_wave_lr, 3)}，高于主模型的 {auc_pw_mean:.3f}。差距集中在起搏拍
（Q，AUC {fmt(_class_auc('B ', 'Q'), 3)} vs {fmt(_class_auc('A2', 'Q'), 3)}）
与房早（S，{fmt(_class_auc('B ', 'S'), 3)} vs {fmt(_class_auc('A2', 'S'), 3)}）；
室早（V）上主模型为 {fmt(_class_auc('B ', 'V'), 3)}，对照为 {fmt(_class_auc('A2', 'V'), 3)}，
正常拍（N）两者持平（{fmt(_class_auc('B ', 'N'), 3)} vs {fmt(_class_auc('A2', 'N'), 3)}）。

把主模型这版全局平均池化特征接线性头也救不回来（AUC {fmt(auc_cnn_probe, 3)}），
说明瓶颈在特征表示而非分类头（详见 `notes/同信息量对照.md`、`results/waveinfo_compare.csv`）。

#### 第二层：判定能力

在这些波形统计量之外再补上 `rr_prev` / `rr_next` 等节律特征后，准确率从 {fmt(acc_wave_lr, 3)}
升到 {fmt(bp.loc['logreg', 'acc'], 3) if 'logreg' in bp.index else '—'}——但这两个数不是同一个 fit 集：
前者是臂 A2（31 维，与 CNN 同批 45,250 拍），后者是交付的 58 维降级模型（全部 55,323 拍）。
同 fit 集上臂 A1 的 31 维只有 {fmt(acc_wave_lr_a1, 3)}，所以这段增益里既有节律信息、也有训练样本量，
不能整体算作"节律捷径"的功劳。

`rr_next` 用到了后一拍的位置，**离线可得、实时不可得**，这是降级方案不能直接当主模型上线的原因；
同时它没有波形级注意力，无法回答"模型在看哪一段"。

#### 适用场景

- **主模型**：需要形态学判读与可解释依据的场景（基层筛查、转诊前初判、教学演示），单导联、CPU、离线；
- **降级方案**：算力或依赖受限（无 PyTorch）、只求"节律异常粗筛"的场景，或作为主模型的对照基线；
  若实时使用，必须去掉 `rr_next` 并重新标定阈值。

#### 可靠性口径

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
    rel = pd.read_csv(RELIABILITY_CSV)
    pw = rel[rel["split"] == "patient_wise"]
    auc_mean, auc_std = pw["auc"].mean(), pw["auc"].std(ddof=1)
    f1_mean, mcc_mean = pw["f1_macro"].mean(), pw["mcc"].mean()
    s_lo, s_hi = pw["s_recall"].min(), pw["s_recall"].max()
    test_n = int(prof["latency_n"])
    n_samples = len(SAMPLES)

    # 缺权重 / 缺规则表时界面仍要能打开，这里只降级文案，不抛异常
    if ASSETS.get("ok") and len(RULES):
        rl = RULES.set_index("tier")
        T_txt = f"{ASSETS['T']:.2f}"
        low = rl.loc["低风险"]
        triage_md = (
            f"- 三档阈值：t_lo = {ASSETS['t_lo']:.2f}、t_hi = {ASSETS['t_hi']:.2f}；"
            f"覆盖率 低 {float(low['coverage']) * 100:.1f}% / "
            f"中 {float(rl.loc['中风险', 'coverage']) * 100:.1f}% / "
            f"高 {float(rl.loc['高风险', 'coverage']) * 100:.1f}%。\n"
            f"- 低风险档内真实异常 {float(low['miss_rate_in_tier']) * 100:.2f}%；"
            f"高风险档误转诊 {float(rl.loc['高风险', 'false_referral_in_tier']) * 100:.2f}%。"
        )
        miss_md = (f"5. **低风险档仍有漏诊**：当前覆盖率 {float(low['coverage']) * 100:.1f}%，"
                   f"档内真实异常 {float(low['miss_rate_in_tier']) * 100:.2f}%"
                   f"（其中判成 N 却非 N 为 {float(low['miss_wrong_in_tier']) * 100:.2f}%），"
                   f"放行了全部异常的 {float(low['abn_share_of_all']) * 100:.1f}%。"
                   f"若用于筛查，应进一步压低低风险档的放行比例。")
    else:
        T_txt = "未加载"
        triage_md = ("- 三档阈值：**未加载** `results/triage_rules.csv`，"
                     "请先运行 `python src/trust_design.py` 生成阈值与建议文案。")
        miss_md = ("5. **低风险档仍有漏诊**：阈值表未加载，当前无法给出档内漏诊与覆盖率；"
                   "用于筛查前必须先重建并复核三档阈值。")

    return f"""
## 一、这个系统做什么

输入一段**单导联心电的单拍波形**（R 峰前 {WIN_PRE} + 后 {WIN_POST} 点，{WIN_LEN} 点 @{FS} Hz，{WIN_LEN / FS:.1f} s），输出：

1. AAMI EC57 五类（N / S / V / F / Q）的**校准后概率**；
2. 风险分数 s = 1 − P(N) 与**风险等级**（低 / 中 / 高）；
3. 与等级绑定的**转诊建议**（文案取自 `results/triage_rules.csv`，界面不另写）；
4. **Grad-CAM 波形热图**，标出模型注意力落在 QRS 还是 T 波/P 波，供医师独立复核。

定位是“初筛 + 转诊提示”，不是自动诊断。

## 二、方法与实测性能

- 主模型：轻量 1D-CNN，{int(prof['params']):,} 参数，3 个卷积块（32/64/128）+ 全局平均池化 + 全连接，
  输入 (N,1,{WIN_LEN})，纯 CPU 训练 {float(prof['train_time_s']):.0f} s / 推理 {float(prof['latency_ms']):.3f} ms 每条；
- 概率校准：验证集上拟合单一温度 **T={T_txt}**（按 ECE 选点）；当前权重在测试集上的 ECE
  {float(cb['ece_15bin']):.4f} → {float(ca['ece_15bin']):.4f}，Brier {float(cb['brier']):.4f} → {float(ca['brier']):.4f}；
- 测试集（patient-wise，{test_n:,} 拍）：**AUC {auc_mean:.4f} ± {auc_std:.4f}**（{len(pw)} 种子），
  Macro-F1 {f1_mean:.4f}、MCC {mcc_mean:.4f}；当前权重 ACC {float(m['acc']):.4f}。
- S 类召回在三种子间为 {s_lo:.3f}–{s_hi:.3f}，波动本身就是结论的一部分，不应只报最好的一次。
{triage_md}

## 三、数据来源与许可

- **MIT-BIH Arrhythmia Database v1.0.0**（PhysioNet），单导联 {FS} Hz 心电与专家标注；
- 许可：**Open Data Commons Attribution License v1.0（ODC-By 1.0）**，允许共享、修改与商用，**须署名**；
- 引用要求（使用时请一并引用）：

> Moody G, Mark R. **MIT-BIH Arrhythmia Database** (version 1.0.0). PhysioNet. 2005.
> RRID:SCR_007345. https://doi.org/10.13026/C2F305

> Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database.
> *IEEE Eng Med Biol Mag.* 2001;20(3):45-50. https://doi.org/10.1109/51.932724

- 本仓库只附带 `data/sample/` 下 {n_samples} 条示例心拍（用于界面演示），完整数据请按 `data/README.md` 自行下载；
  本代码以 MIT 许可发布，**不改变**原始数据的 ODC-By 许可。

## 四、已知限制（请务必读完）

1. **仅 CPU、单导联、单心拍**：不利用双导联空间信息，也不利用 RR 节律上下文；S 类（房早）依赖“相对自身节律提前”，
   单拍输入天然吃亏，patient-wise 召回在三种子间从 {s_lo:.3f} 摆到 {s_hi:.3f}。
2. **未做前瞻性临床验证**：全部指标来自 MIT-BIH 离线回顾性数据，无外部医院数据、无前瞻性试验、无患者级结局，
   不能据此宣称临床有效性。
3. **五类合并可能掩盖细分类**：AAMI 的 N 合并了正常、左/右束支阻滞、交界性逸搏等；Q 合并了起搏与不可分类。
   同一“N”标签下的束支阻滞在临床上并不等价，界面无法区分；V 内部也不分单发/成对/二联律。
4. **阈值与概率是数据集特定的**：t_lo / t_hi 与温度 T 都拟合在 MIT-BIH 上，换人群、换导联、换采样率必须重新标定。
{miss_md}
6. **热图不是证据**：Grad-CAM 只说明“模型看了哪里”，不说明“医学上为什么”；特征图经多次池化，
   时间分辨率低于原始波形，不能当精细定位使用。
7. **拍级分类 ≠ 患者诊断**：房早/室早的临床意义取决于负荷、症状与基础心脏病，需要患者级聚合，本系统未做。

## 五、免责声明

{DISCLAIMER}

## 六、仓库与复现

- 仓库：[EG126/ecg-beat-triage](https://github.com/EG126/ecg-beat-triage)；
- 安装、启动与一键复现命令见 `README.md`；
- 本页与对比页的数字均现读 `results/*.csv`，阈值与建议文案现读 `results/triage_rules.csv`。
"""


CAM_STATS = {"ok": False, "share_peak_in_qrs": 0.0, "mean_qrs_mass": 0.0, "mean_qrs_window_share": 0.0}
_cam_csv = BASE / "results" / "gradcam_localization.csv"
if _cam_csv.exists():
    _loc = pd.read_csv(_cam_csv)
    CAM_STATS = {
        "ok": True,
        "share_peak_in_qrs": float(_loc["within_qrs_window"].mean()),
        "mean_qrs_mass": float(_loc["cam_mass_in_qrs"].mean()),
        "mean_qrs_window_share": float(_loc["qrs_window_share"].mean()),
    }


# ---------------------------------------------------------------------------
# 九、界面
# ---------------------------------------------------------------------------
CUSTOM_CSS = r"""
:root{
  --rp-bg:#F4F6F3; --rp-surface:#FFFFFF; --rp-soft:#EDF3F0;
  --rp-ink:#17252B; --rp-sub:#52646A; --rp-faint:#74868A;
  --rp-rule:#D6DFDC; --rp-rule-soft:#E8EEEB;
  --rp-accent:#0C6B64; --rp-accent-strong:#084F4A; --rp-on-accent:#FFFFFF;
  --rp-low:#0C6B64; --rp-low-bg:#E9F3EF;
  --rp-mid:#895B0B; --rp-mid-bg:#FBF2DE;
  --rp-high:#A13B30; --rp-high-bg:#FBECE8;
  --rp-serif:"Source Han Serif SC","Noto Serif SC","Songti SC",SimSun,serif;
  --rp-sans:"Microsoft YaHei","PingFang SC","Hiragino Sans GB",system-ui,sans-serif;
  --rp-mono:"Cascadia Mono",Consolas,"SF Mono",ui-monospace,monospace;
}
html,body,gradio-app,.gradio-container{background:var(--rp-bg)!important;color:var(--rp-ink);}
.gradio-container{max-width:1240px!important;width:100%!important;box-sizing:border-box!important;
  margin:0 auto!important;font-family:var(--rp-sans)!important;padding:0 28px 34px!important;}
footer{display:none!important;}
.prose{max-width:none!important;}
button:focus-visible,summary:focus-visible,input:focus-visible{outline:2px solid var(--rp-accent)!important;outline-offset:3px;}

/* 抬头：模型身份与对外评估口径分开呈现 */
.rp-head{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:36px;align-items:end;
  padding:30px 0 22px;border-top:4px solid var(--rp-accent);}
.rp-kicker{font-family:var(--rp-mono);font-size:11px;letter-spacing:.08em;color:var(--rp-accent);margin-bottom:8px;}
.rp-head h1{font-family:var(--rp-serif);font-weight:600;font-size:32px;line-height:1.25;
  letter-spacing:.01em;margin:0 0 9px;color:var(--rp-ink);}
.rp-head p{margin:0;max-width:64ch;color:var(--rp-sub);font-size:13.5px;line-height:1.75;}
.rp-head-auc{min-width:230px;padding:4px 0 3px 24px;border-left:1px solid var(--rp-rule);}
.rp-head-auc span{display:block;font-size:11.5px;color:var(--rp-sub);line-height:1.6;}
.rp-head-auc strong{display:block;font-family:var(--rp-mono);font-size:25px;line-height:1.35;
  color:var(--rp-ink);font-weight:600;letter-spacing:-.03em;margin:3px 0;}
.rp-head-auc small{font-size:11px;color:var(--rp-faint);}
.rp-chips{display:flex;flex-wrap:wrap;gap:7px 18px;padding:10px 0 14px;border-top:1px solid var(--rp-rule);}
.rp-chip{font-family:var(--rp-mono);font-size:11px;color:var(--rp-sub);white-space:nowrap;}
.rp-disclaim{display:flex;gap:10px;align-items:flex-start;font-size:12px;color:var(--rp-sub);
  margin:0 0 12px;padding:9px 12px;line-height:1.65;background:var(--rp-high-bg);border-left:3px solid var(--rp-high);}
.rp-disclaim b{color:var(--rp-high);font-weight:600;white-space:nowrap;}

/* 页签 */
.tabs,.tab-nav{border:none!important;}
.tab-nav{margin-bottom:18px!important;border-bottom:1px solid var(--rp-rule)!important;}
button[role="tab"]{font-family:var(--rp-sans)!important;font-size:14px!important;color:var(--rp-faint)!important;
  font-weight:500!important;padding:10px 3px 12px!important;margin-right:30px!important;border:none!important;}
button[role="tab"][aria-selected="true"]{color:var(--rp-accent)!important;font-weight:600!important;}
.tab-nav button.selected,.tab-nav button[aria-selected="true"]{border-bottom:2px solid var(--rp-accent)!important;}

/* 输入区与结果区不是同权重卡片：输入是工具栏，结果是判读单 */
.rp-layout{align-items:flex-start!important;gap:20px!important;}
.rp-panel{border:1px solid var(--rp-rule)!important;background:var(--rp-surface)!important;
  border-radius:6px!important;padding:20px!important;box-shadow:none!important;}
.rp-panel .block,.rp-panel .form{border:none!important;background:transparent!important;box-shadow:none!important;
  padding:0!important;margin:0!important;}
.rp-panel .wrap{border:1px solid var(--rp-rule)!important;border-radius:4px!important;background:var(--rp-surface)!important;}
.rp-panel .wrap label{background:var(--rp-surface)!important;border:1px solid transparent!important;border-radius:3px!important;}
.rp-panel .wrap label.selected{background:var(--rp-soft)!important;border-color:var(--rp-accent)!important;}
.rp-panel .wrap label.selected span{color:var(--rp-accent)!important;font-weight:600!important;}
.rp-out{padding:0!important;min-width:0!important;}
.rp-out .html-container{padding:0!important;}
.rp-panel-title{font-family:var(--rp-serif);font-size:19px;color:var(--rp-ink);font-weight:600;margin:0 0 4px;}
.rp-panel-sub{font-size:12px;line-height:1.65;color:var(--rp-faint);margin:0 0 18px;}
.gradio-container label span{font-size:12.5px!important;color:var(--rp-sub)!important;}
.gradio-container input[type=text],.gradio-container textarea,.gradio-container select{
  border-radius:4px!important;border-color:var(--rp-rule)!important;background:var(--rp-surface)!important;
  color:var(--rp-ink)!important;font-size:13px!important;}
.gradio-container .wrap{border-radius:4px!important;}
.gradio-container button.primary,.rp-btn button{background:var(--rp-accent)!important;border:1px solid var(--rp-accent)!important;
  border-radius:4px!important;color:var(--rp-on-accent)!important;font-weight:600!important;box-shadow:none!important;
  min-height:42px!important;}
.gradio-container button.primary:hover,.rp-btn button:hover{background:var(--rp-accent-strong)!important;}
.rp-btn2,button.rp-btn2{background:var(--rp-surface)!important;border:1px solid var(--rp-rule)!important;
  color:var(--rp-sub)!important;border-radius:4px!important;box-shadow:none!important;min-height:42px!important;}
.rp-meta{margin-top:18px;padding-top:14px;border-top:1px solid var(--rp-rule);
  font-size:11.5px;color:var(--rp-faint);line-height:1.8;}
.rp-meta-h{display:block;font-size:11px;color:var(--rp-sub);font-weight:600;margin-bottom:4px;}
.rp-mono{font-family:var(--rp-mono);color:var(--rp-sub);}

/* 结论：风险色只用于分档，类别概率保持中性 */
.rp-report{border:1px solid var(--rp-rule);background:var(--rp-surface);border-radius:6px;overflow:hidden;}
.rp-decision{display:grid;grid-template-columns:minmax(0,1fr) 168px;gap:24px;padding:22px 24px 20px;
  border-top:5px solid var(--tier-color);background:var(--tier-bg);}
.rp-report.low{--tier-color:var(--rp-low);--tier-bg:var(--rp-low-bg);}
.rp-report.mid{--tier-color:var(--rp-mid);--tier-bg:var(--rp-mid-bg);}
.rp-report.high{--tier-color:var(--rp-high);--tier-bg:var(--rp-high-bg);}
.rp-label{display:block;font-size:11px;color:var(--rp-sub);font-weight:600;letter-spacing:.05em;margin-bottom:8px;}
.rp-tierline{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap;}
.rp-tier{font-family:var(--rp-serif);font-size:34px;line-height:1.2;color:var(--tier-color);font-weight:700;}
.rp-tierline>span{font-family:var(--rp-mono);font-size:11px;color:var(--rp-sub);}
.rp-action{font-size:15px;line-height:1.75;color:var(--rp-ink);font-weight:600;margin:12px 0 0;max-width:50ch;}
.rp-flag{font-size:12.5px;line-height:1.7;color:var(--rp-ink);margin:10px 0 0;max-width:56ch;
  padding:8px 11px;background:rgba(255,255,255,.55);border-left:3px solid var(--tier-color);}
.rp-flag b{color:var(--tier-color);font-weight:600;}
.rp-pred{padding-left:22px;border-left:1px solid var(--rp-rule);display:flex;flex-direction:column;align-items:flex-start;}
.rp-class{font-family:var(--rp-mono);font-size:60px;line-height:1;color:var(--rp-ink);font-weight:600;letter-spacing:-.06em;}
.rp-class-cn{font-size:11.5px;line-height:1.55;color:var(--rp-sub);margin-top:7px;}
.rp-p{font-size:11px;color:var(--rp-faint);margin-top:auto;padding-top:10px;}
.rp-p b{font-family:var(--rp-mono);font-size:15px;color:var(--rp-ink);}
.rp-evidence{padding:18px 24px 16px;}
.rp-section-head{display:flex;justify-content:space-between;gap:16px;align-items:baseline;margin-bottom:15px;}
.rp-section-head h3{font-family:var(--rp-serif);font-size:17px;color:var(--rp-ink);margin:0;font-weight:600;}
.rp-section-head>span{font-size:11px;color:var(--rp-faint);}
.rp-evidence-grid{display:grid;grid-template-columns:minmax(0,1.45fr) minmax(170px,1fr);gap:24px;}
.rp-prow{display:grid;grid-template-columns:22px minmax(50px,1fr) 56px;align-items:center;gap:9px;
  font-size:12px;color:var(--rp-sub);margin-bottom:9px;}
.rp-prow .k{font-family:var(--rp-mono);font-weight:600;color:var(--rp-faint);}
.rp-prow.on .k{color:var(--rp-accent);}
.rp-prow .track{height:7px;background:var(--rp-rule-soft);overflow:hidden;}
.rp-prow .fill{display:block;height:7px;background:#B9C9C4;}
.rp-prow.on .fill{background:var(--rp-accent);}
.rp-prow .v{font-family:var(--rp-mono);text-align:right;font-size:11.5px;color:var(--rp-sub);font-variant-numeric:tabular-nums;}
.rp-prow.on .v{color:var(--rp-ink);font-weight:600;}
.rp-keyfacts{margin:0;padding-left:20px;border-left:1px solid var(--rp-rule-soft);display:grid;gap:9px;}
.rp-keyfacts dt{font-size:10.5px;color:var(--rp-faint);margin-bottom:2px;}
.rp-keyfacts dd{margin:0;font-family:var(--rp-mono);font-size:14px;color:var(--rp-ink);font-weight:600;}
.rp-match{color:var(--rp-low)!important;}.rp-mismatch{color:var(--rp-high)!important;}.rp-na{color:var(--rp-faint)!important;}
.rp-cam-brief{margin-top:12px;padding-top:11px;border-top:1px solid var(--rp-rule-soft);
  font-size:11.5px;line-height:1.7;color:var(--rp-sub);}
.rp-cam-brief>span{color:var(--rp-accent);font-weight:600;margin-right:6px;}
.rp-cam-brief b{font-family:var(--rp-mono);color:var(--rp-ink);}
.rp-details{border-top:1px solid var(--rp-rule-soft);padding:0 24px;}
.rp-details summary{cursor:pointer;padding:11px 0;font-size:12px;color:var(--rp-sub);font-weight:600;}
.rp-details[open] summary{color:var(--rp-accent);}
.rp-facts{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px 22px;margin:0;padding:2px 0 15px;}
.rp-fact{min-width:0;}.rp-fact.wide{grid-column:1/-1;}
.rp-fact dt{font-size:10.5px;color:var(--rp-faint);margin:0 0 3px;}
.rp-fact dd{margin:0;font-size:11.5px;line-height:1.7;color:var(--rp-sub);overflow-wrap:anywhere;}
.rp-method{font-size:11.5px;line-height:1.8;color:var(--rp-sub);padding:0 0 15px;max-width:90ch;}
.rp-foot{padding:10px 24px 12px;font-size:11px;color:var(--rp-faint);line-height:1.65;
  border-top:1px solid var(--rp-rule-soft);background:var(--rp-surface);}
.rp-foot b{color:var(--rp-high);}

/* 空状态用心电图纸语言提示操作，而不是空白卡片 */
.rp-empty{min-height:342px;padding:28px;position:relative;overflow:hidden;}
.rp-empty:after{content:"";position:absolute;inset:0;pointer-events:none;opacity:.42;
  background-image:linear-gradient(var(--rp-rule-soft) 1px,transparent 1px),linear-gradient(90deg,var(--rp-rule-soft) 1px,transparent 1px);
  background-size:22px 22px;mask-image:linear-gradient(to bottom,transparent,black);}
.rp-empty>*{position:relative;z-index:1;}
.rp-empty h3{font-family:var(--rp-serif);font-size:24px;margin:0 0 8px;font-weight:600;color:var(--rp-ink);}
.rp-empty p{margin:0;color:var(--rp-sub);font-size:13px;line-height:1.75;max-width:54ch;}
.rp-empty-trace{display:block;width:100%;height:76px;margin:18px 0 8px;color:var(--rp-accent);}
.rp-steps{margin:12px 0 0;padding:0;list-style:none;display:grid;grid-template-columns:repeat(3,1fr);gap:16px;}
.rp-steps li{font-size:11.5px;color:var(--rp-sub);line-height:1.7;border-top:2px solid var(--rp-rule);padding-top:9px;}
.rp-steps b{display:block;color:var(--rp-ink);font-weight:600;margin-bottom:3px;}

/* 图、表与正文 */
.rp-fig{margin-top:16px!important;border:1px solid var(--rp-rule)!important;border-radius:6px!important;
  overflow:hidden!important;background:var(--rp-surface)!important;}
.rp-fig .wrap{border:none!important;background:var(--rp-surface)!important;}
.rp-table{overflow-x:auto;width:100%!important;max-width:100%!important;min-width:0!important;
  border:1px solid var(--rp-rule);border-radius:6px;}
.rp-mtable{width:100%;border-collapse:collapse;font-size:12.5px;background:var(--rp-surface);}
.rp-mtable th{background:var(--rp-soft);color:var(--rp-accent);font-weight:600;font-size:11.5px;
  text-align:left;padding:10px 12px;border-bottom:1px solid var(--rp-rule);white-space:nowrap!important;}
.rp-mtable th.n,.rp-mtable td.n{text-align:right;font-family:var(--rp-mono);font-variant-numeric:tabular-nums;white-space:nowrap!important;}
.rp-mtable td{padding:12px;border-bottom:1px solid var(--rp-rule-soft);color:var(--rp-sub);vertical-align:top;line-height:1.45;}
.rp-mtable tr.main td{background:var(--rp-low-bg);}
.rp-mtable td.model{font-family:var(--rp-sans);color:var(--rp-ink);font-weight:600;font-size:13px;white-space:nowrap!important;}
.rp-mtable td.model span{display:block;font-weight:400;font-size:11px;color:var(--rp-faint);margin-top:3px;}
.rp-mtable td.n span{display:block;font-size:10.5px;color:var(--rp-faint);font-family:var(--rp-mono);}
.rp-mtable tr.main td.model{color:var(--rp-accent);}.rp-mtable td.n b{color:var(--rp-ink);}
/* 正文与卡片、表格同宽：整页右边缘一条线，不做居中窄栏 */
.rp-text{max-width:100%!important;margin-left:0!important;margin-right:0!important;padding:0!important;}
.rp-text .prose,.rp-text .prose>*{max-width:100%!important;}
.prose h2{font-family:var(--rp-serif);font-size:22px;font-weight:600;margin:38px 0 14px;
  padding-bottom:9px;border-bottom:1px solid var(--rp-rule);color:var(--rp-ink);line-height:1.45;}
.prose h3{font-family:var(--rp-serif);font-size:17px;font-weight:600;margin:28px 0 10px;color:var(--rp-ink);line-height:1.5;}
.prose h4{font-family:var(--rp-sans);font-size:12.5px;font-weight:600;letter-spacing:.04em;line-height:1.5;
  color:var(--rp-accent);margin:24px 0 9px;padding-left:9px;border-left:2px solid var(--rp-accent);}
.prose p{font-size:14px;line-height:1.9;color:var(--rp-sub);margin:0 0 15px;text-wrap:pretty;}
.prose li{font-size:14px;line-height:1.85;color:var(--rp-sub);margin:7px 0;text-wrap:pretty;}
.prose ol,.prose ul{padding-left:1.7em;margin:10px 0 16px;}
.prose ol li,.prose ul li{list-style-position:outside;padding-left:.15em;}
.prose strong{color:var(--rp-ink);font-weight:600;}
.prose blockquote{border-left:2px solid var(--rp-accent);margin:14px 0;padding:10px 16px;
  background:var(--rp-soft);color:var(--rp-ink);}
.prose blockquote p{font-size:12.5px;line-height:1.8;margin:0 0 6px;}
.prose blockquote p:last-child{margin-bottom:0;}
.prose code{font-family:var(--rp-mono);font-size:12px;background:var(--rp-soft);padding:1px 5px;border-radius:2px;color:var(--rp-ink);}
.prose hr{border:none;border-top:1px solid var(--rp-rule);margin:24px 0;}
.rp-footer{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:24px;border-top:1px solid var(--rp-rule);
  margin-top:26px;padding:15px 0 0;font-size:11px;color:var(--rp-faint);line-height:1.7;}
.rp-footer b{color:var(--rp-sub);font-weight:600;}

/* 对比页：先给协议差异，再放图、表与解释 */
.rp-page-head{padding:4px 0 2px;}
.rp-page-head h2{font-family:var(--rp-serif);font-size:28px;font-weight:600;line-height:1.35;
  margin:0 0 7px;color:var(--rp-ink);}
.rp-page-head p{font-size:13px;line-height:1.75;color:var(--rp-sub);margin:0;max-width:72ch;}
.rp-statgrid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1px;background:var(--rp-rule);
  border:1px solid var(--rp-rule);margin:18px 0;}
.rp-stat{background:var(--rp-surface);padding:15px 18px;min-width:0;}
.rp-stat span{display:block;font-size:11px;color:var(--rp-faint);line-height:1.6;}
.rp-stat strong{display:block;font-family:var(--rp-mono);font-size:25px;letter-spacing:-.035em;
  line-height:1.35;color:var(--rp-ink);margin:3px 0 2px;font-weight:600;}
.rp-stat small{display:block;font-size:10.5px;line-height:1.6;color:var(--rp-faint);}
.rp-stat.strict strong{color:var(--rp-low);}
.rp-stat.random strong{color:var(--rp-faint);}
.rp-stat.delta strong{color:var(--rp-high);}
.rp-callout{border-left:3px solid var(--rp-high);background:var(--rp-high-bg);padding:12px 16px;
  margin:0 0 20px;font-size:12px;line-height:1.75;color:var(--rp-sub);}
.rp-callout b{color:var(--rp-high);}
.rp-table-caption{font-size:11.5px;color:var(--rp-faint);margin:10px 0 22px;line-height:1.7;}
.rp-caption,.rp-caption .html-container{padding:0!important;}

/* 说明页：先是一条口径速查带，再进入长文 */
.rp-doc-rail{display:grid;grid-template-columns:210px minmax(0,1fr);gap:26px;align-items:start;
  padding:17px 20px;border:1px solid var(--rp-rule);border-top:3px solid var(--rp-accent);
  background:var(--rp-surface);border-radius:6px;margin:0 0 24px;}
.rp-doc-rail h3{font-family:var(--rp-serif);font-size:17px;color:var(--rp-ink);margin:0 0 6px;font-weight:600;}
.rp-rail-facts{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:0;margin:0;}
.rp-rail-facts div{padding:1px 14px;border-left:1px solid var(--rp-rule-soft);min-width:0;}
.rp-rail-facts div:first-child{border-left:0;padding-left:0;}
.rp-rail-facts dt{font-size:11px;color:var(--rp-faint);margin-bottom:5px;line-height:1.5;}
.rp-rail-facts dd{margin:0;font-family:var(--rp-mono);font-size:12.5px;line-height:1.6;color:var(--rp-ink);font-weight:600;}
.rp-rail-note{font-size:10.5px;line-height:1.7;color:var(--rp-faint);margin:0;}
.rp-about-body .prose{max-width:100%!important;}
.rp-about-body .prose h2:first-child{margin-top:0;}

@media (max-width:900px){
  .rp-text{max-width:100%!important;}
  .prose p{font-size:13.5px;line-height:1.85;}
  .prose li{font-size:13.5px;line-height:1.8;}
  .rp-statgrid{grid-template-columns:1fr;}
  .rp-doc-rail{grid-template-columns:1fr;gap:14px;}
  .rp-rail-facts{grid-template-columns:repeat(2,minmax(0,1fr));gap:14px 0;}
  .rp-rail-facts div:nth-child(odd){border-left:0;padding-left:0;}
  .rp-page-head h2{font-size:24px;}
  .gradio-container{padding:0 16px 26px!important;}
  .rp-head{grid-template-columns:1fr;gap:16px;padding-top:22px;}
  .rp-head h1{font-size:27px;}.rp-head-auc{border-left:0;border-top:1px solid var(--rp-rule);padding:12px 0 0;min-width:0;}
  .rp-head-auc strong{font-size:22px;}.rp-layout{flex-direction:column!important;}
  .rp-layout>div{width:100%!important;min-width:0!important;}
  .rp-decision{grid-template-columns:minmax(0,1fr) 130px;padding:19px;gap:16px;}
  .rp-class{font-size:50px;}.rp-pred{padding-left:16px;}
  .rp-evidence-grid{grid-template-columns:1fr;gap:14px;}.rp-keyfacts{border-left:0;border-top:1px solid var(--rp-rule-soft);
    padding:12px 0 0;grid-template-columns:repeat(2,minmax(0,1fr));}
  .rp-footer{grid-template-columns:1fr;gap:9px;}
  .rp-mtable th:nth-child(6),.rp-mtable td:nth-child(6),
  .rp-mtable th:nth-child(7),.rp-mtable td:nth-child(7){display:none;}
}
@media (max-width:520px){
  .rp-decision{grid-template-columns:1fr;}.rp-pred{border-left:0;border-top:1px solid var(--rp-rule);padding:14px 0 0;
    display:grid;grid-template-columns:auto 1fr;column-gap:14px;}.rp-pred .rp-label{grid-column:1/-1;}
  .rp-class{grid-row:2/4;}.rp-p{margin-top:4px;padding-top:0;}.rp-evidence,.rp-decision{padding-left:17px;padding-right:17px;}
  .rp-keyfacts{grid-template-columns:1fr;}.rp-facts{grid-template-columns:1fr;}.rp-fact.wide{grid-column:auto;}
  .rp-steps{grid-template-columns:1fr;gap:9px;}.rp-disclaim{display:block;}.rp-disclaim b{display:block;margin-bottom:3px;}
}
@media (prefers-reduced-motion:reduce){*,*:before,*:after{scroll-behavior:auto!important;transition:none!important;animation:none!important;}}
"""


def _head_html() -> str:
    """页首指标现读 CSV：多种子均值用于对外口径，单次权重指标不混用。"""
    prof = pd.read_csv(PROFILE_CSV).iloc[0]
    rel = pd.read_csv(RELIABILITY_CSV)
    pw = rel[rel["split"] == "patient_wise"]["auc"]
    return f"""
<div class="rp-head">
  <div>
    <div class="rp-kicker">MIT-BIH / AAMI EC57 / 1D-CNN</div>
    <h1>心电心拍辅助判读</h1>
    <p>从一段单导联心拍出发，先看低、中、高三档转诊建议，再核对五类校准概率与 Grad-CAM 波形定位。
      启动只加载本地权重与结果表，不重新训练。</p>
  </div>
  <div class="rp-head-auc">
    <span>patient-wise · {len(pw)} 种子宏平均 AUC</span>
    <strong>{pw.mean():.4f} ± {pw.std(ddof=1):.4f}</strong>
    <small>患者独立测试；不用随机划分的虚高结果</small>
  </div>
</div>
<div class="rp-chips">
  <span class="rp-chip">{int(prof['params']):,} 参数</span>
  <span class="rp-chip">{float(prof['model_file_mb']):.2f} MB</span>
  <span class="rp-chip">CPU {float(prof['latency_ms']):.2f} ms / 拍</span>
  <span class="rp-chip">{WIN_LEN} 点 / {FS} Hz / 单导联</span>
  <span class="rp-chip">测试侧 {int(prof['latency_n']):,} 拍</span>
</div>
"""


def _missing_block(what: str, exc: BaseException) -> str:
    """构建期兜底：某个区块的结果表缺失/列名不符时，只降级这一块，不让整站起不来。"""
    return (f'<div class="rp-report"><div class="rp-empty"><h3>{what}暂不可用</h3>'
            f'<p>渲染失败：<code>{type(exc).__name__}: {exc}</code><br>'
            f'请确认 <code>results/</code> 下的 CSV 齐全、且与当前 app.py 版本匹配。</p></div></div>')


_HEAD_FALLBACK = """
<div class="rp-head">
  <div>
    <div class="rp-kicker">MIT-BIH / AAMI EC57 / 1D-CNN</div>
    <h1>心电心拍辅助判读</h1>
    <p>从一段单导联心拍出发，先看低、中、高三档转诊建议，再核对五类校准概率与 Grad-CAM 波形定位。
      启动只加载本地权重与结果表，不重新训练。</p>
  </div>
  <div class="rp-head-auc">
    <span>patient-wise · 多种子宏平均 AUC</span>
    <strong>未加载</strong>
    <small>results/ 下的指标表缺失，页首数字暂不显示</small>
  </div>
</div>
"""

try:
    HEAD_HTML = _head_html()
except Exception as _head_exc:      # 缺 results/ 时页首只丢数字，标签页仍可打开
    HEAD_HTML = _HEAD_FALLBACK
    print(f"[警告] 页首指标未渲染：{type(_head_exc).__name__}: {_head_exc}")

DISCLAIM_HTML = (
    '<div class="rp-disclaim"><b>本系统为辅助参考，不替代医生诊断。</b>'
    "输出仅为算法提示，最终判读与处置须由具备资质的医师结合症状、病史与其他检查决定；"
    "请勿用于自行诊断或自行用药。</div>"
)

EMPTY_REPORT = f"""
<div class="rp-report">
  <div class="rp-empty">
    <h3>先选一拍，再看结论</h3>
    <p>结果会先回答“是否需要转诊”，再展示类别概率和波形注意力。示例来自 patient-wise 测试侧，可对照真实标注。</p>
    <svg class="rp-empty-trace" viewBox="0 0 720 76" preserveAspectRatio="none" aria-hidden="true">
      <path d="M0 43 L105 43 L122 38 L137 43 L205 43 L220 49 L238 42 L257 43 L273 34 L286 43 L306 43 L318 12 L331 68 L345 5 L358 44 L389 44 L410 52 L435 43 L520 43 L538 38 L552 43 L720 43"
        fill="none" stroke="currentColor" stroke-width="2" vector-effect="non-scaling-stroke"/>
    </svg>
    <ol class="rp-steps">
      <li><b>选择输入</b>{len(SAMPLES)} 条带标注示例，或上传 .npy / .csv / .txt 波形</li>
      <li><b>开始判读</b>生成五类概率与风险分数 s = 1 − P(N)</li>
      <li><b>核对证据</b>先读转诊建议，再检查热图是否落在 QRS 区</li>
    </ol>
  </div>
</div>
"""

def pending_report(mode: str, sample_choice: str = "") -> tuple:
    """输入变了就把旧结论撤下：避免右侧概率还停在上一条，与左侧选择对不上。"""
    if mode == "上传波形":
        head = "已切换到「上传波形」"
        body = (f"选择单拍波形（须正好 {WIN_LEN} 点、以 R 峰为中心）后，"
                "点「开始判读」。")
    else:
        row = SAMPLES[SAMPLES["choice"] == sample_choice] if not SAMPLES.empty else SAMPLES
        if len(row):
            r = row.iloc[0]
            head = f"已选择 {r['sample_id']}"
            body = (f"真实标注 {r['aami_label']} · 患者 {int(r['patient_id'])}。"
                    "点「开始判读」生成五类概率与该拍的转诊档位。")
        else:
            head, body = "已切换示例", "点「开始判读」生成结论。"
    return (f'<div class="rp-report"><div class="rp-empty"><h3>{head}</h3>'
            f'<p>{body}</p></div></div>'), gr.update(visible=False)


FOOTER_HTML = """
<div class="rp-footer">
  <div><b>数据</b><br>MIT-BIH Arrhythmia Database v1.0.0 · PhysioNet · ODC-By 1.0</div>
  <div><b>代码</b><br>MIT License · github.com/EG126/ecg-beat-triage</div>
  <div><b>阈值与文案</b><br>results/triage_rules.csv（由 src/trust_design.py 生成）</div>
</div>
"""



def _compare_lead_html() -> str:
    """对比页首屏：只展示协议差异本身，所有数字现读 reliability_comparison.csv。"""
    rc = pd.read_csv(RELIABILITY_CSV)
    pw = rc[rc["split"] == "patient_wise"]["auc"]
    rd = rc[rc["split"] == "random"]["auc"]
    delta = rd.mean() - pw.mean()
    return f"""
<div class="rp-page-head">
  <h2>同一模型，两套划分，差出一截</h2>
  <p>只改变划分单元：一边按患者隔离，一边随机切心拍。模型配方、输入与训练轮数不变，
    用来量化“同一患者的心拍同时出现在训练与测试侧”会把 AUC 抬高多少。</p>
</div>
<div class="rp-statgrid">
  <div class="rp-stat strict"><span>patient-wise · {len(pw)} 种子</span>
    <strong>{pw.mean():.4f} ± {pw.std(ddof=1):.4f}</strong><small>患者不重叠，作为对外口径</small></div>
  <div class="rp-stat random"><span>random · {len(rd)} 种子</span>
    <strong>{rd.mean():.4f} ± {rd.std(ddof=1):.4f}</strong><small>心拍随机切分，患者跨侧出现</small></div>
  <div class="rp-stat delta"><span>随机划分虚高</span>
    <strong>+{delta:.4f}</strong><small>同一配方下的 AUC 均值差</small></div>
</div>
<div class="rp-callout"><b>读法：</b>不要把随机划分的 AUC 当成模型泛化能力。患者级划分才是部署时的真实条件；
  两套结果并列，是为了说明评估协议本身能制造多大的乐观偏差。</div>
"""


def _about_rail_html() -> str:
    """说明页侧栏：把最容易被误读的口径与样本量先摆在旁边。"""
    prof = pd.read_csv(PROFILE_CSV).iloc[0]
    cal = pd.read_csv(CALIB_CSV)
    cb = cal[(cal["split"] == "test") & (cal["stage"] == "before")].iloc[0]
    ca = cal[(cal["split"] == "test") & (cal["stage"] == "after_ece")].iloc[0]
    rc = pd.read_csv(RELIABILITY_CSV)
    pw = rc[rc["split"] == "patient_wise"]["auc"]
    seed = int(rc[(rc["split"] == "patient_wise") &
                  np.isclose(rc["auc"], float(pd.read_csv(MAIN_CSV).iloc[0]["auc"]))]["seed"].iloc[0])
    t_lo, t_hi = ASSETS.get("t_lo"), ASSETS.get("t_hi")
    thr = f"{t_lo:.2f} / {t_hi:.2f}" if t_lo is not None and t_hi is not None else "未加载"
    return f"""
<div class="rp-doc-rail">
  <div class="rp-rail-head">
    <h3>评估口径速查</h3>
    <p class="rp-rail-note">AUC 只引用患者级 {len(pw)} 种子均值；seed {seed} 的单次结果仅用于说明本权重行为。</p>
  </div>
  <dl class="rp-rail-facts">
    <div><dt>对外 AUC · patient-wise</dt><dd>{pw.mean():.4f} ± {pw.std(ddof=1):.4f}</dd></div>
    <div><dt>测试侧样本</dt><dd>{int(prof['latency_n']):,} 拍</dd></div>
    <div><dt>三档阈值 t_lo / t_hi</dt><dd>{thr}</dd></div>
    <div><dt>测试集 ECE · 前 → 后</dt><dd>{float(cb['ece_15bin']):.3f} → {float(ca['ece_15bin']):.3f}</dd></div>
    <div><dt>当前权重</dt><dd>seed {seed} · CPU</dd></div>
  </dl>
</div>
"""


def build_ui() -> gr.Blocks:
    sample_choices = SAMPLES["choice"].tolist() if not SAMPLES.empty else ["（无示例，请运行 data/make_samples.py）"]
    default_choice = sample_choices[0]

    theme = gr.themes.Base(
        primary_hue=gr.themes.colors.teal,
        neutral_hue=gr.themes.colors.stone,
        radius_size=gr.themes.sizes.radius_none,
        font="Microsoft YaHei",
        font_mono="Consolas",
    )

    with gr.Blocks(title="心电心拍辅助判读", theme=theme, css=CUSTOM_CSS) as demo:
        gr.HTML(HEAD_HTML)
        gr.HTML(DISCLAIM_HTML)

        with gr.Tabs():
            # ---------------- 标签页 1 ----------------
            with gr.Tab("辅助判读"):
                with gr.Row(equal_height=False, elem_classes="rp-layout"):
                    with gr.Column(scale=4, min_width=290, elem_classes="rp-panel"):
                        gr.HTML('<div class="rp-panel-title">选择一段心拍</div>'
                                '<p class="rp-panel-sub">示例已按 R 峰对齐；上传波形需是以 R 峰为中心的'
                                f'单拍（正好 {WIN_LEN} 点，R 峰前 {WIN_PRE} 点、后 {WIN_POST} 点），'
                                '不做 R 峰检测与重采样，点数不符直接拒收。</p>')
                        mode = gr.Radio(["示例心跳", "上传波形"], value="示例心跳",
                                        label="输入方式", info="示例取自 MIT-BIH patient-wise 测试侧")
                        sample = gr.Dropdown(choices=sample_choices, value=default_choice,
                                             label="选择示例心跳", visible=True)
                        upload = gr.File(label=f"上传波形（.npy / .csv / .txt；须正好 {WIN_LEN} 点 @360 Hz）",
                                         file_types=[".npy", ".csv", ".txt"], visible=False)
                        with gr.Row():
                            btn = gr.Button("开始判读", variant="primary", elem_classes="rp-btn")
                            btn_rand = gr.Button("随机换一条", elem_classes="rp-btn2")
                        gr.HTML('<div class="rp-meta">' + _PERF_HTML() + "</div>")
                    with gr.Column(scale=6, min_width=380, elem_classes="rp-out"):
                        report = gr.HTML(EMPTY_REPORT)

                plot = gr.Plot(show_label=False, visible=False, elem_classes="rp-fig",
                               label="波形与 Grad-CAM 热图")

                def _toggle(m, ch):
                    return (gr.update(visible=(m == "示例心跳")),
                            gr.update(visible=(m == "上传波形")),
                            *pending_report(m, ch))

                # 判读只由按钮显式触发：换样本/切模式/换文件都先撤下旧结论
                mode.change(_toggle, inputs=[mode, sample],
                            outputs=[sample, upload, report, plot])
                btn.click(analyze, inputs=[mode, sample, upload],
                          outputs=[report, plot], api_name="analyze")
                sample.change(pending_report, inputs=[mode, sample],
                              outputs=[report, plot])
                upload.change(pending_report, inputs=[mode, sample],
                              outputs=[report, plot])

                def _rand():
                    if SAMPLES.empty:
                        return gr.update()
                    import random as _r
                    return gr.update(value=_r.choice(SAMPLES["choice"].tolist()))

                btn_rand.click(_rand, outputs=sample)

            # ---------------- 标签页 2 ----------------
            with gr.Tab("双模对比"):
                # 结果表缺失时只把这一页降级成说明，不让整站启动失败
                try:
                    note, table, _ = build_compare()
                    _rc = pd.read_csv(RELIABILITY_CSV)
                    _n_pw = int((_rc["split"] == "patient_wise").sum())
                    _n_rd = int((_rc["split"] == "random").sum())
                    _lead = _compare_lead_html()
                    _caption = (f'<p class="rp-table-caption">柱高为多种子均值，误差棒为种子间标准差；'
                                f'patient-wise n={_n_pw}，random n={_n_rd}。'
                                f'完整检验见 <code>results/reliability_test.txt</code>。</p>')
                except Exception as _exc:
                    note = f"_对比页数字未加载：`{type(_exc).__name__}: {_exc}`_"
                    table, _lead, _caption = _missing_block("双模对比", _exc), "", ""
                if _lead:
                    gr.HTML(_lead, elem_classes="rp-compare-lead")
                _cmp_fig = BASE / "figures" / "compare.png"
                if _cmp_fig.exists():
                    gr.Image(value=str(_cmp_fig), show_label=False, show_download_button=False,
                             height=430, elem_classes="rp-fig")
                if _caption:
                    gr.HTML(_caption, elem_classes="rp-caption")
                gr.Markdown("### 主模型与降级方案\n\n"
                            "下表用于部署选型；AUC 主行引用患者级多种子均值，基线为单次实测。",
                            elem_classes="rp-text")
                gr.HTML(table, elem_classes="rp-table")
                gr.Markdown(note, elem_classes="rp-text")

            # ---------------- 标签页 3 ----------------
            with gr.Tab("关于与局限"):
                try:
                    _rail = _about_rail_html()
                except Exception as _exc:
                    _rail = ""
                    print(f"[警告] 侧栏口径速查未渲染：{type(_exc).__name__}: {_exc}")
                if _rail:
                    gr.HTML(_rail, elem_classes="rp-about-rail")
                try:
                    _about = build_about()
                except Exception as _exc:
                    _about = ""
                    gr.HTML(_missing_block("关于与局限", _exc), elem_classes="rp-about-rail")
                gr.Markdown(_about, elem_classes="rp-text rp-about-body")

        gr.HTML(FOOTER_HTML)
    return demo


def _PERF_HTML() -> str:
    """左栏底部的性能脚注（数字现读 results/，不写死）。"""
    if not ASSETS["ok"]:
        why = {"ckpt": "模型权重", "rules": "转诊规则表",
               "calib": "校准参数"}.get(ASSETS.get("missing"), "运行所需文件")
        return (f'<span class="rp-meta-h">{why}未加载</span>'
                '「开始判读」与热图暂不可用；覆盖率与档内数字无法读取，'
                '缺失原因见右侧结果卡。')
    try:
        m = pd.read_csv(MAIN_CSV).iloc[0]
        rl = RULES.set_index("tier")
        low, mid, high = rl.loc["低风险"], rl.loc["中风险"], rl.loc["高风险"]
        rel = pd.read_csv(RELIABILITY_CSV)
        pw = rel[rel["split"] == "patient_wise"]["auc"]
        return (
            f'<span class="rp-meta-h">patient-wise · {len(pw)} 种子</span>'
            f'<span class="rp-mono">AUC {pw.mean():.4f} ± {pw.std(ddof=1):.4f}</span><br>'
            f'本权重 seed {int(rel[(rel["split"] == "patient_wise") & (rel["auc"] == float(m["auc"]))]["seed"].iloc[0])}'
            f'：ACC {float(m["acc"]):.3f}，Macro-F1 {float(m["f1_macro"]):.3f}<br>'
            f'覆盖率（低/中/高）{low["coverage"] * 100:.1f}% / {mid["coverage"] * 100:.1f}% / '
            f'{high["coverage"] * 100:.1f}%<br>'
            f'低风险档放行全部异常的 {low["abn_share_of_all"] * 100:.1f}%，'
            f'高风险档误转诊 {high["false_referral_in_tier"] * 100:.1f}%。'
        )
    except FileNotFoundError as exc:
        name = Path(exc.filename).name if exc.filename else "results/ 下的 CSV"
        return (f'<span class="rp-meta-h">结果表缺失</span>'
                f'找不到 <span class="rp-mono">{name}</span>；按 README 重新生成 results/ 后重启。')
    except Exception as exc:
        return (f'<span class="rp-meta-h">结果表读取失败</span>'
                f'<span class="rp-mono">{type(exc).__name__}: {exc}</span>')


def _in_container() -> bool:
    """判断是否跑在容器里（HF Space、魔搭创空间都是容器，本地不是）。"""
    try:
        if Path("/.dockerenv").exists():          # Docker / containerd 都会建这个文件
            return True
        cgroup = Path("/proc/1/cgroup")
        if cgroup.exists():
            text = cgroup.read_text(errors="ignore")
            return any(k in text for k in ("docker", "containerd", "kubepods", "lxc"))
    except Exception:
        pass
    return False


def _default_host() -> str:
    """本地只听回环；云平台（HF Space / 魔搭创空间）必须听 0.0.0.0 才能被代理转发。

    平台注入的环境变量各不相同（HF 是 SPACE_ID），所以除环境变量外再用"是否在容器内"
    做兜底：容器里一律 0.0.0.0，避免绑在 127.0.0.1 导致外部 502。
    """
    env = os.environ.get("GRADIO_SERVER_NAME")
    if env:
        return env
    for key in ("SPACE_ID", "MODELSCOPE_STUDIO_ID", "MODELSCOPE_ENV", "PORT"):
        if os.environ.get(key):
            return "0.0.0.0"
    return "0.0.0.0" if _in_container() else "127.0.0.1"


def _default_port() -> int:
    for key in ("GRADIO_SERVER_PORT", "PORT"):
        val = os.environ.get(key, "")
        if val.isdigit():
            return int(val)
    return 7860


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=_default_port())
    ap.add_argument("--host", default=_default_host())
    ap.add_argument("--share", action="store_true", help="生成 gradio 公网临时链接")
    args = ap.parse_args()

    if not ASSETS["ok"]:
        print("[警告] " + ASSETS["reason"].replace("`", ""))
        print("[提示] 界面仍会启动，但「辅助判读」标签页会显示缺失说明。")

    demo = build_ui()
    print(f"[启动] http://{args.host}:{args.port}")
    demo.launch(server_name=args.host, server_port=args.port, share=args.share,
                show_error=True, inbrowser=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
