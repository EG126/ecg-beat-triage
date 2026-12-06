#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""从 data/processed 抽取少量"示例心跳"，供界面演示与仓库示例数据使用。

为什么单独抽一份：
    完整数据集是 109,452 个 npy（约 100 MB），不适合进 Git；
    仓库里只保留每个 AAMI 类别若干条代表心拍（约 1 KB/条），
    既能让人 clone 后立刻点开界面看效果，也不至于把仓库撑大。

选取规则（可复现，种子固定）：
    - 只在 patient-wise 的 **测试** 侧抽（训练侧样本不进入演示，避免"演示用的正是模型背过的样本"）；
    - 每类优先取"模型判对且置信度接近该类中位数"的心拍（用 results/test_logits.npy），
      没有 logits 时退化为按行序等间隔抽样；
    - 每类默认 3 条，尽量来自不同患者，让示例覆盖多种形态。

用法：
    python data/make_samples.py                # 默认每类 3 条 → data/sample/
    python data/make_samples.py --per-class 5
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ["N", "S", "V", "F", "Q"]
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "sample"


def pick_indices(df: pd.DataFrame, logits_path: Path, per_class: int, seed: int) -> list[int]:
    """返回选中的 metadata 行号（reset_index 后的位置，与 test_logits 行序一致）。"""
    te_mask = (df["split_patient"] == "test").to_numpy()
    te_idx = np.flatnonzero(te_mask)              # 测试侧在 df 中的行号
    labels = df.loc[te_mask, "aami_label"].to_numpy()

    probs = None
    if logits_path.exists():
        arr = np.load(logits_path, allow_pickle=True).item()
        if len(arr["labels"]) == len(labels):
            probs = arr["probs"]

    rng = np.random.RandomState(seed)
    chosen: list[int] = []
    for c in CLASSES:
        pos = np.flatnonzero(labels == c)         # 测试侧内部位置
        if len(pos) == 0:
            continue
        if probs is not None:
            ci = CLASSES.index(c)
            conf = probs[pos, ci]
            # 判对且置信度最接近该类中位数 → "典型"样本，而不是极端高置信样本
            ok = probs[pos].argmax(1) == ci
            pool = pos[ok] if ok.any() else pos
            med = float(np.median(probs[pool, ci]))
            order = pool[np.argsort(np.abs(probs[pool, ci] - med))]
        else:
            order = pos[rng.permutation(len(pos))]
        picked, seen_pat = [], set()
        for p in order:                           # 先保证患者不重复
            pat = int(df.iloc[te_idx[p]]["patient_id"])
            if pat in seen_pat:
                continue
            picked.append(int(te_idx[p]))
            seen_pat.add(pat)
            if len(picked) >= per_class:
                break
        for p in order:                           # 患者不够时再补
            if len(picked) >= per_class:
                break
            if int(te_idx[p]) not in picked:
                picked.append(int(te_idx[p]))
        chosen.extend(picked[:per_class])
    return chosen


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="data/processed/metadata.csv")
    ap.add_argument("--logits", default="results/test_logits.npy")
    ap.add_argument("--per-class", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/sample")
    args = ap.parse_args()

    df = pd.read_csv(args.meta)
    df = df[df["aami_label"].isin(CLASSES)].reset_index(drop=True)
    rows = pick_indices(df, Path(args.logits), args.per_class, args.seed)

    out = Path(args.out)
    beats = out / "beats"
    if beats.exists():
        shutil.rmtree(beats)
    beats.mkdir(parents=True, exist_ok=True)

    recs = []
    for k, i in enumerate(rows, start=1):
        r = df.iloc[i]
        src = Path("data/processed") / str(r["waveform_path"])
        w = np.load(src).astype(np.float32)
        assert w.shape == (252,), w.shape
        name = f"sample_{k:02d}_{r['aami_label']}.npy"
        np.save(beats / name, w)
        recs.append({
            "sample_id": f"S{k:02d}",
            "file": f"beats/{name}",
            "aami_label": r["aami_label"],
            "beat_symbol": r["beat_symbol"],
            "patient_id": int(r["patient_id"]),
            "record_id": int(r["record_id"]),
            "beat_index": int(r["beat_index"]),
            "rr_prev": None if pd.isna(r["rr_prev"]) else round(float(r["rr_prev"]), 4),
            "rr_next": None if pd.isna(r["rr_next"]) else round(float(r["rr_next"]), 4),
            "note": "MIT-BIH 测试侧（patient-wise）代表心拍",
        })

    idx = pd.DataFrame(recs)
    idx.to_csv(out / "index.csv", index=False, encoding="utf-8")

    manifest = {
        "n_samples": len(recs),
        "per_class": args.per_class,
        "classes": CLASSES,
        "counts": idx["aami_label"].value_counts().to_dict(),
        "window": {"pre": 90, "post": 162, "length": 252, "fs": 360, "seconds": 0.7},
        "unit": "mV（已减基线前的原始物理量，界面对其做基线扣除）",
        "source": "MIT-BIH Arrhythmia Database 1.0.0（PhysioNet，ODC-By 1.0）",
        "selection": "patient-wise 测试侧，每类按置信度中位数附近选取，患者尽量不重复",
        "seed": args.seed,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    print(f"[完成] {len(recs)} 条示例 → {out}")
    print(idx.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
