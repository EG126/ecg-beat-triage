"""Prepare MIT-BIH Arrhythmia Database beats for training/evaluation.

流程
1. wfdb 读取 48 条记录的信号与 .atr 标注，取 R 峰位置与心跳符号；
2. 按 ANSI/AAMI EC57 的 N/S/V/F/Q 五类映射打标签，过滤非心跳符号；
3. 以 R 峰为参照截取固定长度窗口（PRE=90, POST=162，共 252 点 = 0.7 s @360 Hz），
   逐拍保存为 npy，文件名含 record_id 与心跳索引；
4. 构造两套划分：patient-wise（按 patient_id 分组，24/24 记录）与 random（按心跳随机，种子 42）；
5. 输出 data/processed/metadata.csv；
6. 打印类别分布、不平衡比、患者重叠、重复/空波形检查结果。

用法: python data/prepare_data.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

warnings.filterwarnings("ignore", category=DeprecationWarning)

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw" / "mitdb"
OUT = ROOT / "processed"
WAVE = OUT / "waveforms"

FS = 360          # Hz，MIT-BIH 采样率
PRE = 90          # R 峰前采样点数（0.25 s）
POST = 162        # R 峰后采样点数（0.45 s）
WIN = PRE + POST  # 252 点 = 0.7 s
SEED = 42

# ---------------------------------------------------------------------------
# AAMI EC57:2012 心跳符号 → 五类映射（依据 WFDB ecgmap.h / ecgcodes.h 与 AAMI 表）
#   N: N L R B e j n      S: A a J S      V: V E r      F: F      Q: / f Q ?
# ---------------------------------------------------------------------------
AAMI_MAP: dict[str, str] = {
    "N": "N", "L": "N", "R": "N", "B": "N", "e": "N", "j": "N", "n": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V", "r": "V",
    "F": "F",
    "/": "Q", "f": "Q", "Q": "Q", "?": "Q",
}
BEAT_SYMBOLS = set(AAMI_MAP)

# de Chazal et al. 2004 的 DS1/DS2 记录划分（44 条非起搏记录）
DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124,
       201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212,
       213, 214, 219, 221, 222, 228, 231, 232, 233, 234]
PACED = [102, 104, 107, 217]  # 含起搏心跳，AAMI 报告时通常排除

# 同一受试者的随访记录（PhysioNet 官方说明：201 与 202 同一受试者）
SAME_PATIENT = {201: "201", 202: "201"}


def patient_id(record_id: int) -> str:
    return SAME_PATIENT.get(record_id, str(record_id))


def build_splits() -> tuple[dict[int, str], dict[int, str]]:
    """patient-wise 24/24 划分 + 随机划分用的记录集合。

    以 AAMI(de Chazal) DS1/DS2 为基准，做最小修补：
      a) 202 与 201 同属一位受试者，DS1/DS2 却把它分到两侧 —— 把 202 并入 DS1（修患者泄漏）；
      b) 4 条起搏记录（102/104/107/217）AAMI 未纳入，按记录号升序补入记录数较少的一侧，凑成 24/24。
    """
    train = set(DS1) | {202}
    test = set(DS2) - {202}
    deficit = 24 - len(train)          # = 1
    for rec in sorted(PACED):
        if deficit > 0:
            train.add(rec)
            deficit -= 1
        else:
            test.add(rec)
    split = {r: "train" for r in train} | {r: "test" for r in test}
    return split, split


def pick_channel(rec: wfdb.Record) -> int:
    """优先取 MLII 导联；没有则用第 0 导联。"""
    names = [str(n).upper() for n in rec.sig_name]
    for i, n in enumerate(names):
        if "MLII" in n:
            return i
    return 0


def load_record(record_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    stem = str(RAW / f"{record_id}")
    rec = wfdb.rdrecord(stem, physical=True)
    ann = wfdb.rdann(stem, "atr")
    ch = pick_channel(rec)
    sig = np.asarray(rec.p_signal[:, ch], dtype=np.float32)
    return sig, ann.sample, ann.symbol, str(rec.sig_name[ch])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    WAVE.mkdir(parents=True, exist_ok=True)

    records = sorted(int(p.stem) for p in RAW.glob("*.hea"))
    if len(records) != 48:
        print(f"WARNING: found {len(records)} records, expected 48", file=sys.stderr)

    rec_split, _ = build_splits()
    rng = np.random.default_rng(SEED)

    rows: list[dict] = []
    dropped_nonbeat: Counter[str] = Counter()
    dropped_edge = 0
    symbol_counts: Counter[str] = Counter()
    empty_wave = 0
    wf_hash: dict[str, int] = defaultdict(int)   # 波形字节哈希 -> 出现次数

    for rid in records:
        sig, samples, symbols, lead = load_record(rid)
        n_sig = sig.size
        # 先筛出合法的五类心搏，并按出现顺序编号 beat_index
        beats: list[tuple[int, int, str]] = []   # (beat_index, r_peak, symbol)
        for samp, sym in zip(samples, symbols):
            symbol_counts[sym] += 1
            if sym not in BEAT_SYMBOLS:
                dropped_nonbeat[sym] += 1
                continue
            if samp - PRE < 0 or samp + POST >= n_sig:
                dropped_edge += 1
                continue
            beats.append((len(beats), int(samp), sym))

        rec_rows: list[dict] = []
        d = WAVE / str(rid)
        d.mkdir(parents=True, exist_ok=True)
        for k, (beat_idx, samp, sym) in enumerate(beats):
            seg = sig[samp - PRE: samp + POST]
            if seg.size != WIN:
                dropped_edge += 1
                continue
            if not np.any(seg):
                empty_wave += 1

            rel = Path("waveforms") / str(rid) / f"{rid}_beat{beat_idx:05d}.npy"
            np.save(OUT / rel, seg)
            wf_hash[hashlib.blake2b(seg.tobytes(), digest_size=8).hexdigest()] += 1

            rr_prev = (samp - beats[k - 1][1]) / FS if k > 0 else np.nan
            rr_next = (beats[k + 1][1] - samp) / FS if k < len(beats) - 1 else np.nan

            rec_rows.append({
                "record_id": rid,
                "beat_index": beat_idx,
                "r_peak_sample": samp,
                "patient_id": patient_id(rid),
                "beat_symbol": sym,
                "aami_label": AAMI_MAP[sym],
                "split_patient": rec_split[rid],
                "split_random": "train" if rng.random() < 0.5 else "test",
                "waveform_path": str(rel).replace("\\", "/"),
                "lead": lead,
                "fs": FS,
                "win_pre": PRE,
                "win_post": POST,
                "rr_prev": rr_prev,
                "rr_next": rr_next,
            })
        rows.extend(rec_rows)
        print(f"  {rid}: {len(rec_rows)} beats (lead={lead})")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "metadata.csv", index=False, encoding="utf-8")

    # ---------------- 统计与自检 ----------------
    counts = df["aami_label"].value_counts().reindex(["N", "S", "V", "F", "Q"]).fillna(0).astype(int)
    total = int(counts.sum())

    print("\n=== 样本规模 ===")
    print(f"records: {df.record_id.nunique()}, patients: {df.patient_id.nunique()}, beats: {total}")
    print(f"window: {WIN} samples ({WIN / FS:.3f} s), pre={PRE}, post={POST}")
    print("\n=== 五类样本数 ===")
    for k, v in counts.items():
        print(f"  {k}: {v:6d}  ({v / total * 100:5.2f}%)")
    print(f"  不平衡比 (N : S : V : F : Q) = "
          f"1 : {counts['S'] / max(counts['N'], 1):.4f} : {counts['V'] / max(counts['N'], 1):.4f} : "
          f"{counts['F'] / max(counts['N'], 1):.4f} : {counts['Q'] / max(counts['N'], 1):.4f}")
    print(f"  N 类占比 {counts['N'] / total * 100:.2f}%，最少类 Q 占比 {counts['Q'] / total * 100:.2f}%，"
          f"最高/最低类比 {counts.max() / max(counts[counts > 0].min(), 1):.1f} : 1")

    print("\n=== 过滤统计 ===")
    print(f"非心跳标注（含节律/噪声/伪差等）共 {sum(dropped_nonbeat.values())} 条，明细："
          f"{dict(sorted(dropped_nonbeat.items(), key=lambda kv: -kv[1]))}")
    print(f"窗口越界的 R 峰: {dropped_edge}")
    print(f"全零（空）波形: {empty_wave}")

    print("\n=== 划分检查 ===")
    for col in ("split_patient", "split_random"):
        tr = df[df[col] == "train"]
        te = df[df[col] == "test"]
        ptr, pte = set(tr.patient_id), set(te.patient_id)
        rtr, rte = set(tr.record_id), set(te.record_id)
        print(f"[{col}] train: {len(tr)} beats / {len(rtr)} records / {len(ptr)} patients | "
              f"test: {len(te)} beats / {len(rte)} records / {len(pte)} patients")
        print(f"  患者重叠: {len(ptr & pte)} 人 {sorted(ptr & pte)[:5]}{'...' if len(ptr & pte) > 5 else ''}"
              f" | 记录重叠: {len(rtr & rte)} 条 {sorted(rtr & rte)[:5]}")
        c = (pd.crosstab(df["aami_label"], df[col])
             .reindex(["N", "S", "V", "F", "Q"]).fillna(0).astype(int))
        print("  类别分布（行=类别，列=划分）:\n" + c.to_string())

    # 重复波形检测（提取时已对波形字节做哈希）
    dup_groups = {h: c for h, c in wf_hash.items() if c > 1}
    dup_beats = sum(dup_groups.values())
    print("\n=== 波形完整性 ===")
    print(f"唯一波形 {len(wf_hash)} / 总样本 {total}；重复波形组 {len(dup_groups)}，涉及样本 {dup_beats}"
          f"（含重复计数）")
    print(f"文件缺失: {sum(not (OUT / p).exists() for p in df.waveform_path)}")

    summary = {
        "records": int(df.record_id.nunique()),
        "patients": int(df.patient_id.nunique()),
        "beats": total,
        "window": {"pre": PRE, "post": POST, "length": WIN, "seconds": WIN / FS},
        "class_counts": {k: int(v) for k, v in counts.items()},
        "filtered_non_beat": sum(dropped_nonbeat.values()),
        "filtered_symbols": dict(dropped_nonbeat),
        "edge_dropped": dropped_edge,
        "empty_waveforms": empty_wave,
        "duplicate_waveform_groups": len(dup_groups),
        "duplicate_waveform_samples": dup_beats,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nmetadata -> {OUT / 'metadata.csv'}")


if __name__ == "__main__":
    main()
