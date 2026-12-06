# 数据目录说明

本目录**不包含完整数据集**。完整 MIT-BIH 数据约 94 MB（原始 WFDB）+ 约 100 MB（切好的 10.9 万个心拍 npy），
不适合进 Git；仓库只保留 14 条示例心拍，供界面演示与快速验证。

```
data/
├── README.md            # 本文件
├── download_mitdb.py    # 从 PhysioNet 官方归档站下载 48 条记录（16 线程 + 断点续传）
├── prepare_data.py      # 切心拍、打 AAMI 标签、生成两套划分 → data/processed/
├── make_samples.py      # 从测试侧抽 14 条示例心拍 → data/sample/
├── raw/                 # （不入库）mitdb 的 .hea/.dat/.atr，48 条记录 × 3 文件
├── processed/           # （不入库）metadata.csv + summary.json + waveforms/（109,452 个 npy）
└── sample/              # （入库）示例数据
    ├── index.csv        # 14 条示例的元信息（类别、患者、记录、RR）
    ├── manifest.json    # 规模、窗口、单位、来源、抽取规则
    └── beats/*.npy      # 单条波形，252 点 float32，单位 mV
```

---

## 1. 示例数据规模（`data/sample/`）

| 项目 | 值 |
| --- | --- |
| 条数 | 14 |
| 类别分布 | N 3、S 3、V 3、F 2、Q 3 |
| 每条形状 | `(252,)`，float32，单位 mV（原始物理量，未归一化） |
| 采样率 / 窗长 | 360 Hz；R 峰前 90 + 后 162 点 = 252 点 = 0.7 s |
| 来源划分 | patient-wise 的**测试侧**（模型训练时未见过这些患者） |
| 选取规则 | 每类取"判对且置信度接近该类中位数"的心拍，患者尽量不重复（`data/make_samples.py`，seed=42） |
| 体积 | 约 14 KB |

重新生成示例（需要先有 `data/processed/`）：

```bash
python data/make_samples.py --per-class 3
```

## 2. 完整数据如何重建

```bash
python data/download_mitdb.py     # 48 条记录 → data/raw/mitdb/（约 94 MB，本机实测 588 s）
python data/prepare_data.py       # → data/processed/metadata.csv + waveforms/（109,452 拍）
```

重建后的规模（`data/processed/summary.json` 实测）：

| 项目 | 值 |
| --- | --- |
| 记录 / 患者 / 心拍 | 48 / 47 / **109,452** |
| 类别计数 | N 90,594｜S 2,781｜V 7,235｜F 802｜Q 8,040 |
| 被过滤的非心搏标注 | 3,153 条（`+` 1,291、`~` 616、`!` 472、`"` 437、`x` 193、`|` 132、`[`/`]` 各 6） |
| 边界丢弃 | 42 拍（窗口越界） |
| patient-wise 划分 | 训练 55,323 拍 / 23 位患者；测试 54,129 拍 / 24 位患者，**患者零重叠** |
| random 划分 | 训练 54,449 / 测试 55,003 拍，47 位患者两侧都出现（对照用） |

## 3. 来源与许可

| 项目 | 内容 |
| --- | --- |
| 数据集 | **MIT-BIH Arrhythmia Database v1.0.0** |
| 提供方 | PhysioNet（MIT Laboratory for Computational Physiology） |
| 官方页面 | https://physionet.org/content/mitdb/1.0.0/ |
| DOI | 10.13026/C2F305 |
| RRID | RRID:SCR_007345 |
| 采集 | 1975–1979，Boston Beth Israel Hospital 心律失常实验室；360 Hz、11-bit、双导联、每条约 30 min |
| 许可 | **Open Data Commons Attribution License v1.0（ODC-By 1.0）** |

ODC-By 1.0 允许共享、修改与商用，**义务是署名**。因此：

- 使用本仓库代码或数据时，请引用下方两条文献；
- 本仓库的 **MIT 许可只覆盖代码**，不改变原始数据的 ODC-By 许可；
- `data/sample/` 中的 14 条波形是 MIT-BIH 的派生片段，同样受 ODC-By 约束。

**引用要求（官方 Cite 区块）**

> Moody G, Mark R. **MIT-BIH Arrhythmia Database** (version 1.0.0). PhysioNet. 2005.
> RRID:SCR_007345. https://doi.org/10.13026/C2F305

> Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database.
> *IEEE Eng Med Biol Mag.* 2001;20(3):45-50. https://doi.org/10.1109/51.932724

**使用注意（官方 Usage Notes，直接影响结论口径）**

1. 48 条记录中有 25 条是为覆盖少见心律失常**定向选取**的，汇总统计**不能**当作一般人群的患病率估计；
2. 做受试者独立评估时，记录 **201 与 202 必须划入同一侧**（同一受试者）——本项目已按 `patient_id` 合并；
3. 各记录导联配置不一致（多数为 MLII + V1，102/104 无 MLII），本项目统一取第一条导联。

## 4. AAMI EC57 五类分组依据

分组遵循 **ANSI/AAMI EC57:2012/(R)2020** 的心搏类别定义，映射表与 WFDB 官方比对程序 `bxb` 所用
`ecgmap.h`（`map2`）及 PhysioBank 官方符号表逐条核对（核对过程见 `notes/数据来源.md`）。

| AAMI 类 | 含义 | MIT-BIH 符号 |
| --- | --- | --- |
| **N** | 正常心搏 / 束支传导阻滞 | `N` `L` `R` `B` `e` `j` `n` |
| **S** | 室上性异位搏动（SVEB） | `A` `a` `J` `S` |
| **V** | 室性异位搏动（VEB） | `V` `E` `r` |
| **F** | 融合波 | `F` |
| **Q** | 起搏 / 不可分类 | `/` `f` `Q` `?` |

两点与官方实现的**有意差异**（不是映射错误）：

1. `ecgmap.h` 的 `map2` 把 `/`（起搏）与 `Q` 归为 NORMAL，因为 EC57 要求把含起搏心搏的记录整体排除在报告外；
   本项目保留全部 48 条记录，按 AAMI 表格把 `/` `f` `Q` `?` 归入 **Q**。因此 Q 类的语义是"起搏/不可分类混合"，
   且 patient-wise 测试侧 Q 占 11.0%、训练侧仅 3.8%（三条起搏记录 104/107/217 全在测试侧）。
2. `?`（learning 期未分类）在 `bxb` 中按非心搏丢弃，本项目归入 Q；mitdb 中该符号实际为 0 条，不影响结果。

被过滤的非心搏标注：`[` `!` `]`（室颤/室扑起止）、`x`（未下传 P 波）、`(` `)`（波形起止）、
`p` `t` `u`（P/T/U 峰）、`` ` `` `'` `^` `|` `~` `+` `s` `T` `*` `D` `=` `"` `@` 等，实际条数见 `summary.json`。
