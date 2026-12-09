# 心电心拍五分类辅助判读系统

> 输入一段单导联心电的**单拍波形**，输出 AAMI EC57 五类（N/S/V/F/Q）概率、风险等级（低/中/高）、
> 与等级绑定的转诊建议，以及一张可核对的 **Grad-CAM 波形热图**——纯 CPU、离线、可解释。

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7.1%20CPU-EE4C2C?logo=pytorch&logoColor=white)
![Gradio](https://img.shields.io/badge/UI-Gradio%205.49-F97316)
![License](https://img.shields.io/badge/License-MIT-2ea44f)
![Data](https://img.shields.io/badge/Data-ODC--By%201.0-1f6fb4)
[![Demo](https://img.shields.io/badge/Demo-Online-624aff)](https://modelscope.cn/studios/egxixi/ecg-beat-triage)

**▶ 在线体验（免安装）**：<https://modelscope.cn/studios/egxixi/ecg-beat-triage>
—— 浏览器直接打开，选一条示例心拍就能看到五类概率、风险等级、转诊建议与 Grad-CAM 热图。
需要本地运行或自行部署见 [安装](#安装) 与 [在线部署](#在线部署)。

**⚠️ 本系统为辅助参考，不替代医生诊断。** 输出仅为算法提示，最终判读与处置须由具备资质的医师
结合症状、病史与其他检查决定。

---

## 背景

基层与体检场景里的动态心电图数量远超心内科医师的判读能力，而室早、房早这类**心拍级**异常
在 24 h 长程记录中最容易被淹没。公开数据集（MIT-BIH）让心拍分类模型的离线指标可以做到很高，
但如果按心拍随机划分训练/测试，同一患者的心拍会同时出现在两侧，模型只需"认人"就能得分——
本项目实测这种虚高达 **AUC 0.964 vs 严格患者级 0.728**。因此本系统把"模型 + 概率校准 +
三档转诊规则 + 可核对热图"整体做成一个能跑起来的界面，定位是**初筛与转诊排序**，而不是替代医生。

## 功能

- **辅助判读界面（核心交付物）**：Gradio 三标签页，选示例心跳或上传波形 → 五类校准概率 +
  风险等级 + 转诊建议 + Grad-CAM 热图；启动只读本地权重与规则表，**不重新训练**。
- **五分类 + 温度校准**：1D-CNN 输出 logits，用验证集拟合的单一温度 T=0.78 校准；
  测试集 ECE 0.1637 → 0.1275，Brier 0.4503 → 0.4402。
- **三档转诊规则**：风险分数 s = 1 − P(N)，阈值 t_lo=0.84 / t_hi=0.95。t_lo 在验证集上按
  "人工只留得下 20%"的覆盖率约束选点，t_hi 由"模型有 ≥95% 把握认为异常"的语义阈值（1−0.05）定、
  验证集只用于确认网格点；测试集不参与选点。阈值与建议文案写在 `results/triage_rules.csv`，
  界面直接读取，不在代码里另写一套。
- **可解释性**：1D Grad-CAM 挂在最后一层卷积特征图（128×31），标出注意力落在 QRS 还是 T/P 波；
  300 条随机正确心拍上峰值落在 QRS 窗内的比例为 89.0%——但这是按类加权的结果：N 257 条 91.4%、
  Q 15 条 100%、S 3 条 100%、**V 只有 25 条且仅 56.0%**，V 上这条证据最弱，不能外推成"各类都成立"。
- **可靠性验证**：同一配方在 patient-wise（3 种子）与 random（5 种子）两套划分下重训对照，
  附 bootstrap CI、置换检验与机制诊断（患者形态相关度）。
- **降级方案**：58 维手工特征 + 逻辑回归 / XGBoost，亚毫秒推理，用于算力受限或无 PyTorch 的场景。

## 安装

要求 **Python ≥ 3.11**（本地实测 3.13.14；魔搭创空间的基础镜像 `ubuntu22.04-py311-torch2.9.1`
是 3.11，本仓库固定的依赖版本在这两个解释器上都实测可装）。纯 CPU，无需 GPU。

```bash
git clone https://github.com/EG126/ecg-beat-triage.git
cd ecg-beat-triage
python -m venv .venv && .venv\Scripts\activate      # Windows；Linux/macOS 用 source .venv/bin/activate
pip install -r requirements.txt                     # 只跑界面（6 个包，约 25 MB 下载）
pip install -r requirements-train.txt               # 要重训或重算指标时再加这一条
```

依赖分两份是刻意的：`requirements.txt` 只放 `app.py` 需要的东西（torch / numpy / pandas /
matplotlib / gradio，外加 `requests`——它由 `gradio → gradio_client → huggingface_hub.hf_api`
间接 import，少了会 `ImportError`），`requirements-train.txt` 里是 `sklearn / scipy / xgboost / wfdb`
（它开头用 `-r` 引用前者，所以第二条命令装完就是全集）。原因是线上构建机（魔搭 / HF）只跑 `app.py` 却会整份安装，而构建机到
阿里云 PyPI 镜像实测只有 ~50 kB/s —— `xgboost` 那个 131.7 MB 的轮子曾把一次构建拖到 21 分钟后
`ReadTimeoutError` 失败。`reproduce.sh` 启动时会检查这四个包，缺了会直接提示装 `requirements-train.txt`。

- `requirements.txt` 已带 `--extra-index-url https://download.pytorch.org/whl/cpu`，`torch==2.7.1`
  会解析成 CPU 轮子（~180 MB），不会拉 821 MB 的 CUDA 版及其 nvidia-* 依赖。
- 仓库**附带**运行所需的最小产物：`models/best_cnn.pt`（220 KB）+ `results/*.csv`，
  clone 后直接 `python app.py` 就能用；完整数据集（`data/raw`、`data/processed`）不在库内，
  只有重训/重算指标时才需要按下面顺序重建：数据 → 主模型权重 → 规则表。
- 界面依赖运行时产物。**权重、`results/triage_rules.csv`、`results/calibration_metrics.csv`
  三者是硬前置**：缺任一则「辅助判读」停用并说明原因——温度必须硬失败，因为 t_lo / t_hi 是在
  T=0.78 的分数上定的，退回 T=1.0 会让档位与覆盖率同时失真，且界面看不出来。
  其余 CSV 缺失只降级对应区块（缺 `gradcam_localization.csv` 时显示"统计不可用"而不是 0.0%），
  站点照常启动（见 `app.py` 的 `_PERF_HTML` 与 `build_ui` 兜底）。

## 一键运行（4 条命令）

数据准备（只需一次，约 10 分钟，需要 `requirements-train.txt`；若只想看界面可跳过，仓库自带 14 条示例心跳）：

```bash
python data/download_mitdb.py        # 下载 48 条 MIT-BIH 记录 → data/raw/mitdb/（约 94 MB）
python data/prepare_data.py          # 切心拍 + AAMI 标签 + 两套划分 → data/processed/
```

四个阶段的命令（按顺序执行，全部纯 CPU；`reproduce.sh` 会多跑第五阶段"同信息量对照"）：

```bash
# ① 降级方案：HRV/RR 统计特征 + 逻辑回归 / XGBoost（约 3.5 min）
python src/baseline_hrv.py --fresh

# ② 主模型训练：约 191 s，产出 models/best_cnn.pt
#    下面把全部超参显式写出；它们与 src/train_cnn.py 的 RECIPE 默认值完全一致
python src/train_cnn.py \
  --epochs 16 --batch-size 64 --lr 3e-4 --weight-decay 1e-3 --dropout 0.4 \
  --norm baseline --aug-shift 15 --aug-scale 0.15 --aug-noise 0.03 --seed 42

# ③ 可靠性验证：patient-wise vs random 重训对照 + 统计检验（约 30 min）
python src/reliability_eval.py

# ④ 可信度与转诊模块：温度校准 + 三档阈值 + 1D Grad-CAM（约 1 min）
python src/trust_design.py
```

> **超参只有一个来源**：`src/train_cnn.py` 里的模块级 `RECIPE`（16 轮 / batch 64 / lr 3e-4 /
> wd 1e-3 / dropout 0.4 / `baseline` 归一化 / aug 15-0.15-0.03）。`python src/train_cnn.py`
> 不带任何参数就等价于上面的命令，也应当复现 `models/best_cnn.pt` 与
> `results/main_metrics.csv` 的 0.7770。`src/reliability_eval.py` 的重训对照直接 import 这份
> `RECIPE`，不再另写一份数字。**改任何一项，下游的 logits、校准温度、转诊阈值、
> Grad-CAM 统计都必须重跑**，否则 README 的数字与权重会再次错位。
>
> 也可以一条命令跑完整条链路：`bash reproduce.sh`（五个阶段，约 40 min，纯 CPU）。

启动界面（`models/best_cnn.pt` 与 `results/*.csv` 已随仓库分发，clone 后可直接启动；
只有重训/重算指标时才需要先跑 ② 与 ④）：

```bash
python app.py                        # http://127.0.0.1:7860
python app.py --port 7861 --share    # 换端口 / 生成公网临时链接
```

常用参数：`python src/train_cnn.py --smoke`（每类 10 条冒烟）、
`python src/reliability_eval.py --smoke`（2 轮小规模自检）、
`python src/trust_design.py --skip-cam`（只跑校准与转诊）。

## 在线部署

仓库同时适配 Hugging Face Space 与魔搭创空间，SDK 版本一致（Gradio 5.49.1）。两者的差别只在
元数据写在哪：Space 读 README 顶部的 YAML front-matter，创空间读平台设置。

### Hugging Face Space

Space 的 SDK 类型、入口文件、Python 版本必须写在 `README.md` 顶部的 YAML front-matter 里，而
GitHub 会把那段 front-matter 渲染成首页的一张表。所以**仓库里的 `README.md` 刻意不带元数据**：
元数据的唯一来源是 `deploy_hf.py` 里的 `SPACE_FRONT_MATTER`，推送时注入到一份临时副本。
GitHub 与 Space 上的内容因此只差这一个文件，不需要维护两份 README。

| 部署参数 | 取值 |
| --- | --- |
| `sdk` | `gradio` |
| `sdk_version` | `5.49.1` |
| `app_file` | `app.py` |
| `python_version` | `3.11` |
| 系统依赖 | `packages.txt`（`fonts-noto-cjk`，图内中文） |
| 硬件 | 免费 CPU Basic（2 vCPU / 16 GB） |

```bash
pip install huggingface_hub     # 只在部署机上需要，不写进 requirements.txt
export HF_TOKEN=hf_xxx          # Windows: set HF_TOKEN=hf_xxx

python deploy_hf.py --repo <用户名>/ecg-beat-triage --dry-run   # 先看会推哪些文件
python deploy_hf.py --repo <用户名>/ecg-beat-triage --watch     # 推送并等构建结束
```

- 推送内容来自 `git archive HEAD`，与 GitHub 的 `main` 一致；工作树有未提交改动时脚本会拒绝
  （加 `--allow-dirty` 可强行推送）。
- 默认建公开 Space，`--private` 建私有的。
- 监听地址不需要额外配置：`_default_host()` 按容器检测 / `SPACE_ID` / `MODELSCOPE_*` 决定绑
  `0.0.0.0`，端口另由 `_default_port()` 读 `GRADIO_SERVER_PORT`（其次 `PORT`）；显式 `--host/--port` 优先。

### 魔搭创空间

CPU 资源免费、国内直连，Gradio SDK 与 `5.49.1` 版本都在平台支持列表内。创空间本质是一个 git
仓库，推送即构建，**默认分支是 `master`**（不是 `main`）。

已上线实例：<https://modelscope.cn/studios/egxixi/ecg-beat-triage>

| 部署参数 | 取值 |
| --- | --- |
| `sdk_type` | `gradio` |
| `sdk_version` | `5.49.1` |
| `resource_configuration` | `platform/2v-cpu-16g-mem`（2 vCPU / 16 GB，免费） |
| `base_image` | `ubuntu22.04-py311-torch2.9.1-modelscope1.35.0`（Python 3.11） |

```bash
# 令牌在 https://modelscope.cn/my/myaccesstoken 获取，只走命令行、不写进 .git/config
git remote add modelscope https://www.modelscope.cn/studios/egxixi/ecg-beat-triage.git
git push "https://oauth2:$MODELSCOPE_API_TOKEN@www.modelscope.cn/studios/egxixi/ecg-beat-triage.git" \
         main:master
```

- 监听地址不需要额外配置：`app.py` 的 `_default_host()` 在容器内一律绑 `0.0.0.0`，
  本地仍然只绑 `127.0.0.1`（容器检测见该函数）。
- 图内中文依赖系统字体。创空间镜像不带中文字体、也没有 apt 钩子可用，`app.py` 会自动把图内标签
  切成英文（`CJK_FONT` 为 `None` 时），界面正文仍是中文。需要中文图注时把字体文件放进仓库并在
  `CJK_FONT` 候选表里指向它。
- `packages.txt` 只对 Hugging Face Space 生效，创空间不读。

## 系统性能（patient-wise 测试集：54,129 拍 / 24 位未参与训练的患者）

> AUC 为 one-vs-rest 逐类二值化后的**宏平均**（不用已废弃的 `multi_class` 参数，写法见
> `results/baseline_summary.md`）；ACC / Macro-F1 / MCC 为五类单标签口径。

| 模型 | 划分 | AUC | ACC | Macro-F1 | MCC | V 召回 | S 召回 | 单条延迟 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **主模型 1D-CNN（3 种子均值 ± 标准差，对外口径）** | patient-wise | **0.7278 ± 0.0481** | — | **0.3995 ± 0.0065** | **0.4497 ± 0.0110** | **0.9084 ± 0.0248** | 0.1465 ± 0.1395（不可用） | — |
| 同一 1D-CNN（最佳单次，种子 42，仅供参考） | patient-wise | 0.7770 | 0.7302 | 0.4068 | 0.4404 | 0.8957 | 0.3075 | 0.487 ms（p95 0.686） |
| 同一 1D-CNN（5 种子均值，对照） | random（不可引用） | 0.9638 ± 0.0049 | — | 0.7349 ± 0.0202 | 0.7375 ± 0.0355 | 0.9007 ± 0.0477 | 0.7036 ± 0.0714 | — |
| 降级：逻辑回归（58 维特征） | patient-wise | 0.8782 | 0.8454 | 0.5693 | 0.6387 | 0.8779 | 0.3468 | 0.681 ms（端到端 3.08 ms） |
| 降级：XGBoost（58 维特征） | patient-wise | 0.9493 | 0.7960 | 0.4427 | 0.4238 | 0.9574 | 0.1392 | 0.743 ms（端到端 3.15 ms） |

- 训练：16 轮、最优第 11 轮、191.0 s（种子 42 那一次）；输入 `(N,1,252)`；4 线程 CPU。
- **为什么第一行不是 0.7770**：0.7770 是种子 42/43/44 里最好的那一次。同一配方三种子的 AUC 是
  0.777 / 0.681 / 0.726，S 类召回从 0.308 一路掉到 0.065——**S 类根本不是学到的，是种子运气**，
  对外只能报均值 ± 标准差，并把 S 类标为不可用。
- 概率校准：验证集拟合 T=0.78（按 ECE 选点），测试集 ECE 0.1637 → 0.1275、Brier 0.4503 → 0.4402，
  **但 NLL 从 1.0419 恶化到 1.1553**；按 NLL 选点的 T=1.2814 则 NLL 1.0419 → 0.9868、ECE 反而升到 0.2159。
  单温度只能在 ECE 与 NLL 之间取舍，两者都写进 `results/calibration_metrics.csv`，不挑好看的那一行报。
- **随机划分的 0.9638 不可对外引用**：ΔAUC = +0.2360，bootstrap 95% CI [+0.1873, +0.2817]，
  置换检验 p = 0.0186；机制是 random 下 100% 测试心拍所属患者已在训练侧出现（patient-wise 为 0%），
  同患者心拍波形相关度 0.797（中位 0.957）vs 跨患者 0.496。对外一律报 patient-wise。
  注意这个 p 已踩在分辨率地板上：3 vs 5 的分组置换单侧最小可行 p = 1/C(8,3) = 0.0179，
  所以它只说明"8 次运行完全分离"，不构成额外证据；硬证据是 bootstrap CI 与 100% / 0% 的患者重叠。

### 同信息量对照：原始波形 vs 31 维统计量（`src/waveinfo_compare.py`）

上表里"LR 的 AUC 高于 CNN"容易被读成"浅层模型更强"。把信息量对齐之后（同一批训练心拍 45,250 拍、
同一批测试心拍 54,129 拍，只换模型与输入表示），可以看到差距到底在哪一层：

| 臂 | 输入 | 分类器 | AUC | ACC | MCC |
| --- | --- | --- | --- | --- | --- |
| A1 | 31 维波形统计量 | LR（balanced，全部训练患者） | 0.8388 | 0.6393 | 0.4544 |
| A2 | 31 维波形统计量 | LR（balanced，与 CNN 同批 fit 侧） | 0.8677 | 0.5605 | 0.3864 |
| **B** | 原始 252 点波形 | **1D-CNN softmax（种子 42）** | **0.7770** | **0.7302** | **0.4404** |
| C | CNN 的 128 维 GAP | LR（balanced） | 0.7712 | 0.5634 | 0.3513 |
| C2 | GAP + GMP（256 维） | LR（balanced） | 0.7954 | 0.5775 | 0.3181 |
| D | CNN logits + 5 个类偏置 | 事后偏置（验证集调） | 0.7998 | 0.7157 | 0.3262 |
| E | 31 统计 + GAP + GMP | LR（balanced，线性拼接预览） | 0.8455 | 0.5721 | 0.3542 |

- **臂的选择**：A2 与 CNN 用同一批 45,250 条训练心拍 fit，是同信息量比较的主对照；A1（全部
  55,323 条训练患者数据）只作旁证。下面所有逐类与差值数字统一取 **A2**，界面也是 A2，不复用 A1。
- **差距集中在 Q 与 S，不是全局**：逐类 AUC 上 Q 是 0.600（臂 B，CNN）vs 0.938（臂 A2，LR）、
  S 是 0.800 vs 0.900，而 N 持平（0.913 vs 0.916）、**V 上 CNN 更好**（0.933 vs 0.925）。
  宏平均差 0.091（0.8677 − 0.7770）里，Q 一类贡献 +0.068。
- **换分类头救不回来**：同一批 128 维 GAP 特征接 LR 只有 0.7712，比 CNN 自己的 softmax 还低 0.006——
  瓶颈在特征表示，不在分类头、也不在类别权重。事后调 5 个类偏置（臂 D）宏 F1 从 0.407 掉到 0.324，同样不可行。
- **均值池化稀释了起搏钉**：GAP 换成 GAP+GMP 后 Q 的 AUC 从 0.671 升到 0.786（窄瞬变只占 2–3 个采样点，
  均值池化按 1/252 稀释），但离统计量的 0.938 仍差 0.15——跨患者的起搏形态没学到，这是 CNN v2 的主要目标。
- **但同信息量臂的判定口径是反的**：臂 A2 的 LR（balanced，31 维）ACC 0.5605 / MCC 0.3864，
  均低于 CNN 的 0.7302 / 0.4404，因为它把 S 预测了 12,054 次（真值 1,782）。**别把这个 LR 和上表的
  "降级：逻辑回归（58 维）"（ACC 0.8454）混为一谈**：后者补了 `rr_next` 等未来信息，离线可得、
  实时不可得，不属于同信息量比较。所以"LR 更好"只在**排序**层面成立；CNN 的 argmax 更稳，
  代价是 Q/S 排序差。这也是"节律捷径"这一解释不成立的原因——不含任何 RR 的波形统计量就已经赢了排序。

逐类报告与混淆矩阵在 `results/waveinfo_report.txt`，方法与局限见 `notes/同信息量对照.md`
（臂 C/C2 是探针，不等于"改池化重训"的结论）。三栏对比图（指标 / 预测数偏移 / 逐类 AUC）：

![同信息量对照](figures/waveinfo_compare.png)

### 转诊效果（阈值与文案直接来自 `results/triage_rules.csv`）

> **基准患病率先说清楚**：测试集异常率 21.3%（11,542/54,129），其中 Q 占 11.0%，而训练侧 Q 只有 3.8%
> ——三条起搏记录（104 / 107 / 217）贡献了 5,942 拍 Q，全部落在测试侧（Q 总数 5,949）。这是
> patient-wise 划分的产物，**不是人群患病率**（训练侧异常率 13.2%）。档内异常率本质是"该档的
> 异常后验"，会随基准患病率平移：换到真实筛查人群，同一套阈值的档内纯度会明显下降，
> 下表只能作为同分布下的参考。

| 档位 | 判读条件 | 覆盖率（测试集） | 关键实测 | 建议（原文） |
| --- | --- | --- | --- | --- |
| 低风险 | 校准后 P(N) ≥ 0.16 | 79.10% | 档内真实异常 6.95%（S 3.90%、V 1.33%、F 0.82%、Q 0.91%），占全部异常的 25.79%。**按类看被自动放行的比例**：S 93.7%（1,670/1,782）、F 90.7%（351/387）、V 16.6%、Q 6.6% | 自动判读并归档：输出五分类标签与校准概率，不进入人工队列 |
| 中风险 | 0.05 < 校准后 P(N) < 0.16 | 5.28% | 模型概率两端堆积，这一档天然很薄 | 建议门诊复查：48–72 h 内复查静息心电图或 24 h 动态心电图，由医师判读 |
| 高风险 | 校准后 P(N) ≤ 0.05 | 15.62% | 档内真实异常 92.4%（误转诊 7.64%），抓到全部异常的 67.67% | 建议尽快转诊：心内科就诊并携带原始心电图与热图，由医师结合症状决定处理 |

中 + 高两档合计覆盖 **74.21%** 的异常心拍。**两个阈值都不看测试集**：t_lo 在验证集上按"人工只留得下
20%"的容量约束取覆盖率最接近 80% 的一档（实测 79.8%，落到测试集成 79.10%）；t_hi 由"模型有 ≥95%
把握认为异常"这一语义阈值（1−0.05）定，验证集只用于确认最近的网格点。测试集只做一次性评估。
（`--select-on test` 保留为复核用：用测试集选点会得到 t_lo=0.86 / 覆盖 79.95%，即此前版本的口径。）

### 图

| 图 | 说明 |
| --- | --- |
| [`figures/training_curve.png`](figures/training_curve.png) | 1D-CNN 训练/验证 loss 与 accuracy 曲线（最优轮次 11） |
| [`figures/reliability.png`](figures/reliability.png) | 可靠性图：校准前 / T=0.78（部署）/ T=1.28（NLL 对照）+ 置信度分布 |
| [`figures/compare.png`](figures/compare.png) | patient-wise vs random 性能对照（AUC / F1 / MCC / V、S 召回） |
| [`figures/gradcam_V_1.png`](figures/gradcam_V_1.png) · [`gradcam_S_1.png`](figures/gradcam_S_1.png) · [`gradcam_N_1.png`](figures/gradcam_N_1.png) | 1D Grad-CAM 波形热图（各 2 张，标 R 峰与 QRS 区） |
| [`figures/eda/01_class_distribution.png`](figures/eda/01_class_distribution.png) · [`02_rr_interval.png`](figures/eda/02_rr_interval.png) · [`03_sample_beats.png`](figures/eda/03_sample_beats.png) | 类别分布、RR 间期分布、五类样例波形 |

## 数据集来源与许可

- **MIT-BIH Arrhythmia Database v1.0.0**（PhysioNet），48 条记录 / 47 位受试者 / 109,452 个可用心拍；
  360 Hz、11-bit、双导联，1975–1979 年采集于 Boston Beth Israel Hospital。
- 许可：**Open Data Commons Attribution License v1.0（ODC-By 1.0）**——可共享、修改、商用，**须署名**。
- 引用要求（使用时请一并引用）：

> Moody G, Mark R. **MIT-BIH Arrhythmia Database** (version 1.0.0). PhysioNet. 2005.
> RRID:SCR_007345. https://doi.org/10.13026/C2F305

> Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database.
> *IEEE Eng Med Biol Mag.* 2001;20(3):45-50. https://doi.org/10.1109/51.932724

- 本仓库代码以 **MIT** 许可发布，**不改变**原始数据的 ODC-By 许可；`data/sample/` 下 14 条示例波形
  是 MIT-BIH 的派生片段，同样受 ODC-By 约束。
- 详细的数据规格、下载过程、AAMI 分组核对与两处与官方实现的差异，见 [`data/README.md`](data/README.md)。

## 项目结构

```
.
├── app.py                      # ★ 核心交付物：Gradio 三标签页辅助判读界面
├── requirements.txt            # 运行期依赖（Python ≥3.11，只含 app.py 用到的五个包）
├── requirements-train.txt      # 训练期依赖（sklearn/scipy/xgboost/wfdb，`-r` 引用上一行）
├── packages.txt                # apt 包清单（fonts-noto-cjk）；HF Space 会自动装，魔搭不读，见下方部署说明
├── deploy_hf.py                # 部署到 HF Space：注入 README 元数据 + 推送（本地工具，不进 requirements）
├── reproduce.sh                # 一条命令重跑全链路（五阶段，约 40 min）
├── LICENSE                     # MIT
├── README.md
├── data/
│   ├── README.md               # 示例数据规模、来源、许可、AAMI 分组依据
│   ├── download_mitdb.py       # 从 PhysioNet 归档站下载 48 条记录
│   ├── prepare_data.py         # 切心拍 + AAMI 标签 + patient-wise/random 两套划分
│   ├── make_samples.py         # 抽取 14 条示例心跳（界面示例按钮用）
│   └── sample/                 # 示例数据（入库）：index.csv、manifest.json、beats/*.npy
├── src/
│   ├── baseline_hrv.py         # ① 降级方案：58 维统计特征 + 逻辑回归 / XGBoost
│   ├── train_cnn.py            # ② 主模型：轻量 1D-CNN（含 Grad-CAM 所需特征图）
│   ├── reliability_eval.py     # ③ 可靠性验证：patient-wise vs random + 统计检验
│   ├── trust_design.py         # ④ 温度校准 + 三档转诊规则 + 1D Grad-CAM
│   └── waveinfo_compare.py     # ⑤ 同信息量对照：CNN 波形 vs 31 维统计量（含 GAP/GMP 探针）
├── models/best_cnn.pt          # 入库：界面启动必需（220 KB），由 ② 生成
├── results/                    # 指标表与报告（入库）
│   ├── main_metrics.csv        #   主模型 patient-wise 指标
│   ├── system_profile.csv      #   参数量、模型大小、训练耗时、单条延迟
│   ├── baseline_metrics.csv    #   降级方案指标
│   ├── baseline_summary.md     #   降级方案详细解读（含 AUC 宏平均定义）
│   ├── baseline_latency_detail.csv
│   ├── classification_reports.txt
│   ├── cnn_report.txt
│   ├── reliability_comparison.csv  # 两套划分 × 多个种子
│   ├── reliability_test.txt        #   bootstrap CI、置换检验、机制诊断
│   ├── calibration_metrics.csv     #   校准前后 ECE / Brier / NLL
│   ├── calibration_by_pred_class.csv
│   ├── reliability_bins.csv
│   ├── triage_rules.csv        # ★ 三档阈值与建议文案（界面唯一来源）
│   ├── triage_curve.csv        #   阈值扫描（测试集，覆盖-漏诊权衡）
│   ├── triage_curve_val.csv    #   同上，验证集（选点用这一份）
│   ├── waveinfo_compare.csv    #   同信息量对照：各臂指标（A1/A2/B/C/C2/D/E）
│   ├── waveinfo_perclass.csv   #   同信息量对照：逐类 AUC
│   ├── waveinfo_report.txt     #   同信息量对照：逐类报告与混淆矩阵
│   ├── gradcam_summary.csv     #   6 张热图的样例信息
│   └── gradcam_localization.csv    # 300 条随机正确拍的注意力定位统计
├── figures/                    # 训练曲线、可靠性图、对比图、Grad-CAM、EDA
├── notebooks/01_eda.ipynb      # 探索性数据分析
└── notes/                      # 设计笔记：数据来源、模型选择、可靠性、转诊规则、波形解读等
```

## 已知限制

1. **仅 CPU、单导联、单心拍**：不利用双导联空间信息，也不利用 RR 节律上下文。S 类（房早）依赖
   "相对自身节律提前"，单拍输入天然吃亏——patient-wise 召回仅 0.3075，三种子间从 0.065 摆到 0.308。
2. **未做前瞻性临床验证**：全部指标来自 MIT-BIH 离线回顾性数据，无外部医院数据、无前瞻性试验、
   无患者级结局（如住院、事件），不能据此宣称临床有效性。
3. **五类合并可能掩盖细分类**：AAMI 的 N 合并了正常、左/右束支阻滞、交界性逸搏等；Q 合并了起搏与
   不可分类。同一"N"标签下的束支阻滞临床意义并不等价，本系统无法区分；V 内部也不区分单发、成对、
   二联律。若临床关心这些细分，需在五类之外另建任务。
4. **阈值与概率是数据集特定的**：t_lo / t_hi 与温度 T 都定在 MIT-BIH 的验证集上，换人群、换导联、
   换采样率必须重新标定；低风险档覆盖率 80% 是按"人工只留 20%"的容量假设定的，实际运营需按复核
   能力调整。另外，测试集异常率 21.3% 同样是划分产物（Q 集中在三条起搏记录上），**不能当作患病率引用**。
5. **低风险档仍有漏诊**：覆盖率约 80% 时档内真实异常 6.95%（其中"判成 N 却非 N" 4.51%），放行了
   25.79% 的异常；逐类看**S 有 93.7%、F 有 90.7% 被直接放行**（V 16.6%、Q 6.6%）——房早与融合波
   几乎完全靠人工复核兜底，这是本设计最该被质疑的地方。若用于筛查，可把覆盖压到 65–70%
   （`triage_curve.csv` 实测：档内异常 5.33%、放行异常降到 16.25%），代价是人工复核量从 20.9%
   涨到 35.0%——约 **1.7 倍**，不是三倍。
6. **热图不是诊断证据**：Grad-CAM 只说明"模型看了哪里"，不说明"医学上为什么"；特征图仅 31 点，
   时间分辨率约 8 个采样点，不能当精细定位使用。
7. **拍级分类 ≠ 患者诊断**：房早/室早的临床意义取决于负荷、症状与基础心脏病，需要患者级聚合，
   本系统未做。

## 复现说明

- 所有数字均来自本仓库 `results/` 下的实测输出，未做人工调整；`notes/calibration_triage_numbers.txt`
  是阶段 7 脚本运行时自动落盘的原始数值，可用于逐条核对 README 与界面文案。
- 环境：Windows 11 / Python 3.13.14 / torch 2.7.1+cpu / 4 线程；单条延迟为 batch=1 前向均值（n=54,129）。
- 界面与 README、规则表共用同一份 `results/triage_rules.csv`，阈值与建议文案三处一致。

## 许可

代码：[MIT](LICENSE)。数据：ODC-By 1.0（见上文引用要求）。

**再次声明：本系统为辅助参考，不替代医生诊断。**
