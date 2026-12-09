#!/usr/bin/env bash
# 一键复现：按 README 顺序跑完五个阶段，纯 CPU，约 40 min。
# 前置：pip install -r requirements-train.txt（只装 requirements.txt 只能跑界面，跑不了本脚本）。
# 前置：data/processed/metadata.csv 存在；否则脚本会先下载并切分 MIT-BIH（约 10 min）。
# 超参来源：src/train_cnn.py 的 RECIPE，本脚本不重复写数字。
set -euo pipefail
cd "$(dirname "$0")"

if ! python -c "import sklearn, scipy, xgboost, wfdb" 2>/dev/null; then
  echo "[deps] 缺少训练期依赖（sklearn / scipy / xgboost / wfdb）"
  echo "       先执行：pip install -r requirements-train.txt"
  exit 1
fi

if [ ! -f data/processed/metadata.csv ]; then
  echo "[prep] 未找到 data/processed/metadata.csv，先准备数据"
  python data/download_mitdb.py
  python data/prepare_data.py
fi

echo "[1/5] 降级方案：HRV/RR 统计特征 + LR / XGBoost"
python src/baseline_hrv.py --fresh

echo "[2/5] 主模型：1D-CNN（RECIPE 默认值 = 交付权重的那套配方）"
python src/train_cnn.py

echo "[3/5] 可靠性验证：patient-wise vs random 重训对照 + 统计检验"
python src/reliability_eval.py

echo "[4/5] 校准 + 三档转诊 + 1D Grad-CAM"
python src/trust_design.py

echo "[5/5] 同信息量对照：CNN 波形 vs 31 维统计量（含 GAP/GMP 探针）"
python src/waveinfo_compare.py

echo "完成。产物：models/best_cnn.pt, results/*.csv, figures/*.png"
echo "启动界面：python app.py  ->  http://127.0.0.1:7860"
