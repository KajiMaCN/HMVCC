# HMVCC：用于 ncRNA-药物关联预测的超图多视图聚类对比学习框架

English README: [README.md](../README.md)

## 1. 项目简介
HMVCC 是一个面向 **ncRNA-药物关联预测** 的超图多视图表示学习框架。模型联合利用：

- `(ncRNA, drug, disease)` 三元组超边语义；
- 由三元组诱导的二部图关系结构；
- 序列/文本/结构/指纹等多模态特征；
- 基于聚类锚点的对比对齐机制，提升异构特征场景下的稳定性与泛化能力。

本仓库提供完整流程，包括：

- 数据读取与模态聚类；
- 5 折边划分训练评估；
- 可选 Optuna 自动调参；
- 指标汇总、ROC/PR 曲线 CSV 与可视化图像导出。

---

## 2. 方法概述
### 2.1 任务定义
给定已知正样本 ncRNA-药物边及疾病上下文信息，学习节点表示并预测 ncRNA-药物对是否存在关联。

### 2.2 模型组成
1. **聚类感知编码器**
- `SingleModalClusterEncoder`（ncRNA）
- `TwoModalClusterEncoder`（drug / disease）
- 节点表示由原始模态特征与聚类嵌入共同构成。

2. **超图消息传递**
- `HyperTriadConv` 在三元组超边上进行信息传播。

3. **二部图消息传递**
- `BipartiteMeanConv` 分别在以下视图传播：
  - ncRNA-drug
  - drug-disease
  - ncRNA-disease

4. **多视图门控融合**
- `GatedSoftmaxFusion` 自适应融合超图视图、二部图视图及编码器先验表示。

5. **边解码器**
- MLP + 双线性混合解码：
  - `[z_u, z_v, |z_u-z_v|, z_u*z_v] -> MLP`
  - 双线性打分 `z_u^T W z_v`
  - 使用可学习门控进行加权融合。

6. **药物模态对比对齐**
- NT-Xent：双模态药物表示对齐；
- 聚类监督对比损失：增强簇内一致性。

### 2.3 训练评估协议
- 对正样本 ncRNA-drug 边做 5 折划分；
- 每折训练集再划分验证集；
- 负采样构建二分类训练/评估；
- 基于验证 AUC 早停；
- 输出每折测试指标与 5 折均值/标准差。

---

## 3. 项目结构
```text
HMVCC/
├─ Datasets/
│  ├─ ncRNADrug/
│  └─ NoncoRNA/
├─ data/
│  └─ dataset.py
├─ model/
│  ├─ components.py
│  └─ model.py
├─ train/
│  ├─ engine.py
│  └─ optuna_runner.py
├─ utils/
│  ├─ common.py
│  └─ logger.py
├─ config.py
└─ main.py
```

---

## 4. 环境与安装
### 4.1 依赖安装
```bash
pip install -r requirements.txt
```

### 4.2 推荐环境
- Python 3.9+
- 建议使用支持 CUDA 的 PyTorch
- 实验环境示例：`HMVCC`

---

## 5. 数据集
支持数据集：

- `ncRNADrug`
- `NoncoRNA`

默认数据路径：

- `Datasets/ncRNADrug`
- `Datasets/NoncoRNA`

可通过参数覆盖：
```bash
--dataset_root <自定义路径>
```

说明：`data/dataset.py` 会在实体列表与 embedding 行数不一致时自动对齐到最小长度，并打印警告日志。

---

## 6. 运行说明
### 6.1 默认行为
`main.py` 是唯一运行入口。
默认 **不运行 Optuna**（`optuna_trials=0`）。

### 6.2 不使用 Optuna 训练
```bash
python main.py --dataset ncRNADrug --optuna_trials 0
```

```bash
python main.py --dataset NoncoRNA --optuna_trials 0
```

### 6.3 使用 Optuna 调参
```bash
python main.py --dataset ncRNADrug --optuna_trials 100
```

### 6.4 日志行为
- 每个验证周期（默认每 10 个 epoch）仅打印训练损失 `Loss`；
- 每折训练结束打印 `Final VAL` 与 `Final TEST` 全指标；
- 5 折结束打印测试集 `mean±std` 汇总。

---

## 7. 输出结果说明
每次运行输出目录：
```text
outputs/run_YYYYMMDD_HHMMSS/
```

主要文件：

- `run.log`：完整训练日志；
- `fold_metrics.csv`：每折 val/test 指标；
- `test_metrics_5fold.csv`：每折 test + mean/std；
- `test_metrics_summary_mean_std.csv`：按指标给出 `mean`、`std`、`mean±std`；
- `roc_all_folds_and_mean.csv`、`pr_all_folds_and_mean.csv`：各折曲线与平均曲线；
- `roc_curves_test.png`、`pr_curves_test.png`：包含各折、chance、均值与标准差信息的图像。

说明：不再输出每折 `train_val_log.csv`。

---

## 8. 可复现性说明
- 全局随机种子见 `utils/common.py`；
- 若需跨机器严格复现，需尽量统一：
  - Python/PyTorch/CUDA 版本；
  - BLAS/MKL/OpenMP 运行时；
  - GPU 驱动与硬件环境。
