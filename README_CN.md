# EDIT-Med 使用说明

本仓库包含 EDIT-Med 的模型、训练与评估、数据预处理和测试脚本，论文附录见 `appendix/EDIT-Med_Appendix.pdf`。完整说明见英文 `README.md`。

## 安装及快速验证

```bash
python -m pip install -r requirements.txt
python methods/editmed/editmed_run.py smoke --output outputs/smoke
python preprocessing/smoke_test.py
```

上述测试使用合成数据，可以快速检查安装是否正常。

## 数据准备

1. 通过 PhysioNet 授权访问获取 MIMIC-III v1.4 / MIMIC-IV v2.2，并准备映射表和 DDI 资源。
2. 将 `configs/preprocessing.example.json` 复制为 `configs/preprocessing.json`，按实际位置填写所有路径。
3. 在仓库根目录运行：

```bash
python preprocessing/run_pipeline.py check --config configs/preprocessing.json
python preprocessing/run_pipeline.py all --config configs/preprocessing.json
```

生成四组数据：MIMIC-III/IV 各自的 ATC3/ATC4。每名患者以最后一次有效处方转换作为监督目标，按患者 4:1:1 划分训练、验证和测试集，随机种子固定为 1203。

## 训练和测试

```bash
python runners/run_editmed.py --dataset mimiciii_atc3 --experiment main --seed 1203 --device cuda:0
```

其它数据集可选择 `mimiciii_atc4`、`mimiciv22_atc3`、`mimiciv22_atc4`。配置在 `methods/editmed/config.json`，运行结果保存在 `outputs/editmed/`。

## 说明

数据、模型权重和实验结果都在本地生成，分别保存在 `data/` 和 `outputs/` 目录中，这两个目录已被 Git 忽略。本代码用于回顾性的机器学习研究。
