# EDIT-Med 使用说明

本仓库包含 EDIT-Med 的模型、训练与评估、数据预处理和测试脚本，论文附录见 `appendix/EDIT-Med_Appendix.pdf`。建议以英文 `README.md` 为主要说明。

## 安装及快速验证

```bash
python -m pip install -r requirements.txt
python methods/editmed/editmed_run.py smoke --output outputs/smoke
python preprocessing/smoke_test.py
```

上述测试只使用合成数据，不涉及真实病人数据。

## 真实数据处理

1. 通过正规渠道取得 MIMIC-III v1.4 / MIMIC-IV v2.2、映射表和 DDI 资源；此仓库不提供这些文件。
2. 将 `configs/preprocessing.example.json` 复制为 `configs/preprocessing.json`，按实际位置填写所有路径。
3. 在仓库根目录运行：

```bash
python preprocessing/run_pipeline.py check --config configs/preprocessing.json
python preprocessing/run_pipeline.py all --config configs/preprocessing.json
```

生成四组数据：MIMIC-III/IV 各自的 ATC3/ATC4。每名患者只使用最后一次有效处方转换作监督目标，患者级 4:1:1 划分，固定随机种子 1203。

## 训练和测试

```bash
python runners/run_editmed.py --dataset mimiciii_atc3 --experiment main --seed 1203 --device cuda:0
```

其它数据集可选择 `mimiciii_atc4`、`mimiciv22_atc3`、`mimiciv22_atc4`。配置在 `methods/editmed/config.json`，运行结果保存在 `outputs/editmed/`。

## 注意

原始/处理后的 MIMIC 数据、模型权重和正式实验缓存不包含在公开代码包中，也不应上传至公开仓库。不同硬件、CUDA 和库版本下结果可能略有差异。研究代码不适用于临床决策。
