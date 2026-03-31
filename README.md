# HyCF-TFM: Heart Failure Risk Prediction using Multimodal Fusion

## 📖 项目简介
本项目（HyCF-TFM）旨在通过融合多模态数据（文本、心电图 ECG、图像视觉特征）来预测心力衰竭（Heart Failure）的风险情况。结合多种数据源的高维特征，我们在多模态机器学习框架下探索更为准确且鲁棒的心衰风险评估方法，从而应对诊断中的长尾特征问题与类别极度不平衡现象。

## 📂 目录结构与模块说明
代码主库和逻辑文件位于 
otebooks/ 下，遵循规范的流水线作业拆分：
- **Experiment_1_DataCleaning_Alignment.ipynb**：核心预处理环节。包括在缺失同源跨模态患者数据的情况下，采取基于标签一致性的轮转重组（Label-Consistent Round-Robin）从而进行伪对齐概念验证。
- **Experiment_2_DataVisualization.ipynb**：数据集探索性数据分析 (EDA)，用于验证数据分布规律。
- **Experiment_3_BaselineComparison.ipynb**：建立基于传统机器学习及单模态模型的基线标准对比。
- **Experiment_4_Stage1_*.ipynb**：多模态专家编码器的前置单维预训练，分别提取心电 (ECG)、文本 (Text)、视觉 (Visual) 表征及权重。
- **Experiment_4_Stage2_Fusion.ipynb**：Agent-Driven Fusion 多模态融合网络的核心所在，运用最新融合机制。
- **Experiment_4_Improved_Training.ipynb & HyCF_TFM_Experiment.ipynb**：整体优化的训练流程汇总实验脚本。

- **data/**：数据源。
- **docs/**：论文初稿、干预报告与学习讲义的存档记录。
- **
esults/**：训练后自动保存的模型检查点(.pth)、Ablation (消融实验) 图表等结果。

## 🚀 核心技术与融合机制
1. **统一模型坍缩修正与 Softmax Masking**: 引入 Modality Dropout 防单一模态独裁；若无此模态，应用 Dropout Mask 并使用 masked_fill(drop_mask, -1e9) 保证 Gate 不受稀释而失效。
2. **不确定性权重 (Uncertainty Weighting)**: 添加可学习参数 $\sigma$ 以自动调节主损失预测（Main Loss）与局部辅助分类损失间的梯度平衡。
3. **动态阈值 (Dynamic F1 Threshold)**: 应对极度不平衡数据（10:1比例），废除0.5绝对阈值机制。计算 Precision-Recall 曲线并自动搜索最佳 F1 阈值以进行最终指标断定。

## 📦 环境要求与使用指南
本项目使用 Python 3 进行开发，以下是创建与部署所需的步骤。

### 1. 克隆代码仓库
`ash
git clone https://github.com/ryan-jameson/Hycf-experiment.git
cd Hycf-experiment
`

### 2. 虚拟环境配置 (Windows)
`ash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
`

### 3. 依赖项及系统内核挂载
`ash
pip install -r requirements.txt ipykernel
# 安装 Jupyter kernel 
python -m ipykernel install --user --name=hycf_env
`

### 4. 操作逻辑
1. 将数据集配置并保存至 data/。
2. 配置好环境并在 VS Code 中打开 Jupyter Notebook，**右上角选择配置好的 hycf_env**。
3. 按照 Experiment_* 文件名的编号顺序逐步编译代码，观测不同阶段的日志与评估，最后汇总实验输出将自动位于 
esults/ 下以供您的论文整合。

---
*本项目作为一个基于妥协公开数据设定的概念验证 (Proof-of-concept)，着眼于发掘模型设计本身解决数据异构的鲁棒性。目前的核心贡献包括应对不平衡数据集而提出的不确定性权重与动态感知评分。*