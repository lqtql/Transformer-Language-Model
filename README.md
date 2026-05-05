<div align="center">

# 🌌 Transformer-Language-Model (15M)

**一个从零构建、极致轻量、包含现代大模型特性的 Decoder-Only 语言模型**

[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg?style=for-the-badge)](https://github.com/psf/black)

</div>

<br/>

## 📝 导语 (Overview)

Transformer-Language-Model 是一个旨在**解剖现代大语言模型（LLM）底层架构**的开源工程项目。本项目拒绝调用高层封装的库，完全依赖原生 PyTorch 从零手写了具有 1500 万参数的 Decoder-Only 模型。

模型虽然小巧，但完整复刻了当今主流大模型的核心技术栈。本项目不仅实现了端到端的预训练流水线，还自研了高性能的 BPE 分词器与零拷贝数据加载模块，是深入理解 LLM 架构、进行超参数消融实验的极佳脚手架。

---

## 🚀 核心架构与工程亮点 (Features)

### 🧠 现代化的模型架构
- **Rotary Position Embeddings (RoPE)**: 实现了更具泛化能力的旋转相对位置编码。
- **SwiGLU Activation**: 采用 LLaMA 同款前馈网络激活函数，打破传统 ReLU/GELU 瓶颈。
- **Pre-Norm / Post-Norm 切换**: 灵活的 `RMSNorm` 层归一化策略，完美应对深层网络的梯度发散问题。
- **混合精度训练 (AMP)**: 原生集成 `torch.autocast(bfloat16)`，在保证数值稳定性的同时将显存占用减半。

### ⚡ 高性能数据流水线
- **自研 BPE Tokenizer**: 纯 Python 实现的字节对编码器，支持自定义特殊 Token，合并逻辑经过深度优化。
- **Zero-Copy 数据加载**: 利用 `numpy.memmap` 实现基于硬盘的直接内存映射，轻松驾驭 GB 级语料（如 OpenWebText / TinyStories），内存占用极低。

### 🛠️ 工业级工程实践
- **类型安全**: 全量覆盖的 `Type Hints`，配合严格的 Google 风格 `Docstring`。
- **解耦设计**: 参数配置（`argparse`）、数据预处理、模型架构与训练循环彻底解耦。
- **核采样推理 (Nucleus Sampling)**: 纯手写 `Top-p` 采样生成逻辑，拒绝黑盒调用。

---

## 📂 核心代码结构 (Repository Structure)

本项目保持了极致扁平、清晰的目录结构，避免过度封装：

| 文件/目录 | 说明 |
| :--- | :--- |
| ⚙️ `modules.py` | **模型心脏**：包含 `TransformerLM`, `Attention`, `RoPE`, `RMSNorm` 及定制化优化器的全量实现。 |
| 🔠 `tokenizer.py` | **分词引擎**：包含 BPE 词表训练算法及编解码器。 |
| 📊 `generate_tokens.py` | **数据预处理**：将原始文本大规模切块、Token 化并写入二进制 `.bin` 文件。 |
| 🚄 `train.py` | **训练主循环**：包含混合精度控制、梯度裁剪、Cosine 学习率衰减及 Checkpoint 保存逻辑。 |
| 💬 `generate.py` | **推理服务**：加载权重并使用 Top-p (Nucleus) 采样生成连贯文本。 |
| 📋 `requirements.txt` | **环境依赖**：项目运行所需的极简环境列表。 |

---

## 🛠️ 快速上手 (Quick Start)

### 1. 环境安装
```bash
git clone [https://github.com/lqtql/Transformer-Language-Model.git](https://github.com/lqtql/Transformer-Language-Model.git)
cd Transformer-Language-Model
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## 🎯 生成样例 (Generation Showcase)
Prompt: Once upon a time,

Model Output (15M):

Once upon a time, there was a little girl named Amy. She loved to cook with her mom. They cooked yummy food together. Amy was very happy when she cooked.
One day, Amy wanted to make a cake. She asked her mom, "Can I make a cake for you?" Her mom said, "Yes, you can." Amy was very happy. She put all the things she could to make the cake.
Amy and her mom made the cake. They put candles on it. When the cake was done, they put it in the oven. They waited for the cake to bake. When it was done, they took it out of the oven. It was the best cake they ever had.
