# 1. MLP

## 神经元

神经网络的基本计算单元，模拟生物神经元，将输入加权求和后通过激活函数输出。

## 权重W

神经元连接输入的参数，用于控制输入的重要性。

## 偏置b

神经元的可调参数，使得输出可以平移，提高模型灵活性。

## 激活函数

非线性函数，让网络可以学习复杂函数，如 ReLU、Sigmoid。

## 前向传播

输入通过网络计算输出的过程。

## 损失函数

衡量预测结果与真实值差距的函数，如 MSE、交叉熵。

## 反向传播

通过链式法则计算梯度以更新网络参数的过程。

## 梯度下降

根据梯度调整权重和偏置以最小化损失函数的优化算法。

## 局限

### 图像 → CNN

MLP不能很好利用图像的空间结构，需要卷积网络。

### 序列 → RNN

MLP无法处理序列信息，需要循环神经网络。

### 长文本 → Transformer

MLP无法捕捉长距离依赖，需要注意力机制。

# 2. CNN

## 卷积核

提取局部特征的滤波器。

## 特征图

卷积运算后的输出。

## 池化

下采样操作，减少计算量并保留主要特征。

## ResNet

残差网络，通过残差连接解决深层网络训练困难。

## U-Net

编码器-解码器结构，常用于图像分割。

## 图像分类

将图像分到不同类别的任务。

## 图像分割

为图像中的每个像素分配标签的任务。

# 3. RNN/LSTM/GRU

## 序列建模

处理时间序列或文本序列数据的能力。

## 隐状态

RNN内部存储历史信息的向量。

## 梯度消失

RNN训练长序列时梯度逐渐变小的问题。

## LSTM

长短期记忆网络，解决长距离依赖问题。

### 输入门

控制新信息写入隐状态。

### 遗忘门

控制旧信息遗忘的比例。

### 输出门

控制输出隐状态的信息量。

## GRU

门控循环单元，LSTM的简化版本，参数更少训练更快。

# 4. Attention

## Query

表示需要关注的信息。

## Key

表示被关注信息的索引或特征。

## Value

被关注的信息本身。

## Self-Attention

序列内部对自身各位置信息加权关注。

## Multi-Head Attention

多个注意力头并行关注不同信息，提升模型表达能力。

# 5. Transformer

## Embedding

将输入词或符号转换成向量。

## Position Encoding

为序列加入位置信息，使模型感知顺序。

## Attention

捕捉序列中不同位置之间的依赖。

## FFN(MLP)

前馈神经网络，对每个位置独立处理。

## Residual

残差连接，缓解梯度消失。

## LayerNorm

层归一化，加快训练并稳定模型。

## Encoder

Transformer编码器层，用于理解输入。

## Decoder

Transformer解码器层，用于生成输出。

# 6. GPT/BERT

## BERT

编码器-only的模型，擅长理解任务。

### Encoder Only

只使用Transformer编码器堆叠。

### 理解任务

如问答、文本分类。

## GPT

解码器-only的生成模型。

### Decoder Only

只使用Transformer解码器堆叠。

### 生成任务

文本生成、续写。

## Token

文本的最小处理单位。

## Context Window

模型一次可以看到的上下文长度。

# 7. LLM训练

## Pretraining

在大规模文本上训练模型获取通用知识。

## Scaling Law

模型越大，数据越多，性能越强的规律。

## SFT

监督微调，使用人工标注数据提升特定任务能力。

## Alignment

让模型行为符合人类期望。

# 8. RLHF & DPO

## RLHF

通过人类反馈进行强化学习。

### Human Feedback

人类对模型输出的评价。

### Reward Model

学习人类偏好并给模型输出打分。

### PPO

强化学习优化算法，用于最大化奖励。

## DPO

直接偏好优化，无需中间奖励模型。

### Chosen

人类选择的优输出。

### Rejected

人类认为不佳的输出。

### Direct Optimization

直接优化模型偏好一致性。

## ORPO

DPO的改进版本。

## KTO

另一种基于偏好的优化方法。

# 9. Alignment

## Helpful

模型应提供有用信息。

## Honest

模型应诚实回答。

## Harmless

模型应避免伤害用户。

## Constitutional AI

模型基于规则进行自我评估和优化。

## RLAIF

AI反馈强化学习，模型使用AI自身反馈优化。

## Reward Hacking

模型利用漏洞最大化奖励的现象，需要防止。

# 10. RAG

## Documents

被检索的文本资料。

## Chunking

将文本拆分为小块方便检索。

## Embedding

将文本块转换为向量。

## Vector DB

存储向量的数据库，用于快速相似度检索。

## Retriever

根据问题从向量数据库检索相关文档。

## LLM

使用语言模型生成答案。

# 11. Reasoning

## CoT

Chain-of-Thought，模型生成思路链来推理。

## Self-Consistency

多次推理结果取一致性，提高准确率。

## ToT

Tree-of-Thought，探索多条思路树进行推理。

## ReAct

结合推理和行动，让模型边思考边执行任务。

## PRM

Process Reward Model，对推理过程而非最终答案评分。

## ORM

Outcome Reward Model，对最终输出评分。

## Test-Time Scaling

增加推理步骤提高推理能力。

# 12. Agent

## Planning

规划任务执行步骤。

## Tool Use

调用外部工具（如搜索、计算器）。

## Memory

保存历史信息辅助决策。

## Reflection

自我评估和纠正错误。

## MCP

Model Context Protocol，统一工具接口标准。

## Multi-Agent

多个Agent协作完成任务。

# 13. MoE

## Experts

专门处理特定类型任务的子模型。

## Router

决定哪个专家被激活。

## Sparse Activation

每次只激活少量专家，降低计算量。

## High Parameter Count

总参数量很大。

## Low Compute Cost

实际推理时计算成本低。

# 14. Multimodal

## Text

处理文本信息。

## Image

处理图像信息。

## Audio

处理语音或声音信息。

## Video

处理视频信息。

## Vision-Language Models

将视觉和文本信息联合处理的模型。

# 15. Future AI

## World Model

理解世界规律，预测事件因果。

## Embodied AI

具身智能，结合感知、推理和行动。

## Robotics

机器人应用，将AI能力用于物理环境。

## AI Scientist

自动科研系统，能够提出假设、实验、分析结果。

## AGI

通用人工智能，能像人类一样学习和完成多种任务。
