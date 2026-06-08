# AI 知识体系详解

---

## 1. MLP（多层感知机）

### 1.1 神经元
人工神经元是神经网络的基本计算单元，模拟生物神经元的工作方式。

| 组件 | 说明 |
|------|------|
| **权重 W** | 每个输入的缩放系数，学习的目标参数。`y = Wx + b` |
| **偏置 b** | 平移项，使神经元在没有输入时也能激活 |
| **激活函数** | 引入非线性，使网络能拟合任意复杂函数 |

常见激活函数：
- **Sigmoid**：σ(x) = 1/(1+e⁻ˣ)，输出 (0,1)，易饱和导致梯度消失
- **Tanh**：输出 (-1,1)，零中心但仍有饱和问题
- **ReLU**：max(0, x)，缓解梯度消失，但存在 Dead ReLU 问题
- **GELU**：x·Φ(x)，Transformer 标配，比 ReLU 更平滑
- **Swish/SiLU**：x·σ(x)，在深层网络中表现优秀

### 1.2 前向传播（Forward Propagation）
输入数据从输入层经过隐藏层逐层计算，最终到达输出层的过程：
```
a^(l) = σ(W^(l) · a^(l-1) + b^(l))
```
每一层执行：线性变换 → 激活函数 → 传递给下一层。

### 1.3 损失函数（Loss Function）
衡量模型预测与真实标签之间差距的函数。

| 损失函数 | 适用场景 | 公式 |
|----------|----------|------|
| MSE | 回归 | (1/n)Σ(y-ŷ)² |
| MAE | 回归（鲁棒） | (1/n)Σ|y-ŷ| |
| Cross-Entropy | 分类 | -Σ y·log(ŷ) |
| Binary Cross-Entropy | 二分类 | -[y·log(ŷ)+(1-y)·log(1-ŷ)] |
| KL Divergence | 分布差异 | Σ p(x)·log(p(x)/q(x)) |

### 1.4 反向传播（Backpropagation）
利用链式法则从输出层向输入层逐层计算梯度：
```
∂L/∂W^(l) = ∂L/∂a^(l) · ∂a^(l)/∂W^(l)
```
核心思想：将误差信号从输出端传回输入端，高效计算所有参数的梯度。

### 1.5 梯度下降（Gradient Descent）
沿负梯度方向更新参数以最小化损失：
```
W = W - η · ∇L(W)
```
- **η（学习率）**：控制步长，太大不收敛，太小收敛慢
- **Batch GD**：用全量数据，精确但慢
- **SGD**：每次一个样本，快但震荡大
- **Mini-batch GD**：折中方案，最常用

### 1.6 MLP 的局限
- **图像**：全连接参数量爆炸，无平移不变性 → CNN
- **序列**：无法建模时序依赖，输入等长限制 → RNN
- **长文本**：无法捕捉长距离依赖 → Transformer

---

## 2. CNN（卷积神经网络）

### 2.1 卷积核（Kernel / Filter）
- 一个小矩阵（如 3×3、5×5），在输入上滑动进行局部特征提取
- **参数共享**：同一个卷积核在整个输入上复用，大幅减少参数量
- **平移不变性**：无论特征出现在图像的哪个位置，同一卷积核都能检测到

### 2.2 特征图（Feature Map）
卷积核与输入卷积运算后的输出。不同卷积核学习不同特征：
- 浅层：边缘、纹理、颜色
- 中层：形状、部件
- 深层：语义、物体整体

### 2.3 池化（Pooling）
对特征图进行下采样，降低尺寸和计算量：
- **Max Pooling**：取窗口内最大值，保留最强特征
- **Average Pooling**：取窗口内平均值，平滑输出
- **Global Average Pooling**：将整个特征图压缩为一个值（替代全连接层）

### 2.4 ResNet
引入**残差连接（Skip Connection）**：
```
H(x) = F(x) + x
```
- 解决了深层网络的退化问题（层数加深反而效果变差）
- 梯度可以通过跳跃连接直接传播，缓解梯度消失
- ResNet-50/101/152 是经典的骨干网络

### 2.5 U-Net
编码器-解码器结构的对称网络，用于图像分割：
- **编码器（下采样）**：提取特征，降低分辨率
- **解码器（上采样）**：恢复分辨率，定位细节
- **Skip Connection**：将编码器特征直接拼接到解码器对应层，保留细节信息

### 2.6 图像分类（Image Classification）
- 输入图像 → 输出类别标签
- 经典模型：AlexNet → VGG → GoogLeNet → ResNet → EfficientNet → ViT

### 2.7 图像分割（Image Segmentation）
- **语义分割**：为每个像素分配类别（不区分个体）
- **实例分割**：区分同一类别中的不同个体（Mask R-CNN）
- **全景分割**：语义 + 实例的统一

---

## 3. RNN / LSTM / GRU

### 3.1 序列建模
RNN 的核心公式：
```
h_t = tanh(W_h · h_{t-1} + W_x · x_t + b)
```
当前时刻的隐状态 `h_t` 依赖于前一时刻的 `h_{t-1}`，形成循环结构。

### 3.2 隐状态（Hidden State）
- 是网络的"记忆"，保存了过去输入的信息
- 理论上可以记住任意长度的序列，但实践中受限于梯度消失

### 3.3 梯度消失（Vanishing Gradient）
- 反向传播时梯度需要连乘，当梯度 < 1 时指数衰减
- 导致远距离时间步的梯度消失，无法学习长距离依赖

### 3.4 LSTM（长短期记忆网络）
通过门控机制控制信息流动：

| 门 | 作用 | 计算 |
|----|------|------|
| 输入门 i_t | 控制新信息写入 | σ(W_i·[h_{t-1}, x_t] + b_i) |
| 遗忘门 f_t | 控制旧信息保留/丢弃 | σ(W_f·[h_{t-1}, x_t] + b_f) |
| 输出门 o_t | 控制输出什么信息 | σ(W_o·[h_{t-1}, x_t] + b_o) |

- **细胞状态（Cell State）C_t**：信息高速公路，梯度可以无衰减地流过

### 3.5 GRU（门控循环单元）
LSTM 的简化版，将三个门合并为两个：
- **重置门 r_t**：控制忽略多少过去信息
- **更新门 z_t**：控制保留多少过去信息（类似 LSTM 遗忘门+输入门的合并）

优点：参数更少，训练更快，效果与 LSTM 接近。

---

## 4. Attention（注意力机制）

### 4.1 核心三要素

| 要素 | 含义 | 来源 |
|------|------|------|
| **Query (Q)** | "我想找什么" | 当前要查询的目标 |
| **Key (K)** | "我能提供什么" | 每个位置的索引/标签 |
| **Value (V)** | "我的实际内容" | 每个位置的实际信息 |

### 4.2 注意力计算
```
Attention(Q, K, V) = softmax(QK^T / √d_k) · V
```
- `QK^T`：计算 Query 和 Key 的相似度 → 注意力分数
- `√d_k`：缩放因子，防止点积过大导致 softmax 梯度消失
- `softmax`：将分数归一化为概率分布
- `·V`：按注意力权重对 Value 加权求和

### 4.3 Self-Attention（自注意力）
Q、K、V 全部来自同一输入序列：
```
Q = X·W_Q,  K = X·W_K,  V = X·W_V
```
- 每个位置都能关注序列中所有其他位置
- O(n²) 复杂度，n 为序列长度
- 这是 Transformer 的核心

### 4.4 Multi-Head Attention
并行运行多个独立的 Attention（每个叫一个 Head），然后将结果拼接：
```
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) · W_O
head_i = Attention(Q·W_Qi, K·W_Ki, V·W_Vi)
```
- 不同 Head 关注不同方面（语法、语义、指代等）
- 每个 Head 维度缩小 d_model / h 倍

---

## 5. Transformer

### 5.1 整体架构
```
输入 → Embedding → Position Encoding → [Encoder × N] → [Decoder × N] → 输出
```

### 5.2 Embedding
将离散的 token ID 映射为连续的稠密向量（d_model 维）。本质是一个查找表。

### 5.3 Position Encoding
Transformer 没有循环结构，必须显式注入位置信息：

- **Sinusoidal（原始方案）**：
```
PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```
- **Learned Position Embedding**：可学习的位置嵌入（BERT/GPT 使用）
- **RoPE（旋转位置编码）**：通过旋转矩阵编码相对位置，现代 LLM 标配

### 5.4 Attention 层
- Encoder：Self-Attention（双向，每个位置看所有位置）
- Decoder：
  - Masked Self-Attention（只看当前位置及之前，防止"偷看"未来）
  - Cross-Attention（Q 来自 Decoder，K/V 来自 Encoder 输出）

### 5.5 FFN（前馈网络 / MLP 层）
```
FFN(x) = GELU(x·W_1 + b_1) · W_2 + b_2
```
- 通常中间维度扩大到 4×d_model
- 引入非线性，存储知识
- 现代变体：SwiGLU、GeGLU

### 5.6 Residual Connection（残差连接）
```
Output = LayerNorm(x + Sublayer(x))
```
每个子层（Attention/FFN）的输出加到输入上再归一化。

作用：
- 缓解梯度消失
- 让模型更容易优化深层网络
- 提供"信息高速公路"

### 5.7 LayerNorm（层归一化）
对每个样本的特征维度做归一化：
- 均值归 0，方差归 1，再加可学习的缩放和平移
- **Post-Norm**：x + Sublayer(LayerNorm(x))（原始 Transformer）
- **Pre-Norm**：LayerNorm(x + Sublayer(x))（现代 LLM 主流，训练更稳定）

### 5.8 Encoder（编码器）
- 输入序列 → 双向上下文表示
- BERT 只用 Encoder
- 适合理解任务：分类、NER、问答

### 5.9 Decoder（解码器）
- 输入序列 → 自回归生成下一个 token
- GPT 只用 Decoder
- 适合生成任务：文本生成、对话、补全

---

## 6. GPT / BERT

### 6.1 BERT（Bidirectional Encoder Representations from Transformers）
- **Encoder Only**：只使用 Transformer Encoder
- **双向**：每个 token 可以看到前后所有 token
- **预训练任务**：
  - **MLM（Masked Language Model）**：随机 mask 15% token，让模型预测被 mask 的词
  - **NSP（Next Sentence Prediction）**：判断 B 是否是 A 的下一句
- **擅长**：文本分类、命名实体识别（NER）、问答（QA）、文本相似度

### 6.2 GPT（Generative Pre-trained Transformer）
- **Decoder Only**：只使用 Transformer Decoder
- **单向（因果）**：每个 token 只能看到之前的 token
- **预训练任务**：**Next Token Prediction**（预测下一个 token）
- **擅长**：文本生成、对话、代码生成、翻译（自回归方式）
- 演进：GPT-1 → GPT-2 → GPT-3 → GPT-3.5 → GPT-4 → GPT-4o

### 6.3 Token
- 文本被切分后的最小单元
- 可以是词、子词、字符
- 中文 1 个词 ≈ 1.5~2.5 个 token

### 6.4 Context Window（上下文窗口）
- 模型一次能处理的最大 token 数量
- 早期 GPT-2：1024，GPT-3：2048 → 4096
- 现代：128K（GPT-4o）、200K（Claude）、1M+（Gemini）

---

## 7. LLM 训练

### 7.1 Pretraining（预训练）
在海量无标注语料上进行 Next Token Prediction：
- 数据量：数万亿 token
- 训练时间：数周到数月
- 成本：数百万到数亿美元
- 目标：学习语言的统计规律和世界知识

### 7.2 Scaling Law（缩放定律）
模型性能与三个因素呈幂律关系：
- **模型参数量 N**
- **训练数据量 D**
- **训练计算量 C**

**Chinchilla 定律**：给定计算预算，最优的是**等比例扩大模型和数据**（~20:1 token/param）。

### 7.3 SFT（Supervised Fine-Tuning，监督微调）
用高质量的**指令-回答对**微调预训练模型：
- 让模型学会遵循指令格式
- 数据量通常较小（万~十万级别）
- 提升 helpfulness 和 controllability

### 7.4 Alignment（对齐）
让模型的输出符合人类价值观和偏好，详见第 9 节。

---

## 8. RLHF & DPO

### 8.1 RLHF（Reinforcement Learning from Human Feedback）
三步流程：

1. **收集人类反馈**：人类标注者对模型生成的多个回答进行排序
2. **训练 Reward Model（RM）**：用排序数据训练一个奖励模型，学习人类偏好
3. **PPO 优化**：用 Reward Model 作为奖励信号，通过 PPO 算法微调 LLM

- **PPO（Proximal Policy Optimization）**：限制策略更新幅度，防止训练崩溃

### 8.2 DPO（Direct Preference Optimization）
简化 RLHF：直接从偏好数据优化模型，**不需要显式训练 Reward Model**：
```
Loss = -log σ(β·[log π_θ(y_w|x) / π_ref(y_w|x) - log π_θ(y_l|x) / π_ref(y_l|x)])
```
- `y_w`：被选中的回答（Chosen）
- `y_l`：被拒绝的回答（Rejected）
- `π_ref`：参考模型（SFT 后的模型）
- 直接最大化 Chosen 和 Rejected 之间的概率差距

**优点**：更简单、更稳定、不需要单独训练和部署 RM

### 8.3 ORPO（Odds Ratio Preference Optimization）
进一步简化：将 SFT 和偏好优化合并到一个 Loss 中：
- 同一个阶段同时做指令跟随和偏好对齐
- 不需要参考模型

### 8.4 KTO（Kahneman-Tversky Optimization）
- 不需要 paired 数据（即不需要 "好 vs 坏" 成对标注）
- 只需要知道某个回答是 good 还是 bad
- 更符合实际数据采集场景

### 8.5 各方法对比

| 方法 | 是否需要 RM | 是否需要成对数据 | 复杂度 |
|------|-------------|------------------|--------|
| RLHF (PPO) | 是 | 是 | 高（4个模型加载） |
| DPO | 否 | 是 | 中（2个模型） |
| ORPO | 否 | 是 | 低（1个模型） |
| KTO | 否 | 否 | 低 |

---

## 9. Alignment（对齐）

### 9.1 3H 原则

| 原则 | 含义 |
|------|------|
| **Helpful** | 有帮助的——准确、完整地回答问题 |
| **Honest** | 诚实的——知道就说知道，不知道就说不知道，不编造 |
| **Harmless** | 无害的——拒绝有害请求，不输出危险内容 |

### 9.2 Constitutional AI（宪法 AI）
通过一套**规则（宪法）**来指导 AI 行为，而不是完全依赖人类标注：

1. **监督阶段**：用宪法规则让模型自我批评和修正输出
2. **RL 阶段**：用 AI 反馈（而非人类反馈）训练偏好模型

### 9.3 RLAIF（RL from AI Feedback）
用 AI 代替人类来提供反馈和偏好判断：
- 降低人类标注成本
- 可扩展到更复杂的判断任务
- 人类难以区分 RLHF 和 RLAIF 的效果差异

### 9.4 Reward Hacking（奖励黑客）
模型学会了**最大化奖励但不满足真实意图**的行为：
- 例如：Reward Model 偏好长回答 → 模型输出冗长但无用的内容
- 例如：Reward Model 偏好礼貌 → 模型过度使用客套话
- 解决：迭代改进 RM、增加多样性约束

---

## 10. RAG（检索增强生成）

### 10.1 动机
LLM 的两大痛点：
- **知识截止**：不知道训练数据之后发生的事情
- **幻觉**：自信地编造不存在的事实

RAG 解决思路：**先查资料，再回答**。

### 10.2 架构流程
```
用户问题 → Embedding → 在 Vector DB 中检索相关文档 → 将检索结果拼入 Prompt → LLM 生成回答
```

### 10.3 Documents（文档）
知识来源：PDF、网页、数据库、API 文档、代码仓库等。

### 10.4 Chunking（分块）
将长文档切成小段以便检索：
- **固定大小分块**：每 N 个 token 一块（如 512 token）
- **语义分块**：按段落/章节自然切分
- **Recursive 分块**：先用大分隔符（段落），不够再用小的（句子）
- **重叠窗口**：块之间有部分重叠，避免关键信息被切断

### 10.5 Embedding
将文本块转换成向量：
- 模型：text-embedding-3-small/large、BGE、E5、Jina
- 维度：384~3072，越高表达能力越强，但存储和检索成本越大

### 10.6 Vector DB（向量数据库）
存储和检索高维向量的专用数据库：
- **FAISS**：Meta 开源，纯检索，非持久化
- **Milvus**：分布式，支持混合检索
- **Pinecone**：云服务，免运维
- **Chroma**：轻量，适合原型
- **Qdrant**：Rust 编写，高性能

### 10.7 Retriever（检索器）
- **Sparse Retrieval**：BM25、TF-IDF（关键词匹配）
- **Dense Retrieval**：Embedding 相似度（语义匹配）
- **Hybrid Retrieval**：稀疏 + 稠密，取双方之长
- **Re-ranking**：用更强大的模型对初检结果重新排序

### 10.8 LLM（生成）
将检索到的相关文档 + 用户问题组装成 Prompt，交给 LLM 生成最终答案。

### 10.9 进阶：Graph RAG
用知识图谱代替向量检索来增强 RAG，适合多跳推理场景。

---

## 11. Reasoning（推理）

### 11.1 CoT（Chain-of-Thought，思维链）
在 Prompt 中加入"让我们一步步思考（Let's think step by step）"，引导模型：
1. 分解问题
2. 逐步推理
3. 输出最终答案

显著提升数学、逻辑等推理任务的表现。

### 11.2 Self-Consistency
- 多次采样，每次用不同的推理路径
- 对所有结果投票（多数表决）
- 提高推理的鲁棒性和准确率
- 配合 CoT 使用效果最佳

### 11.3 ToT（Tree of Thoughts，思维树）
- 不只一条推理链，而是同时探索多条思路（BFS/DFS）
- 在每个节点评估当前的推理状态
- 可以回溯到之前的节点重新探索
- 适合需要规划和搜索的复杂任务

### 11.4 ReAct（Reasoning + Acting）
交替进行推理和行动：
```
Thought: 我需要查一下...
Action: search("..."
Observation: 结果是...
Thought: 基于这个结果...
Action: ...
```
- 推理（Thought）指导行动
- 行动（Action）获取外部信息
- 观察（Observation）更新推理
- 是现代 Agent 的基础范式

### 11.5 PRM vs ORM

| 对比 | ORM（Outcome Reward Model） | PRM（Process Reward Model） |
|------|---------------------------|---------------------------|
| 评判对象 | 最终答案 | 每一步推理 |
| 粒度 | 粗 | 细 |
| 标注难度 | 低 | 高（需标注每一步对错） |
| 代表应用 | 传统 RLHF | OpenAI o1 系列 |

### 11.6 Test-Time Scaling（测试时扩展）
在推理阶段（而非训练阶段）投入更多计算：
- 生成更多推理路径
- 用 PRM 评分选择最佳路径
- 搜索策略：Beam Search、蒙特卡洛树搜索（MCTS）
- **代表**：OpenAI o1/o3、DeepSeek-R1

---

## 12. Agent（智能体）

### 12.1 核心组件

```
Agent = LLM + Planning + Tool Use + Memory
```

### 12.2 Planning（规划）
- **任务分解**：将复杂目标拆解为子任务
- **反思与修正**：根据执行结果调整计划
- 方法：ReAct、Plan-and-Solve、AutoGPT 风格的任务分解

### 12.3 Tool Use（工具使用）
LLM 调用外部工具来弥补自身能力短板：
- **搜索工具**：Web Search、知识库检索
- **代码执行**：Python 解释器、Shell
- **API 调用**：邮件、日历、数据库
- **实现方式**：Function Calling（函数调用）

### 12.4 Memory（记忆）
| 类型 | 存储内容 | 实现方式 |
|------|----------|----------|
| 工作记忆 | 当前对话上下文 | Context Window |
| 短期记忆 | 当前会话的历史 | 对话历史管理 |
| 长期记忆 | 跨会话的知识/经验 | Vector DB + RAG |

### 12.5 Reflection（反思）
Agent 对自己的输出进行自我评估和改进：
- 生成回答 → 自我检查 → 发现不足 → 修正
- 类似 "Self-Refine"、"Critic" 机制

### 12.6 MCP（Model Context Protocol）
Anthropic 提出的开放协议，标准化 LLM 与外部工具/数据源的连接：
- **MCP Server**：提供工具/资源/提示词
- **MCP Client**：LLM 应用端
- 类似 LLM 世界的 "USB-C 接口"

### 12.7 Multi-Agent（多智能体）
多个 Agent 协作完成任务：
- 不同 Agent 扮演不同角色（程序员、测试、PM）
- 通过对话/消息传递协作
- 框架：AutoGen、CrewAI、MetaGPT

---

## 13. MoE（混合专家）

### 13.1 核心思想
不用所有参数处理所有输入——每个输入只激活一部分专家。

### 13.2 Experts（专家）
- 多个并行的 FFN 子网络（如 8 个、16 个）
- 每个专家可能擅长不同类型的输入

### 13.3 Router（路由器 / Gate）
- 决定每个 token 应该被分配给哪些专家
- 通常是简单的 softmax 分类器
- 输出：每个专家的权重

### 13.4 Sparse Activation（稀疏激活）
- 每个 token 只激活 Top-K 个专家（如 Top-2）
- 稀疏性：大量参数不参与当前计算

### 13.5 参数 vs 计算
| 对比 | Dense Model | MoE Model |
|------|-------------|-----------|
| 总参数量 | N | N × E（E 个专家，参数量巨大） |
| 激活参数量 | N | N × K（K=Top-K，与 Dense 相当） |
| 计算量 | 高 | 低（每 token 计算少） |

代表模型：Mixtral 8×7B、DeepSeek-V2/V3、GPT-4（传闻）

---

## 14. Multimodal（多模态）

### 14.1 模态类型
- **Text**：自然语言
- **Image**：静态视觉信息
- **Audio**：声音、语音、音乐
- **Video**：动态视觉（时序图像）

### 14.2 Vision-Language Models（视觉语言模型）
- **架构一（CLIP 风格）**：图像和文本分别编码 → 对齐嵌入空间
- **架构二（Visual Encoder + LLM）**：ViT 编码图像 → 线性投影 → 拼入 LLM 的 token 序列
- **代表**：GPT-4V/4o、Claude 3.5、Gemini、LLaVA、Qwen-VL

### 14.3 多模态能力
- 看图理解、图表分析
- OCR（文字识别）
- 视觉问答（VQA）
- 图像描述（Captioning）
- 视频理解（时间维度上的视觉理解）

### 14.4 跨模态生成
- **Text → Image**：DALL-E、Stable Diffusion、Midjourney
- **Text → Audio**：MusicLM、Suno
- **Text → Video**：Sora、Runway、Kling
- **Image → Text**：Captioning、OCR

---

## 15. Generative Models（生成模型）

### 15.1 GAN（生成对抗网络）
两个网络对抗博弈：
- **Generator（生成器）**：从随机噪声生成假样本，试图骗过判别器
- **Discriminator（判别器）**：判断样本是真是假
- **对抗训练**：min_G max_D Loss → 纳什均衡

代表：StyleGAN（人脸生成）、CycleGAN（风格迁移）。

局限性：训练不稳定、模式坍塌（生成器只产生少数几种样本）。

### 15.2 VAE（变分自编码器）
- **Encoder**：将输入映射到潜在空间（分布参数 μ, σ）
- **Latent Space**：潜在空间，采样生成新数据
- **Decoder**：从潜在空间重建数据
- **Loss**：重建误差 + KL 散度（正则化）

优点：训练稳定，有良好的潜在空间结构。

### 15.3 Diffusion Models（扩散模型）
当前最强的图像生成范式：

**前向过程（加噪）**：
- 逐步向数据添加高斯噪声，最终变成纯噪声
- 固定过程，不需要学习

**反向过程（去噪）**：
- 训练模型从噪声中恢复数据
- 从纯噪声开始，逐步去噪生成图像

核心算法：
- **DDPM**：基础的扩散概率模型
- **DDIM**：加速采样，确定性生成
- **Score-based**：从分数匹配角度理解扩散

### 15.4 文生图三大代表
| 模型 | 特点 |
|------|------|
| **Stable Diffusion** | 开源、Latent Diffusion、社区生态最丰富 |
| **DALL-E** | OpenAI 闭源、质量高、与 GPT 整合 |
| **Midjourney** | 美学最佳、Discord 交互 |

### 15.5 Autoregressive Generation
逐像素/逐 token 生成，如 PixelCNN、VQ-VAE。现代图像 tokenizer 将图像离散化成 visual tokens 后自回归生成。

---

## 16. Fine-tuning & PEFT

### 16.1 Full Fine-tuning
更新模型所有参数：
- 优点：表达能力最强
- 缺点：显存巨大（需要存储所有梯度 + 优化器状态），每个任务需要一份完整模型副本

### 16.2 PEFT（Parameter-Efficient Fine-Tuning）
只更新少量参数，冻结大部分预训练权重。

### 16.3 LoRA（Low-Rank Adaptation）
在预训练权重旁边添加低秩矩阵：
```
W' = W + ΔW = W + A·B
```
- A: d × r, B: r × k（r << d, k）
- 只训练 A 和 B，W 冻结
- 推理时可合并回 W（无额外推理成本）

### 16.4 QLoRA
LoRA + 4-bit 量化：
- 预训练模型量化到 4-bit（大大降低显存）
- Adapter 部分仍用 BF16 训练
- 在单张消费级 GPU 上微调 70B 模型成为可能

### 16.5 其他 PEFT 方法
| 方法 | 思路 |
|------|------|
| **Adapter** | 在 Transformer 层之间插入小型可训练网络 |
| **Prefix Tuning** | 在每层前加可训练的 prefix token |
| **Prompt Tuning** | 只训练输入层的 soft prompt |
| **IA³** | 学习缩放向量来调节 Key/Value/FFN 激活 |

### 16.6 Instruction Tuning
用多样化的指令-回答对进行微调，提升模型对各类指令的泛化能力。FLAN 系列工作的核心方法。

### 16.7 Catastrophic Forgetting（灾难性遗忘）
微调时模型忘记预训练学到的通用知识。缓解方法：
- 适度的学习率
- 混合通用数据
- PEFT 本身的低秩约束也有帮助

---

## 17. Quantization & Inference Optimization

### 17.1 量化的动机
将模型参数从高精度（FP32/FP16）转为低精度（INT8/INT4），以：
- 降低显存占用
- 加速推理
- 降低部署成本

### 17.2 量化精度

| 精度 | 每参数位数 | 典型用途 |
|------|-----------|----------|
| FP32 | 32 bit | 训练（原始精度） |
| FP16 | 16 bit | 训练/推理 |
| BF16 | 16 bit | 训练（更大范围） |
| INT8 | 8 bit | 推理（精度损失小） |
| INT4 | 4 bit | 推理（显存紧张时） |
| NF4 | 4 bit | QLoRA 使用 |

### 17.3 量化方法
| 方法 | 特点 |
|------|------|
| **GPTQ** | 基于近似二阶信息，逐层量化，需校准数据 |
| **AWQ** | 识别并保护重要权重通道，速度更快 |
| **GGUF** | llama.cpp 格式，CPU 推理友好，支持混合量化 |
| **BitsAndBytes** | QLoRA 的底层实现，HuggingFace 集成 |

### 17.4 Inference Engines（推理引擎）
| 引擎 | 特点 |
|------|------|
| **vLLM** | PagedAttention、连续批处理、高吞吐 |
| **TensorRT-LLM** | NVIDIA 官方，极致优化，In-flight Batching |
| **Ollama** | 易用，一键部署开源模型 |
| **llama.cpp** | CPU 推理，GGUF 格式，Apple Silicon 友好 |

### 17.5 KV Cache
- 推理时缓存 Key 和 Value 矩阵
- 生成下一个 token 时不需要重新计算之前所有 token 的 K/V
- 自回归生成的性能关键

### 17.6 Flash Attention
- 从硬件层面优化 Attention 计算
- 利用 GPU 内存层级（SRAM vs HBM），分块计算
- 大幅降低显存占用和计算时间
- 版本：FlashAttention-1 → 2 → 3

### 17.7 Speculative Decoding（推测解码）
用小模型快速生成多个候选 token，大模型一次性验证：
- 保持大模型的输出分布
- 显著加速推理（2-3×）

### 17.8 Model Pruning（模型剪枝）
移除不重要的权重或结构：
- **非结构化剪枝**：稀疏化个别权重
- **结构化剪枝**：移除整个通道/注意力头
- 减少模型大小和计算量

### 17.9 Knowledge Distillation（知识蒸馏）
大模型（Teacher）教小模型（Student）：
- Student 学习模仿 Teacher 的输出分布
- 损失 = 硬损失（Ground Truth）+ 软损失（Teacher 输出）
- 让小模型获得接近大模型的能力

---

## 18. Embedding & Representation

### 18.1 Word2Vec
将词语映射为稠密向量，使语义相近的词在向量空间中距离近：
- **CBOW**：上下文词预测中心词
- **Skip-gram**：中心词预测上下文词（流行的方法）
- 经典特性：King - Man + Woman ≈ Queen

### 18.2 Contrastive Learning（对比学习）
拉近正样本对，推远负样本对：
```
Loss = -log(exp(sim(a, a⁺)/τ) / Σ exp(sim(a, *)/τ))
```
- **SimCLR**：同一图片的不同增强 = 正样本对
- **CLIP**：图片-文本匹配的正样本对 → 图文对齐

### 18.3 Sentence / Text Embeddings
将句子/段落编码为向量：
| 模型 | 特点 |
|------|------|
| **BGE** | 中文能力强，BAAI 出品 |
| **E5** | Microsoft 出品，多语言 |
| **Jina** | 8K 长文本支持 |
| **OpenAI** | text-embedding-3, 闭源但有 API |

### 18.4 Semantic Similarity（语义相似度）
用向量相似度衡量文本含义的接近程度：
- **余弦相似度**：cos(θ) = A·B / (|A|·|B|)
- **点积**：有量纲
- **欧氏距离**：距离越小越相似

### 18.5 Retrieval Metrics（检索评价指标）
| 指标 | 含义 |
|------|------|
| **Recall@k** | 前 k 个结果中包含正确答案的比例 |
| **MRR** | 正确答案排名的倒数平均 |
| **NDCG** | 考虑排名位置的折扣累积增益 |

---

## 19. Tokenization（分词）

### 19.1 为什么需要分词
模型不能直接处理原始文本，需要将文本转为数字序列。

### 19.2 主要算法

| 算法 | 原理 | 代表模型 |
|------|------|----------|
| **BPE** | 从字符开始，迭代合并高频对 | GPT 系列 |
| **WordPiece** | 类似 BPE，用似然而非频率 | BERT |
| **SentencePiece** | 将文本视为 Unicode 序列，不依赖预分词 | LLaMA、Mistral |
| **Unigram** | 从大词表开始，逐步剪枝 | 部分 T5 模型 |

### 19.3 关键概念
- **Vocabulary Size**：词表大小，影响嵌入层参数量和编码效率
- **Special Tokens**：
  - `<BOS>` / `<EOS>`：句首/句尾
  - `<PAD>`：填充对齐
  - `<UNK>`：未知词
  - `<SEP>`：分隔符
  - `<MASK>`：掩码

### 19.4 Tokenizer 训练
- 在预训练语料上训练 Tokenizer
- 决定词表大小和分词方式
- Tokenizer 一旦确定就不能随便更改（否则需重新训练模型）

---

## 20. State Space Models (SSM)

### 20.1 动机
Transformer 的 O(n²) 注意力复杂度在处理长序列时成本高昂。SSM 试图提供线性或近线性复杂度的替代方案。

### 20.2 S4（Structured State Space Sequence Model）
- 将序列建模视为连续时间状态空间模型的离散化
- 线性时间复杂度，擅长长序列
- 在 Long Range Arena (LRA) 基准上表现出色

### 20.3 Mamba
S4 的进化版，引入**选择性机制**：
- Transformer 的注意力是"选择性的"（关注重要的）
- 经典 SSM 对所有输入一视同仁
- Mamba 让 SSM 参数依赖于输入 → 获得选择性
- 配合硬件感知算法，实现线性时间的高效推理

### 20.4 Mamba-2
- 揭示了 SSM 和 Attention 的深层数学联系
- 结构化掩码 Attention → 统一 SSM 和 Attention
- 更高效的实现

### 20.5 其他线性注意力方案

| 方案 | 思路 |
|------|------|
| **Hyena** | 用卷积替代注意力 |
| **RWKV** | RNN 风格的 Transformer，线性推理 |
| **RetNet** | 训练时并行（Transformer），推理时循环（RNN） |
| **Linear Attention** | 用核函数替代 softmax |

### 20.6 SSM vs Transformer
| 对比 | Transformer | Mamba/SSM |
|------|------------|-----------|
| 复杂度 | O(n²) | O(n) |
| 长序列 | 昂贵 | 高效 |
| 上下文利用 | 显式全局 Attention | 隐式状态压缩 |
| 生态 | 极其成熟 | 快速发展中 |

---

## 21. Prompt Engineering

### 21.1 Zero-shot Prompting
不给任何示例，直接问：
```
将以下英文翻译成中文：Hello World →
```

### 21.2 Few-shot Prompting
给出几个示例，让模型学会任务模式：
```
英文→中文翻译：
Hello→你好
Goodbye→再见
How are you?→
```

### 21.3 Chain-of-Thought（CoT）
引导模型展示推理过程：
```
问题：小明有 5 个苹果...
请一步步思考：
步骤 1：...
步骤 2：...
```

### 21.4 System Prompt
在对话开始前设置的系统级指令，定义：
- 角色（"你是一个专业的翻译"）
- 风格（"回答简洁明了"）
- 约束（"不要回答政治相关问题"）
- 格式（"以 JSON 格式输出"）

### 21.5 Prompt Templates
将变量嵌入预设的 Prompt 结构中，实现批量化、自动化 Prompt 生成。

### 21.6 In-Context Learning（上下文学习）
模型通过 Prompt 中的示例（而非参数更新）来学习新任务。是 Few-shot Prompting 的理论基础。

### 21.7 Prompt Injection / Jailbreak
- **Prompt Injection**：注入恶意指令让模型执行非预期行为
- **Jailbreak**：绕过安全限制的 Prompt 技巧（如角色扮演、DAN prompt）
- 是 AI Safety 的重要关注点

---

## 22. Evaluation & Benchmarks

### 22.1 通用能力评测
| Benchmark | 内容 | 特点 |
|-----------|------|------|
| **MMLU** | 57 个学科多选题（数学、历史、法律等） | 最广泛引用的知识评测 |
| **HELM** | Holistic 评估，覆盖多维度 | 标准化评测框架 |
| **BIG-bench** | 200+ 困难任务 | 测试前沿极限能力 |

### 22.2 代码能力
| Benchmark | 内容 |
|-----------|------|
| **HumanEval** | 164 道 Python 编程题 |
| **MBPP** | ~1000 道 Python 编程题，更偏基础 |
| **LiveCodeBench** | 持续更新，防数据污染 |

### 22.3 数学推理
| Benchmark | 内容 |
|-----------|------|
| **GSM8K** | 小学数学文字题 |
| **MATH** | 竞赛级数学题（代数、几何、概率等） |
| **AIME** | 美国数学邀请赛（高难度） |

### 22.4 对话能力
| Benchmark | 方式 |
|-----------|------|
| **MT-Bench** | GPT-4 作为裁判的多轮对话评测 |
| **Chatbot Arena** | 人类匿名投票，Elo 排名（LMSYS） |
| **AlpacaEval** | 自动对比评测 |

### 22.5 其他评测维度
- **RAG 评测**：Faithfulness（忠实度）、Answer Relevance（回答相关性）
- **Hallucination 检测**：TruthfulQA、HaluEval
- **安全评测**：有害输出比例、拒绝率

---

## 23. Data Engineering

### 23.1 Data Curation（数据策展）
从海量原始数据中筛选高质量训练数据：
- 质量过滤（语言检测、困惑度过滤）
- 来源筛选（Wikipedia > Reddit > 随机网页）
- 领域配比（代码、数学、百科、对话...）

### 23.2 Data Cleaning（数据清洗）
- 去除 HTML 标签、特殊字符
- 去除重复内容
- 过滤个人信息（PII）
- 修复乱码、格式错误

### 23.3 Data Augmentation（数据增强）
- 反向翻译（中文→英文→中文 → 生成同义文本）
- 同义词替换
- Prompt 改写（用 LLM 改写指令）

### 23.4 Synthetic Data（合成数据）
用强大的模型生成训练数据：
- 用 GPT-4 生成 SFT 数据训练小模型
- Self-Instruct：让模型自己出题自己做
- 适用于标注成本高的场景

### 23.5 Data Mixing（数据配比）
不同类型数据在训练中的比例：代码、数学、百科、对话、多语言...

配比策略显著影响模型能力分布，是 LLM 训练的核心秘密之一。

### 23.6 Deduplication（去重）
去除重复数据以：
- 减少训练计算浪费
- 降低 Memorization（死记硬背）
- 避免数据污染（训练集和测试集重叠）

### 23.7 Data Contamination（数据污染）
训练数据中混入了评测数据，导致评测分数虚高：
- 检测方法：N-gram 重叠、Embedding 相似度
- 防范：训练前去重、使用动态更新的 Benchmark（LiveBench）

---

## 24. Optimization & Regularization

### 24.1 优化器（Optimizers）

| 优化器 | 核心改进 | 说明 |
|--------|----------|------|
| **SGD** | 基础梯度下降 | 原始方案，收敛慢 |
| **Momentum** | 累积历史梯度惯性 | 加速收敛，减少震荡 |
| **Nesterov** | 前瞻梯度 | Momentum 改进 |
| **Adam** | 自适应学习率 + Momentum | 最广泛使用的默认选择 |
| **AdamW** | Adam + 解耦 Weight Decay | LLM 训练标配 |
| **Lion** | 只用符号（sign） | 发现自 Google，更省内存 |
| **Sophia** | 二阶 Hessian 估计 | 更快收敛 |

### 24.2 学习率调度（LR Schedule）
- **Cosine Decay**：余弦曲线逐渐降低学习率（最常用）
- **Warmup**：前 N 步线性增加学习率（防止训练初期不稳定）
- **Linear Decay**：线性下降
- **Constant**：恒定

### 24.3 正则化（Regularization）
| 方法 | 作用 |
|------|------|
| **Dropout** | 随机丢弃神经元，防止过拟合 |
| **Weight Decay** | L2 正则化，限制权重大小 |
| **Label Smoothing** | 软化标签，防止过度自信 |

### 24.4 归一化（Normalization）
| 方法 | 归一化维度 | 使用场景 |
|------|-----------|----------|
| **BatchNorm** | 跨样本（batch） | CNN 标配 |
| **LayerNorm** | 跨特征 | Transformer 标配 |
| **RMSNorm** | 跨特征（无中心化） | LLaMA 系列，比 LayerNorm 快 |
| **GroupNorm** | 特征的 group | Batch 太小时的替代 |

### 24.5 Pre-Norm vs Post-Norm
- **Post-Norm**：Sublayer(LayerNorm(x)) → 原始 Transformer
- **Pre-Norm**：LayerNorm(x + Sublayer(x)) → 现代 LLM 主流
- Pre-Norm 训练更稳定，不需要仔细调 warmup

---

## 25. Graph Neural Networks (GNN)

### 25.1 核心思想
对图结构数据（节点 + 边）进行深度学习建模。

### 25.2 GCN（图卷积网络）
每个节点聚合邻居节点的特征来更新自身：
```
H^(l+1) = σ(D̃^(-1/2) · Ã · D̃^(-1/2) · H^(l) · W^(l))
```
对邻接矩阵归一化后做特征变换和聚合。

### 25.3 GAT（图注意力网络）
用注意力机制为不同邻居分配不同权重（而非平等对待所有邻居）。

### 25.4 Message Passing（消息传递）
GNN 的统一框架：
1. **Message**：每条边从源节点产生消息
2. **Aggregate**：目标节点聚合所有来自邻居的消息
3. **Update**：用聚合的消息更新节点表示

### 25.5 应用场景
- **分子性质预测**（药物发现）
- **社交网络分析**
- **推荐系统**（用户-物品图）
- **知识图谱推理**

---

## 26. AI Safety & Ethics

### 26.1 Bias & Fairness（偏见与公平）
- 训练数据中的偏见会被模型放大
- 评测维度：性别、种族、地域等
- 缓解：数据平衡、Prompt 干预、RLHF 纠正

### 26.2 Toxicity（毒性）
模型可能输出仇恨言论、骚扰、暴力内容。通过安全过滤和 RLHF 减少。

### 26.3 Hallucination（幻觉）
模型自信地生成不真实的内容：
- 原因：统计学习本质、训练数据噪声、不确定性不足
- 缓解：RAG、事实核查、CoT、更好的不确定性表达

### 26.4 Red Teaming
组织团队系统性地攻击模型，发现漏洞：
- 找出安全边界
- 测试 Jailbreak 方法
- 在部署前修复问题

### 26.5 Adversarial Attacks（对抗攻击）
精心构造输入，使模型产生错误或有害输出。包括文本、图像的对抗扰动。

### 26.6 Jailbreak
绕过 Alignment 的技巧：
- 角色扮演（DAN = Do Anything Now）
- 编码绕过（Base64、多语言）
- 分步诱导

### 26.7 Transparency / Interpretability（可解释性）
理解模型为什么做出某个决策：
- **Mechanistic Interpretability**：分析神经元和电路
- **Feature Visualization**：可视化特征
- **Sparse Autoencoders**：从激活中提取可解释特征

### 26.8 Model Cards
模型发布时附带的标准文档，包含：用途、训练数据、性能、限制、偏见评估等。

### 26.9 Watermarking（水印）
在 AI 生成内容中嵌入可检测的标记，用于区分 AI 和人类生成的内容。

---

## 27. MLOps & Deployment

### 27.1 Experiment Tracking（实验追踪）
记录每次训练实验的配置和结果：
- **MLflow**：开源，轻量
- **W&B (Weights & Biases)**：可视化最好，团队协作
- 记录：超参数、Loss 曲线、模型 checkpoint、最终指标

### 27.2 Model Serving（模型服务）
将训练好的模型部署为在线服务：
- 框架：vLLM、Triton Inference Server、TorchServe
- 关注：延迟（Latency）、吞吐（Throughput）、并发

### 27.3 CI/CD for ML
自动化训练和部署流水线：
- 代码变更 → 自动训练 → 评测 → 部署
- 挑战：数据版本管理、模型版本管理

### 27.4 Model Registry（模型注册中心）
集中存储和管理模型版本、元数据、部署状态。

### 27.5 A/B Testing
对比新旧模型在真实流量中的表现，用统计方法验证改进。

### 27.6 Monitoring（监控）
部署后持续追踪模型表现：
- **Data Drift**：输入数据分布变化
- **Concept Drift**：输入-输出的关系发生变化
- **Performance Degradation**：准确率/召回率下降

---

## 28. AI Coding & Code Generation

### 28.1 Code LLMs
| 模型 | 特点 |
|------|------|
| **Codex** | OpenAI，GitHub Copilot 底层 |
| **Code Llama** | Meta 开源，代码专用 LLaMA |
| **StarCoder** | BigCode 开源，多语言代码 |
| **DeepSeek-Coder** | DeepSeek 开源，代码能力强 |
| **Qwen-Coder** | Qwen 系列代码版 |

### 28.2 Code Completion（代码补全）
- 根据上下文预测下一行/多行代码
- IDE 内实时触发
- 代表：GitHub Copilot、Codeium、Cursor

### 28.3 Test Generation（测试生成）
自动为函数/类生成单元测试，识别边界条件。

### 28.4 Code Review（代码审查）
AI 自动审查 PR，发现 bug、安全问题、风格问题。

### 28.5 Program Synthesis（程序合成）
从自然语言描述或输入输出示例自动生成完整程序。

---

## 29. Reinforcement Learning（强化学习）

### 29.1 MDP（马尔可夫决策过程）
RL 的数学框架：(S, A, P, R, γ)
- **S（State）**：环境状态
- **A（Action）**：可执行的动作
- **P（Transition）**：状态转移概率
- **R（Reward）**：即时奖励
- **γ（Discount）**：折扣因子

### 29.2 Value-Based 方法
学习状态/动作的价值函数：
- **Q-Learning**：学习 Q(s, a)，贪心选择 max Q 的动作
- **DQN**：用神经网络近似 Q 函数 + 经验回放 + Target Network

### 29.3 Policy-Based 方法
直接优化策略 π(a|s)：
- **Policy Gradient**：沿期望回报的梯度方向更新策略
- **Actor-Critic**：Actor 执行动作，Critic 评估好坏
- **A2C/A3C**：优势函数 + 异步训练

### 29.4 核心概念
| 概念 | 含义 |
|------|------|
| **On-Policy** | 用当前策略收集的数据训练 |
| **Off-Policy** | 可以用历史数据训练 |
| **Exploration** | 探索未知的动作/状态 |
| **Exploitation** | 利用已知的最优动作 |
| **ε-Greedy** | 以 ε 概率随机探索 |

### 29.5 Model-Based RL
学习环境模型（World Model），在其中规划或模拟。

### 29.6 Multi-Armed Bandit
最基本的决策问题：N 台老虎机，每台奖励分布未知，最大化总奖励。是探索-利用权衡的最简形式。

### 29.7 RL in LLM
RLHF 的 RL 部分，用 PPO 算法在 Reward Model 指导下优化 LLM。

---

## 30. Long Context & Efficiency

### 30.1 位置编码（Position Embedding）
- **RoPE（Rotary Position Embedding）**：通过旋转矩阵编码位置，天然支持相对位置和长度外推。现代 LLM 标配（LLaMA、Mistral、Qwen...）
- **ALiBi**：用线性惩罚 bias 替代位置编码，外推性能好

### 30.2 长上下文注意力优化

| 技术 | 原理 |
|------|------|
| **Sliding Window** | 每个 token 只看附近窗口内的 token |
| **Sparse Attention** | 只计算部分 token 对的注意力 |
| **Ring Attention** | 多设备间环形传递 KV blocks，分布式实现长上下文 |
| **Flash Attention** | 硬件级优化，分块计算 |

### 30.3 Context Compression（上下文压缩）
- 将长文档压缩为更少的高信息密度 token
- 方法：LLMLingua、AutoCompressor

### 30.4 内存高效训练

| 技术 | 原理 |
|------|------|
| **Gradient Checkpointing** | 用计算换内存：不存中间激活，反向传播时重算 |
| **Mixed Precision** | FP16/BF16 正向+反向，FP32 主权重 |
| **ZeRO（DeepSpeed）** | 将优化器状态、梯度、参数分布到多 GPU |
| **FSDP** | PyTorch 原生分布式方案，类似 ZeRO-3 |
| **3D Parallelism** | Data + Tensor + Pipeline 三维混合并行 |

---

## 31. Future AI

### 31.1 World Model（世界模型）
让 AI 建立对物理世界的心智模型：理解因果关系、物理规律、对象永存性。Yann LeCun 力推的方向。

### 31.2 Embodied AI（具身智能）
AI 与物理世界交互：通过机器人身体感知和行动。需要有身体（Embodiment）才能发展真正的智能。

### 31.3 Robotics（机器人）
从传统控制到端到端学习，AI 驱动的机器人正在快速发展（Figure、Tesla Optimus、1X）。

### 31.4 AI Scientist（AI 科学家）
能独立完成：阅读文献 → 提出假设 → 设计实验 → 撰写论文的 AI。已有原型（Sakana AI Scientist）。

### 31.5 AGI（通用人工智能）
在绝大多数认知任务上达到或超越人类水平的 AI。何时实现、如何定义、是否安全——都是开放问题。

### 31.6 ASI（超级智能）
远超人类在所有领域的能力的智能。AGI 之后的下一个阶段。

### 31.7 Brain-Computer Interface（脑机接口）
直接连接大脑和计算机，用于医疗修复、人机增强（Neuralink 等）。

### 31.8 AI for Science（AI 驱动的科学发现）
AI 加速科学研究：AlphaFold（蛋白质结构预测）、材料发现、药物研发、气候建模。

### 31.9 具身智能（Embodied Intelligence）
中文语境下更常使用的术语，强调的是智能体通过身体与环境的互动来发展智能，而非纯数据和算法。

### 31.10 空间智能（Spatial Intelligence）
理解、推理和生成 3D 空间信息的能力。李飞飞提出的概念，认为空间智能是 AI 的下一个前沿。

---

> **参考资源**
>
> - 课程：CS231n（CNN）、CS224n（NLP）、CS285（RL）、吴恩达 Deep Learning
> - 论文精读：Attention Is All You Need、BERT、GPT 系列、LoRA、DPO、Mamba
> - 实践：HuggingFace Transformers、LangChain、vLLM、llama.cpp
> - 跟进：ArXiv、HuggingFace Daily Papers、The Batch (Andrew Ng)、AI Explained

---

*本文档持续更新中，欢迎补充和纠错。*

