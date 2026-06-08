# AI课程知识导图（Mind Map）

## 1. MLP
- 神经元
  - 权重W
  - 偏置b
  - 激活函数
- 前向传播
- 损失函数
- 反向传播
- 梯度下降
- 局限
  - 图像 → CNN
  - 序列 → RNN
  - 长文本 → Transformer

## 2. CNN
- 卷积核
- 特征图
- 池化
- ResNet
- U-Net
- 图像分类
- 图像分割

## 3. RNN/LSTM/GRU
- 序列建模
- 隐状态
- 梯度消失
- LSTM
  - 输入门
  - 遗忘门
  - 输出门
- GRU

## 4. Attention
- Query
- Key
- Value
- Self-Attention
- Multi-Head Attention

## 5. Transformer
- Embedding
- Position Encoding
- Attention
- FFN(MLP)
- Residual
- LayerNorm
- Encoder
- Decoder

## 6. GPT/BERT
- BERT
  - Encoder Only
  - 理解任务
- GPT
  - Decoder Only
  - 生成任务
- Token
- Context Window

## 7. LLM训练
- Pretraining
- Scaling Law
- SFT
- Alignment

## 8. RLHF & DPO
- RLHF
  - Human Feedback
  - Reward Model
  - PPO
- DPO
  - Chosen
  - Rejected
  - Direct Optimization
- ORPO
- KTO

## 9. Alignment
- Helpful
- Honest
- Harmless
- Constitutional AI
- RLAIF
- Reward Hacking

## 10. RAG
- Documents
- Chunking
- Embedding
- Vector DB
- Retriever
- LLM

## 11. Reasoning
- CoT
- Self-Consistency
- ToT
- ReAct
- PRM
- ORM
- Test-Time Scaling

## 12. Agent
- Planning
- Tool Use
- Memory
- Reflection
- MCP
- Multi-Agent

## 13. MoE
- Experts
- Router
- Sparse Activation
- High Parameter Count
- Low Compute Cost

## 14. Multimodal
- Text
- Image
- Audio
- Video
- Vision-Language Models

## 15. Generative Models
- GAN
  - Generator
  - Discriminator
  - Adversarial Training
- VAE
  - Encoder
  - Decoder
  - Latent Space
- Diffusion Models
  - Forward Process (加噪)
  - Reverse Process (去噪)
  - DDPM
  - Stable Diffusion
  - DALL-E
  - Midjourney
- Autoregressive Generation
  - PixelCNN
  - VQ-VAE

## 16. Fine-tuning & PEFT
- Full Fine-tuning
- Parameter-Efficient Fine-Tuning (PEFT)
  - LoRA / QLoRA
  - Adapter
  - Prefix Tuning
  - Prompt Tuning
  - IA³
- Instruction Tuning
- Catastrophic Forgetting

## 17. Model Quantization & Inference Optimization
- Quantization
  - INT8 / INT4
  - GPTQ
  - AWQ
  - GGUF / GGML
- Inference Engines
  - vLLM
  - TensorRT-LLM
  - Ollama
- KV Cache
- Flash Attention
- Speculative Decoding
- Model Pruning
- Knowledge Distillation
  - Teacher Model
  - Student Model

## 18. Embedding & Representation
- Word2Vec
  - CBOW
  - Skip-gram
- Contrastive Learning
  - SimCLR
  - CLIP
- Sentence Embeddings
- Text Embeddings
  - BGE
  - E5
- Semantic Similarity
- Retrieval Metrics
  - Recall@k
  - MRR
  - NDCG

## 19. Tokenization
- BPE (Byte Pair Encoding)
- WordPiece
- SentencePiece
- Unigram
- Tokenizer Training
- Vocabulary Size
- Special Tokens

## 20. State Space Models (SSM)
- S4 (Structured State Space)
- Mamba
- Mamba-2
- Linear Attention
- Hyena
- RWKV
- vs Transformer

## 21. Prompt Engineering
- Zero-shot Prompting
- Few-shot Prompting
- Chain-of-Thought (CoT)
- System Prompt
- Prompt Templates
- In-Context Learning
- Prompt Injection / Jailbreak

## 22. Evaluation & Benchmarks
- 通用能力
  - MMLU
  - HELM
  - BIG-bench
- 代码能力
  - HumanEval
  - MBPP
- 数学推理
  - GSM8K
  - MATH
- 对话能力
  - MT-Bench
  - Chatbot Arena (LMSYS)
- RAG评测
- Hallucination检测

## 23. Data Engineering
- Data Curation
- Data Cleaning
- Data Augmentation
- Synthetic Data
- Data Mixing
- Deduplication
- Tokenization Quality
- Data Contamination

## 24. Optimization & Regularization
- Optimizers
  - SGD
  - Momentum
  - Adam / AdamW
  - Lion
  - Sophia
- Learning Rate Schedule
  - Cosine Decay
  - Warmup
  - Linear Decay
- Regularization
  - Dropout
  - Weight Decay
  - Label Smoothing
- Normalization
  - BatchNorm
  - LayerNorm
  - RMSNorm
  - GroupNorm
  - Pre-Norm vs Post-Norm

## 25. Graph Neural Networks (GNN)
- GCN
- GAT
- Message Passing
- Node Embedding
- Graph Classification
- Applications

## 26. AI Safety & Ethics
- Bias & Fairness
- Toxicity
- Hallucination
- Red Teaming
- Adversarial Attacks
- Jailbreak
- AI Alignment
- Transparency / Interpretability
- Model Cards
- Watermarking

## 27. MLOps & Deployment
- Experiment Tracking
  - MLflow
  - W&B
- Model Serving
- CI/CD for ML
- Model Registry
- A/B Testing
- Monitoring
  - Drift Detection
  - Data Drift
  - Concept Drift

## 28. AI Coding & Code Generation
- Code LLMs
  - Codex
  - Code Llama
  - StarCoder
  - DeepSeek-Coder
- Code Completion
- Test Generation
- Code Review
- Program Synthesis

## 29. Reinforcement Learning
- Markov Decision Process (MDP)
- Value-Based
  - Q-Learning
  - DQN
- Policy-Based
  - Policy Gradient
  - Actor-Critic
  - A3C / A2C
- Model-Based RL
- Exploration vs Exploitation
- Multi-Armed Bandit
- RL in LLM (RLHF)

## 30. Long Context & Efficiency
- RoPE (Rotary Position Embedding)
- ALiBi
- Sliding Window Attention
- Sparse Attention
- Ring Attention
- Context Compression
- Memory Efficient Training
  - Gradient Checkpointing
  - Mixed Precision (FP16/BF16)
  - ZeRO (DeepSpeed)
  - FSDP

## 31. Future AI
- World Model
- Embodied AI
- Robotics
- AI Scientist
- AGI
- ASI
- Brain-Computer Interface
- AI for Science
- 具身智能
- 空间智能
