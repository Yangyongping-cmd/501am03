"""
EchoDistill v2.0 - 动态拓扑神经图灵机 (DT-NTM)

基于"动态拓扑神经图灵机"架构的极速个性化图像生成引擎

核心创新:
1. 动态拓扑神经图灵机 (DT-NTM): 剥离固定的ResnetBlock与硬编码时间步
2. GNN-DARTS: 基于图神经网络的可微分架构搜索，动态生成卷积核参数
3. QA-SGD优化器: 量子退火启发式随机梯度下降，注入量子隧穿效应跳出局部最优
4. 概念蒸馏反馈环: 实时计算KL散度作为奖励信号，驱动拓扑演化

真正实现从抽象概念到具体工程的全自动创造性转化

核心模块:
- models: 核心模型架构
  - text_encoder: 共享文本编码器
  - student_model: 单步扩散学生模型
  - teacher_model: 高质量教师模型
- dynamic_topology: 动态拓扑模块
  - neural_turing_machine: 动态拓扑神经图灵机核心
  - gnn_darts: 基于GNN的可微分架构搜索
  - dynamic_kernel: 动态卷积核生成器
- optim: 优化器模块
  - qa_sgd: 量子退火启发式SGD优化器
- rl: 强化学习模块
  - concept_distillation_feedback: 概念蒸馏反馈环
- training: 训练相关模块
  - bidirectional_feedback: 双向反馈机制
  - adversarial_alignment: 对抗性对齐
- train.py: 训练脚本
- inference.py: 推理脚本
- train_dynamic.py: 动态拓扑训练脚本
- inference_dynamic.py: 动态拓扑推理脚本
- config/config.py: 配置管理

使用示例:
    # 动态拓扑推理
    from src.inference_dynamic import DTNTMInference
    
    engine = DTNTMInference(checkpoint_path="./checkpoints/dynamic_model.pt")
    images = engine.generate(
        prompt="a beautiful sunset over the ocean",
        num_images=1
    )
    
    # 动态拓扑训练
    from src.train_dynamic import DTNTMTrainer
    from src.dynamic_topology.neural_turing_machine import DTNTMConfig
    
    config = DTNTMConfig()
    trainer = DTNTMTrainer(config)
    trainer.train()
"""

__version__ = "2.0.0"
__author__ = "EchoDistill Team"
__description__ = "动态拓扑神经图灵机 - 从抽象概念到具体工程的全自动创造性转化"


from src.config.config import (
    EchoDistillConfig,
    TextEncoderConfig,
    StudentModelConfig,
    TeacherModelConfig,
    AdversarialConfig,
    BidirectionalFeedbackConfig,
    TrainingConfig,
    DataConfig,
    InferenceConfig
)

__all__ = [
    "EchoDistillConfig",
    "TextEncoderConfig",
    "StudentModelConfig",
    "TeacherModelConfig",
    "AdversarialConfig",
    "BidirectionalFeedbackConfig",
    "TrainingConfig",
    "DataConfig",
    "InferenceConfig",
    "__version__",
    "__author__",
    "__description__"
]
