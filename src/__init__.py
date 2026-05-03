"""
EchoDistill - 基于双向概念蒸馏架构的极速个性化图像生成引擎

EchoDistill 是一款创新性的极速图像生成引擎，具有以下核心特点:

1. 单步扩散模型: 在毫秒级的单步推理中实现高保真图像合成
2. 双向反馈机制: 教师模型与学生模型之间的端到端双向知识流动
3. 共享文本编码器: 统一的文本理解，支持个性化概念植入
4. 对抗性对齐: GAN策略提升生成质量
5. 概念互馈闭环: 个性化概念的持续学习和优化

核心模块:
- models: 核心模型架构
  - text_encoder: 共享文本编码器
  - student_model: 单步扩散学生模型
  - teacher_model: 高质量教师模型
- training: 训练相关模块
  - bidirectional_feedback: 双向反馈机制
  - adversarial_alignment: 对抗性对齐
- train.py: 训练脚本
- inference.py: 推理脚本
- config/config.py: 配置管理

使用示例:
    # 推理
    from src.inference import EchoDistillInference
    
    engine = EchoDistillInference(checkpoint_path="./checkpoints/model.pt")
    images = engine.generate(
        prompt="a beautiful sunset over the ocean",
        num_images=1,
        guidance_scale=3.0
    )
    
    # 训练
    from src.train import EchoDistillTrainer
    from src.config.config import EchoDistillConfig
    
    config = EchoDistillConfig()
    trainer = EchoDistillTrainer(config)
    trainer.train()
"""

__version__ = "1.0.0"
__author__ = "EchoDistill Team"
__description__ = "极速个性化图像生成引擎 - 基于双向概念蒸馏架构"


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
