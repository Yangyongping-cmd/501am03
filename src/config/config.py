"""
EchoDistill 配置文件
基于双向概念蒸馏架构的极速个性化图像生成引擎
"""

from dataclasses import dataclass, field
from typing import List, Optional, Union


@dataclass
class TextEncoderConfig:
    """共享文本编码器配置"""
    model_name: str = "openai/clip-vit-large-patch14"
    hidden_size: int = 768
    max_length: int = 77
    freeze_encoder: bool = False
    use_lora: bool = True
    lora_rank: int = 8
    lora_alpha: float = 16.0


@dataclass
class StudentModelConfig:
    """单步扩散学生模型配置"""
    image_size: int = 512
    in_channels: int = 4
    out_channels: int = 4
    latent_channels: int = 4
    time_embed_dim: int = 256
    num_res_blocks: int = 2
    attention_resolutions: List[int] = field(default_factory=lambda: [4, 2, 1])
    channel_mult: List[int] = field(default_factory=lambda: [1, 2, 4, 4])
    num_heads: int = 8
    use_spatial_transformer: bool = True
    transformer_depth: int = 1
    context_dim: int = 768
    use_checkpoint: bool = True
    use_fp16: bool = True


@dataclass
class TeacherModelConfig:
    """教师模型配置"""
    model_name: str = "stabilityai/stable-diffusion-xl-base-1.0"
    num_inference_steps: int = 50
    guidance_scale: float = 7.5
    image_size: int = 1024
    freeze_unet: bool = True
    use_lora: bool = False


@dataclass
class AdversarialConfig:
    """对抗性对齐配置"""
    use_gan: bool = True
    gan_type: str = "lsgan"
    disc_model: str = "patchgan"
    disc_in_channels: int = 3
    disc_num_layers: int = 3
    disc_base_channels: int = 64
    adv_weight: float = 0.1
    use_feature_matching: bool = True
    fm_weight: float = 10.0


@dataclass
class BidirectionalFeedbackConfig:
    """双向反馈机制配置"""
    enable_bidirectional: bool = True
    concept_distillation_weight: float = 1.0
    student_to_teacher_weight: float = 0.1
    teacher_to_student_weight: float = 1.0
    use_concept_embedding: bool = True
    concept_embedding_dim: int = 768
    num_concept_tokens: int = 8
    feedback_frequency: int = 100
    use_memory_bank: bool = True
    memory_bank_size: int = 1024


@dataclass
class TrainingConfig:
    """训练配置"""
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 1e-4
    min_learning_rate: float = 1e-6
    warmup_steps: int = 1000
    max_train_steps: int = 100000
    save_steps: int = 5000
    eval_steps: int = 1000
    logging_steps: int = 100
    mixed_precision: str = "fp16"
    gradient_checkpointing: bool = True
    use_ema: bool = True
    ema_decay: float = 0.9999
    seed: int = 42


@dataclass
class DataConfig:
    """数据配置"""
    dataset_name: Optional[str] = None
    train_data_dir: Optional[str] = None
    resolution: int = 512
    center_crop: bool = True
    random_flip: bool = True
    dataloader_num_workers: int = 4
    pin_memory: bool = True


@dataclass
class InferenceConfig:
    """推理配置"""
    image_size: int = 512
    guidance_scale: float = 3.0
    num_inference_steps: int = 1
    use_ema: bool = True
    use_fp16: bool = True
    seed: int = -1


@dataclass
class EchoDistillConfig:
    """EchoDistill 全局配置"""
    text_encoder: TextEncoderConfig = field(default_factory=TextEncoderConfig)
    student_model: StudentModelConfig = field(default_factory=StudentModelConfig)
    teacher_model: TeacherModelConfig = field(default_factory=TeacherModelConfig)
    adversarial: AdversarialConfig = field(default_factory=AdversarialConfig)
    bidirectional_feedback: BidirectionalFeedbackConfig = field(default_factory=BidirectionalFeedbackConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    
    output_dir: str = "./outputs"
    cache_dir: Optional[str] = None
    resume_from_checkpoint: Optional[str] = None
    
    def to_dict(self):
        """转换为字典"""
        import dataclasses
        return dataclasses.asdict(self)
    
    @classmethod
    def from_dict(cls, config_dict):
        """从字典加载"""
        from dataclasses import fields
        
        config = cls()
        for field in fields(config):
            if field.name in config_dict:
                field_value = config_dict[field.name]
                if hasattr(field.type, "__dataclass_fields__"):
                    setattr(config, field.name, field.type(**field_value))
                else:
                    setattr(config, field.name, field_value)
        return config
    
    def save(self, filepath: str):
        """保存配置到文件"""
        import json
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
    
    @classmethod
    def load(cls, filepath: str):
        """从文件加载配置"""
        import json
        with open(filepath, 'r', encoding='utf-8') as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)
