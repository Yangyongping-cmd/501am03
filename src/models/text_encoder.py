"""
共享文本编码器模块
支持LoRA微调、概念嵌入和个性化定制
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Dict, Union, Tuple
from dataclasses import dataclass

try:
    from transformers import CLIPTextModel, CLIPTokenizer
    from peft import LoraConfig, get_peft_model
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


@dataclass
class TextEncoderOutput:
    """文本编码器输出"""
    last_hidden_state: torch.Tensor
    pooler_output: torch.Tensor
    concept_embeddings: Optional[torch.Tensor] = None
    attention_mask: Optional[torch.Tensor] = None


class ConceptEmbedding(nn.Module):
    """
    概念嵌入模块
    用于个性化植入全新的抽象概念
    """
    
    def __init__(
        self,
        embedding_dim: int = 768,
        num_concept_tokens: int = 8,
        max_concepts: int = 100
    ):
        super().__init__()
        
        self.embedding_dim = embedding_dim
        self.num_concept_tokens = num_concept_tokens
        self.max_concepts = max_concepts
        
        self.concept_embeddings = nn.ParameterDict()
        self.concept_names = {}
        
        self._default_concept = nn.Parameter(
            torch.randn(num_concept_tokens, embedding_dim) * 0.02
        )
    
    def add_concept(self, concept_name: str, initial_embedding: Optional[torch.Tensor] = None):
        """添加新概念"""
        if concept_name in self.concept_embeddings:
            return
        
        if initial_embedding is None:
            initial_embedding = self._default_concept.clone().detach()
        else:
            if initial_embedding.shape != (self.num_concept_tokens, self.embedding_dim):
                raise ValueError(
                    f"概念嵌入形状应为 ({self.num_concept_tokens}, {self.embedding_dim}), "
                    f"实际为 {initial_embedding.shape}"
                )
        
        self.concept_embeddings[concept_name] = nn.Parameter(initial_embedding)
        self.concept_names[concept_name] = len(self.concept_names)
    
    def get_concept_embedding(self, concept_name: str) -> torch.Tensor:
        """获取概念嵌入"""
        if concept_name not in self.concept_embeddings:
            return self._default_concept
        return self.concept_embeddings[concept_name]
    
    def get_all_concepts(self) -> Dict[str, torch.Tensor]:
        """获取所有概念"""
        return {name: emb for name, emb in self.concept_embeddings.items()}
    
    def forward(
        self,
        concept_names: Optional[List[str]] = None,
        batch_size: int = 1
    ) -> Optional[torch.Tensor]:
        """
        前向传播
        返回概念嵌入张量，形状为 (batch_size, num_concepts * num_tokens, embedding_dim)
        """
        if concept_names is None or len(concept_names) == 0:
            return None
        
        concept_embeds = []
        for concept_name in concept_names:
            embed = self.get_concept_embedding(concept_name)
            concept_embeds.append(embed)
        
        if len(concept_embeds) == 0:
            return None
        
        combined_embed = torch.cat(concept_embeds, dim=0)
        combined_embed = combined_embed.unsqueeze(0).expand(batch_size, -1, -1)
        
        return combined_embed


class LoRATextEncoder(nn.Module):
    """
    支持LoRA微调的文本编码器
    """
    
    def __init__(
        self,
        base_model: nn.Module,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.05,
        target_modules: Optional[List[str]] = None
    ):
        super().__init__()
        
        if target_modules is None:
            target_modules = ["q_proj", "v_proj"]
        
        self.base_model = base_model
        
        if HAS_TRANSFORMERS:
            lora_config = LoraConfig(
                r=lora_rank,
                lora_alpha=lora_alpha,
                target_modules=target_modules,
                lora_dropout=lora_dropout,
                bias="none",
            )
            self.lora_model = get_peft_model(base_model, lora_config)
        else:
            self.lora_model = base_model
    
    def forward(self, *args, **kwargs):
        return self.lora_model(*args, **kwargs)
    
    def save_lora_weights(self, path: str):
        """保存LoRA权重"""
        if hasattr(self.lora_model, 'save_pretrained'):
            self.lora_model.save_pretrained(path)
    
    def load_lora_weights(self, path: str):
        """加载LoRA权重"""
        if HAS_TRANSFORMERS and hasattr(self.lora_model, 'load_adapter'):
            self.lora_model.load_adapter(path)


class SharedTextEncoder(nn.Module):
    """
    共享文本编码器
    - 被教师模型和学生模型共享
    - 支持LoRA微调
    - 支持概念嵌入
    - 支持个性化定制
    """
    
    def __init__(
        self,
        model_name: str = "openai/clip-vit-large-patch14",
        hidden_size: int = 768,
        max_length: int = 77,
        use_lora: bool = True,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        use_concept_embedding: bool = True,
        concept_embedding_dim: int = 768,
        num_concept_tokens: int = 8,
        freeze_encoder: bool = False
    ):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.max_length = max_length
        self.use_lora = use_lora
        self.use_concept_embedding = use_concept_embedding
        self.freeze_encoder = freeze_encoder
        
        if HAS_TRANSFORMERS:
            self.tokenizer = CLIPTokenizer.from_pretrained(model_name)
            self.text_encoder = CLIPTextModel.from_pretrained(model_name)
            
            if use_lora:
                self.text_encoder = LoRATextEncoder(
                    self.text_encoder,
                    lora_rank=lora_rank,
                    lora_alpha=lora_alpha
                )
        else:
            self.tokenizer = None
            self.text_encoder = nn.Identity()
        
        if use_concept_embedding:
            self.concept_embedding = ConceptEmbedding(
                embedding_dim=concept_embedding_dim,
                num_concept_tokens=num_concept_tokens
            )
        else:
            self.concept_embedding = None
        
        if freeze_encoder:
            self._freeze_encoder()
        
        self._projection = nn.Linear(hidden_size, hidden_size)
    
    def _freeze_encoder(self):
        """冻结基础编码器"""
        for param in self.text_encoder.parameters():
            param.requires_grad = False
        
        if self.use_lora and hasattr(self.text_encoder, 'lora_model'):
            for name, param in self.text_encoder.named_parameters():
                if 'lora' in name.lower():
                    param.requires_grad = True
    
    def tokenize(
        self,
        texts: Union[str, List[str]],
        padding: str = "max_length",
        truncation: bool = True,
        return_tensors: str = "pt"
    ) -> Dict[str, torch.Tensor]:
        """文本分词"""
        if self.tokenizer is None:
            raise RuntimeError("Tokenizer not available. Please install transformers.")
        
        if isinstance(texts, str):
            texts = [texts]
        
        return self.tokenizer(
            texts,
            padding=padding,
            truncation=truncation,
            max_length=self.max_length,
            return_tensors=return_tensors
        )
    
    def encode_text(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        concept_names: Optional[List[str]] = None,
        output_hidden_states: bool = False
    ) -> TextEncoderOutput:
        """
        编码文本
        """
        if self.tokenizer is None:
            batch_size = input_ids.shape[0]
            dummy_embed = torch.randn(
                batch_size, self.max_length, self.hidden_size,
                device=input_ids.device
            )
            dummy_pooler = torch.randn(
                batch_size, self.hidden_size,
                device=input_ids.device
            )
            return TextEncoderOutput(
                last_hidden_state=dummy_embed,
                pooler_output=dummy_pooler
            )
        
        outputs = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=output_hidden_states,
            return_dict=True
        )
        
        last_hidden_state = outputs.last_hidden_state
        pooler_output = outputs.pooler_output
        
        last_hidden_state = self._projection(last_hidden_state)
        
        concept_embeddings = None
        if self.concept_embedding is not None and concept_names is not None:
            concept_embeddings = self.concept_embedding(
                concept_names=concept_names,
                batch_size=input_ids.shape[0]
            )
            
            if concept_embeddings is not None:
                last_hidden_state = self._inject_concepts(
                    last_hidden_state,
                    concept_embeddings,
                    attention_mask
                )
        
        return TextEncoderOutput(
            last_hidden_state=last_hidden_state,
            pooler_output=pooler_output,
            concept_embeddings=concept_embeddings,
            attention_mask=attention_mask
        )
    
    def _inject_concepts(
        self,
        text_embeddings: torch.Tensor,
        concept_embeddings: torch.Tensor,
        attention_mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """
        将概念嵌入注入文本嵌入
        使用注意力机制进行融合
        """
        batch_size, seq_len, hidden_dim = text_embeddings.shape
        
        combined = torch.cat([text_embeddings, concept_embeddings], dim=1)
        
        attn_weights = torch.matmul(combined, combined.transpose(-1, -2)) / (hidden_dim ** 0.5)
        attn_weights = torch.softmax(attn_weights, dim=-1)
        
        attended = torch.matmul(attn_weights, combined)
        
        return attended[:, :seq_len, :] + text_embeddings
    
    def add_concept(self, concept_name: str, initial_embedding: Optional[torch.Tensor] = None):
        """添加个性化概念"""
        if self.concept_embedding is None:
            raise RuntimeError("Concept embedding is not enabled")
        
        self.concept_embedding.add_concept(concept_name, initial_embedding)
    
    def forward(
        self,
        texts: Optional[Union[str, List[str]]] = None,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        concept_names: Optional[List[str]] = None,
        **kwargs
    ) -> TextEncoderOutput:
        """
        前向传播
        """
        if input_ids is None:
            if texts is None:
                raise ValueError("Either texts or input_ids must be provided")
            
            tokenized = self.tokenize(texts)
            input_ids = tokenized['input_ids']
            attention_mask = tokenized.get('attention_mask')
        
        return self.encode_text(
            input_ids=input_ids,
            attention_mask=attention_mask,
            concept_names=concept_names,
            **kwargs
        )
