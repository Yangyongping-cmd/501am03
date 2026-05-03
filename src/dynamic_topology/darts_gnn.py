"""
可微分架构搜索（DARTS）模块
基于图神经网络的动态拓扑神经图灵机核心
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Dict, Union, Tuple, Callable
from dataclasses import dataclass
import math


@dataclass
class ArchitectureGenotype:
    """架构基因型"""
    normal_edges: List[Tuple[str, int, int]]
    reduce_edges: List[Tuple[str, int, int]]
    normal_concat: List[int]
    reduce_concat: List[int]


class GraphNeuralNetworkCell(nn.Module):
    """
    图神经网络单元
    用于建模架构拓扑的节点和边
    """
    
    def __init__(
        self,
        node_embed_dim: int = 64,
        edge_embed_dim: int = 64,
        hidden_dim: int = 128,
        num_layers: int = 3
    ):
        super().__init__()
        
        self.node_embed_dim = node_embed_dim
        self.edge_embed_dim = edge_embed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.node_encoder = nn.Sequential(
            nn.Linear(node_embed_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim)
        )
        
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_embed_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim)
        )
        
        self.gnn_layers = nn.ModuleList([
            GATConvLayer(hidden_dim, num_heads=4)
            for _ in range(num_layers)
        ])
        
        self.node_classifier = nn.Linear(hidden_dim, node_embed_dim)
        self.edge_classifier = nn.Linear(hidden_dim * 3, 1)
    
    def forward(
        self,
        node_embeddings: torch.Tensor,
        edge_embeddings: torch.Tensor,
        adjacency_matrix: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            node_embeddings: (num_nodes, node_embed_dim)
            edge_embeddings: (num_nodes, num_nodes, edge_embed_dim)
            adjacency_matrix: (num_nodes, num_nodes)
        
        Returns:
            更新后的节点嵌入和边权重
        """
        num_nodes = node_embeddings.shape[0]
        
        node_h = self.node_encoder(node_embeddings)
        
        for gnn_layer in self.gnn_layers:
            node_h = gnn_layer(node_h, adjacency_matrix)
        
        updated_nodes = self.node_classifier(node_h)
        
        edge_weights = []
        for i in range(num_nodes):
            for j in range(num_nodes):
                if i == j:
                    continue
                edge_feature = torch.cat([
                    node_h[i], node_h[j], 
                    self.edge_encoder(edge_embeddings[i, j].unsqueeze(0)).squeeze(0)
                ])
                edge_weights.append(self.edge_classifier(edge_feature))
        
        edge_weights = torch.stack(edge_weights)
        edge_weights = edge_weights.reshape(num_nodes, num_nodes - 1)
        
        return updated_nodes, edge_weights


class GATConvLayer(nn.Module):
    """
    图注意力卷积层
    """
    
    def __init__(self, hidden_dim: int, num_heads: int = 4):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        
        self.W_q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W_k = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W_v = nn.Linear(hidden_dim, hidden_dim, bias=False)
        
        self.attn_proj = nn.Linear(2 * self.head_dim, 1, bias=False)
        
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
    
    def forward(
        self,
        node_features: torch.Tensor,
        adjacency_matrix: torch.Tensor
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            node_features: (num_nodes, hidden_dim)
            adjacency_matrix: (num_nodes, num_nodes)
        """
        num_nodes = node_features.shape[0]
        
        Q = self.W_q(node_features).reshape(num_nodes, self.num_heads, self.head_dim)
        K = self.W_k(node_features).reshape(num_nodes, self.num_heads, self.head_dim)
        V = self.W_v(node_features).reshape(num_nodes, self.num_heads, self.head_dim)
        
        attn_scores = []
        for i in range(num_nodes):
            node_scores = []
            for j in range(num_nodes):
                if adjacency_matrix[i, j] > 0:
                    q_k = torch.cat([Q[i], K[j]], dim=-1)
                    score = self.attn_proj(q_k)
                    node_scores.append(score)
                else:
                    node_scores.append(torch.tensor(-1e9, device=node_features.device))
            attn_scores.append(torch.stack(node_scores))
        
        attn_scores = torch.stack(attn_scores).reshape(num_nodes, num_nodes, self.num_heads)
        attn_scores = attn_scores.permute(2, 0, 1)
        attn_probs = F.softmax(attn_scores, dim=-1)
        
        out = []
        for head in range(self.num_heads):
            head_out = attn_probs[head] @ V[:, head, :]
            out.append(head_out)
        
        out = torch.stack(out, dim=1).reshape(num_nodes, -1)
        out = self.out_proj(out)
        
        return self.norm(out + node_features)


class DynamicArchitectureSearch(nn.Module):
    """
    可微分架构搜索（DARTS）
    基于输入语义动态生成网络拓扑
    """
    
    PRIMITIVES = [
        'none',
        'max_pool_3x3',
        'avg_pool_3x3',
        'skip_connect',
        'sep_conv_3x3',
        'sep_conv_5x5',
        'dil_conv_3x3',
        'dil_conv_5x5',
        'global_avg_pool',
        'global_max_pool',
    ]
    
    def __init__(
        self,
        num_nodes: int = 4,
        node_embed_dim: int = 64,
        edge_embed_dim: int = 64,
        hidden_dim: int = 128,
        context_dim: int = 768,
        num_cells: int = 8
    ):
        super().__init__()
        
        self.num_nodes = num_nodes
        self.num_cells = num_cells
        self.context_dim = context_dim
        
        self.initial_nodes = num_nodes
        self.k = num_nodes
        
        self.context_proj = nn.Sequential(
            nn.Linear(context_dim, hidden_dim * 2),
            nn.GELU(),
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )
        
        self.node_init = nn.Parameter(torch.randn(num_nodes, node_embed_dim) * 0.02)
        self.edge_init = nn.Parameter(torch.randn(num_nodes, num_nodes, edge_embed_dim) * 0.02)
        
        self.gnn_cell = GraphNeuralNetworkCell(
            node_embed_dim=node_embed_dim,
            edge_embed_dim=edge_embed_dim,
            hidden_dim=hidden_dim
        )
        
        self.primitive_weights = nn.Parameter(
            torch.randn(num_nodes, num_nodes, len(self.PRIMITIVES)) * 0.01
        )
        
        self.architecture_alpha = nn.Parameter(
            torch.randn(num_cells, num_nodes, num_nodes) * 0.01
        )
        
        self.temperature = nn.Parameter(torch.tensor(1.0))
        
        self._initialize_adjacency()
    
    def _initialize_adjacency(self):
        """初始化邻接矩阵"""
        adjacency = torch.eye(self.num_nodes)
        for i in range(self.num_nodes):
            for j in range(i + 1, self.num_nodes):
                adjacency[i, j] = 1.0
        self.register_buffer('base_adjacency', adjacency)
    
    def _gumbel_softmax(
        self,
        logits: torch.Tensor,
        tau: float = 1.0,
        hard: bool = False
    ) -> torch.Tensor:
        """
        Gumbel-Softmax 重参数化
        用于可微分的离散选择
        """
        gumbels = -torch.empty_like(logits).exponential_().log()
        y_soft = F.softmax((logits + gumbels) / tau, dim=-1)
        
        if hard:
            index = y_soft.max(-1, keepdim=True)[1]
            y_hard = torch.zeros_like(logits).scatter_(-1, index, 1.0)
            y = y_hard - y_soft.detach() + y_soft
            return y
        
        return y_soft
    
    def compute_architecture_weights(
        self,
        context_embedding: torch.Tensor,
        temperature: Optional[float] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        根据输入上下文计算架构权重
        
        Args:
            context_embedding: (batch_size, context_dim) 文本/概念嵌入
        
        Returns:
            节点权重、边权重、操作权重
        """
        if temperature is None:
            temperature = self.temperature
        
        batch_size = context_embedding.shape[0]
        
        context_h = self.context_proj(context_embedding.mean(dim=1) if context_embedding.dim() == 3 else context_embedding)
        
        node_embeddings = self.node_init + context_h.unsqueeze(1)[:, :self.num_nodes, :context_h.shape[-1] // self.num_nodes].reshape(batch_size, self.num_nodes, -1).mean(dim=0)
        
        edge_embeddings = self.edge_init
        
        adjacency = self.base_adjacency.clone()
        
        updated_nodes, edge_weights = self.gnn_cell(node_embeddings, edge_embeddings, adjacency)
        
        primitive_logits = self.primitive_weights
        
        edge_probs = self._gumbel_softmax(edge_weights.reshape(-1), tau=temperature)
        edge_probs = edge_probs.reshape(self.num_nodes, self.num_nodes - 1)
        
        primitive_probs = self._gumbel_softmax(
            primitive_logits.reshape(-1, len(self.PRIMITIVES)),
            tau=temperature
        )
        primitive_probs = primitive_probs.reshape(self.num_nodes, self.num_nodes, len(self.PRIMITIVES))
        
        arch_probs = torch.sigmoid(self.architecture_alpha)
        
        return updated_nodes, edge_probs, primitive_probs, arch_probs
    
    def get_genotype(
        self,
        context_embedding: Optional[torch.Tensor] = None
    ) -> ArchitectureGenotype:
        """
        获取架构基因型（离散化的架构）
        """
        if context_embedding is None:
            context_embedding = torch.randn(1, self.context_dim)
        
        with torch.no_grad():
            _, edge_probs, primitive_probs, _ = self.compute_architecture_weights(
                context_embedding, temperature=0.1
            )
        
        def _parse(weights):
            gene = []
            n = 2
            start = 0
            for i in range(self.k):
                end = start + n
                W = weights[start:end].copy()
                edges = sorted(range(i + 2), 
                    key=lambda x: -max(W[x - start][k] for k in range(len(W[x - start]))
                    if k != self.PRIMITIVES.index('none'))
                )[:2]
                
                for j in edges:
                    k_best = None
                    for k in range(len(W[j - start])):
                        if k != self.PRIMITIVES.index('none'):
                            if k_best is None or W[j - start][k] > W[j - start][k_best]:
                                k_best = k
                    gene.append((self.PRIMITIVES[k_best], j, i + 2))
                start = end
                n += 1
            return gene
        
        gene_normal = _parse(primitive_probs.cpu().numpy())
        gene_reduce = _parse(primitive_probs.cpu().numpy())
        
        concat = range(2 + self.k - self.k, self.k + 2)
        
        return ArchitectureGenotype(
            normal_edges=gene_normal,
            reduce_edges=gene_reduce,
            normal_concat=list(concat),
            reduce_concat=list(concat)
        )
    
    def forward(
        self,
        context_embedding: torch.Tensor,
        return_genotype: bool = False
    ) -> Union[Dict[str, torch.Tensor], Tuple[Dict[str, torch.Tensor], ArchitectureGenotype]]:
        """
        前向传播 - 动态生成架构
        
        Args:
            context_embedding: 上下文嵌入（文本/概念）
            return_genotype: 是否返回离散基因型
        
        Returns:
            架构参数或(架构参数, 基因型)
        """
        nodes, edge_probs, primitive_probs, arch_probs = self.compute_architecture_weights(
            context_embedding
        )
        
        architecture_params = {
            'node_embeddings': nodes,
            'edge_probabilities': edge_probs,
            'primitive_probabilities': primitive_probs,
            'architecture_probabilities': arch_probs,
            'temperature': self.temperature
        }
        
        if return_genotype:
            genotype = self.get_genotype(context_embedding)
            return architecture_params, genotype
        
        return architecture_params


class DynamicTopologyController(nn.Module):
    """
    动态拓扑控制器
    神经图灵机的读写头控制器
    """
    
    def __init__(
        self,
        hidden_dim: int = 512,
        memory_size: int = 128,
        memory_dim: int = 64,
        num_read_heads: int = 4,
        num_write_heads: int = 2,
        context_dim: int = 768
    ):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.memory_size = memory_size
        self.memory_dim = memory_dim
        self.num_read_heads = num_read_heads
        self.num_write_heads = num_write_heads
        
        self.context_proj = nn.Linear(context_dim, hidden_dim)
        
        self.controller_lstm = nn.LSTMCell(
            input_size=hidden_dim + num_read_heads * memory_dim,
            hidden_size=hidden_dim
        )
        
        self.read_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, memory_dim),
                nn.Tanh()
            ) for _ in range(num_read_heads)
        ])
        
        self.write_heads = nn.ModuleList([
            nn.ModuleDict({
                'key': nn.Linear(hidden_dim, memory_dim),
                'add': nn.Linear(hidden_dim, memory_dim),
                'erase': nn.Linear(hidden_dim, memory_dim)
            }) for _ in range(num_write_heads)
        ])
        
        self.topology_proj = nn.Sequential(
            nn.Linear(hidden_dim + num_read_heads * memory_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        self.register_buffer(
            'memory_init',
            torch.randn(memory_size, memory_dim) * 0.01
        )
    
    def _content_addressing(
        self,
        memory: torch.Tensor,
        keys: torch.Tensor,
        strengths: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        内容寻址
        """
        batch_size = keys.shape[0]
        
        memory_norm = F.normalize(memory, dim=-1)
        keys_norm = F.normalize(keys, dim=-1)
        
        similarity = torch.matmul(keys_norm, memory_norm.transpose(-1, -2))
        
        if strengths is not None:
            similarity = similarity * F.softplus(strengths).unsqueeze(-1)
        
        return F.softmax(similarity, dim=-1)
    
    def read(
        self,
        memory: torch.Tensor,
        read_weights: torch.Tensor
    ) -> torch.Tensor:
        """
        从内存读取
        """
        return torch.matmul(read_weights, memory)
    
    def write(
        self,
        memory: torch.Tensor,
        write_weights: torch.Tensor,
        erase_vectors: torch.Tensor,
        add_vectors: torch.Tensor
    ) -> torch.Tensor:
        """
        写入内存
        """
        erase = torch.matmul(write_weights.unsqueeze(-1), erase_vectors.unsqueeze(1))
        erase = erase.sum(dim=0)
        
        add = torch.matmul(write_weights.unsqueeze(-1), add_vectors.unsqueeze(1))
        add = add.sum(dim=0)
        
        return memory * (1 - erase) + add
    
    def forward(
        self,
        context_embedding: torch.Tensor,
        prev_hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        prev_memory: Optional[torch.Tensor] = None,
        prev_read_weights: Optional[List[torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], torch.Tensor, Dict]:
        """
        前向传播
        
        Args:
            context_embedding: (batch_size, seq_len, context_dim)
            prev_hidden: 上一步隐藏状态
            prev_memory: 上一步内存状态
            prev_read_weights: 上一步读取权重
        
        Returns:
            拓扑输出, 新隐藏状态, 新内存, 附加信息
        """
        batch_size = context_embedding.shape[0]
        seq_len = context_embedding.shape[1] if context_embedding.dim() == 3 else 1
        
        if prev_memory is None:
            memory = self.memory_init.unsqueeze(0).expand(batch_size, -1, -1).clone()
        else:
            memory = prev_memory
        
        if prev_hidden is None:
            h = torch.zeros(batch_size, self.hidden_dim, device=context_embedding.device)
            c = torch.zeros(batch_size, self.hidden_dim, device=context_embedding.device)
        else:
            h, c = prev_hidden
        
        if prev_read_weights is None:
            prev_read_weights = [
                torch.softmax(torch.randn(batch_size, self.memory_size, device=context_embedding.device), dim=-1)
                for _ in range(self.num_read_heads)
            ]
        
        all_read_vectors = []
        for i, (rw, head) in enumerate(zip(prev_read_weights, self.read_heads)):
            read_vec = self.read(memory, rw)
            all_read_vectors.append(read_vec)
        
        combined_read = torch.cat(all_read_vectors, dim=-1)
        
        context_proj = self.context_proj(context_embedding.mean(dim=1) if context_embedding.dim() == 3 else context_embedding)
        
        controller_input = torch.cat([context_proj, combined_read], dim=-1)
        
        h, c = self.controller_lstm(controller_input, (h, c))
        
        new_read_weights = []
        new_read_vectors = []
        for i, head in enumerate(self.read_heads):
            key = head(h)
            rw = self._content_addressing(memory, key)
            new_read_weights.append(rw)
            rv = self.read(memory, rw)
            new_read_vectors.append(rv)
        
        new_memory = memory.clone()
        for i, head in enumerate(self.write_heads):
            key = head['key'](h)
            erase = torch.sigmoid(head['erase'](h))
            add = head['add'](h)
            
            ww = self._content_addressing(new_memory, key)
            new_memory = self.write(new_memory, ww, erase, add)
        
        combined_new_read = torch.cat(new_read_vectors, dim=-1)
        topology_output = self.topology_proj(torch.cat([h, combined_new_read], dim=-1))
        
        info = {
            'read_weights': new_read_weights,
            'write_weights': [self._content_addressing(
                memory, 
                self.write_heads[i]['key'](h)
            ) for i in range(self.num_write_heads)],
            'memory': new_memory
        }
        
        return topology_output, (h, c), new_memory, info
