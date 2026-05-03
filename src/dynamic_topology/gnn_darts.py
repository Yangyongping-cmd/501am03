"""
基于图神经网络的可微分架构搜索 (GNN-DARTS)
实现动态拓扑生成，剥离固定的ResnetBlock和硬编码时间步
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Dict, Union, Tuple, Callable, Any
from dataclasses import dataclass
import math
from collections import namedtuple


Genotype = namedtuple('Genotype', 'normal normal_concat reduce reduce_concat')


@dataclass
class GNNDartsConfig:
    """GNN-DARTS 配置"""
    hidden_dim: int = 256
    num_nodes: int = 4
    num_ops: int = 8
    context_dim: int = 768
    num_layers: int = 2
    temperature: float = 1.0
    use_gumbel_softmax: bool = True
    gnn_num_heads: int = 4
    gnn_dropout: float = 0.1


PRIMITIVES = [
    'none',
    'max_pool_3x3',
    'avg_pool_3x3',
    'skip_connect',
    'sep_conv_3x3',
    'sep_conv_5x5',
    'dil_conv_3x3',
    'dil_conv_5x5'
]


class OPS:
    """操作定义"""
    
    @staticmethod
    def get_op(name: str, C: int, stride: int, affine: bool = True):
        """获取操作"""
        if name == 'none':
            return Zero(stride)
        elif name == 'max_pool_3x3':
            return nn.Sequential(
                nn.MaxPool2d(3, stride=stride, padding=1),
                nn.GroupNorm(32, C) if affine else nn.Identity()
            )
        elif name == 'avg_pool_3x3':
            return nn.Sequential(
                nn.AvgPool2d(3, stride=stride, padding=1, count_include_pad=False),
                nn.GroupNorm(32, C) if affine else nn.Identity()
            )
        elif name == 'skip_connect':
            return Identity() if stride == 1 else FactorizedReduce(C, C, affine=affine)
        elif name == 'sep_conv_3x3':
            return SepConv(C, C, 3, stride, 1, affine=affine)
        elif name == 'sep_conv_5x5':
            return SepConv(C, C, 5, stride, 2, affine=affine)
        elif name == 'dil_conv_3x3':
            return DilConv(C, C, 3, stride, 2, 2, affine=affine)
        elif name == 'dil_conv_5x5':
            return DilConv(C, C, 5, stride, 4, 2, affine=affine)
        else:
            raise ValueError(f'Unknown operation: {name}')


class Zero(nn.Module):
    """零操作"""
    
    def __init__(self, stride: int):
        super().__init__()
        self.stride = stride
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.stride == 1:
            return x.mul(0.)
        return x[:, :, ::self.stride, ::self.stride].mul(0.)


class Identity(nn.Module):
    """恒等操作"""
    
    def __init__(self):
        super().__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class FactorizedReduce(nn.Module):
    """因子化降维"""
    
    def __init__(self, C_in: int, C_out: int, affine: bool = True):
        super().__init__()
        assert C_out % 2 == 0
        self.relu = nn.ReLU(inplace=False)
        self.conv_1 = nn.Conv2d(C_in, C_out // 2, 1, stride=2, padding=0, bias=False)
        self.conv_2 = nn.Conv2d(C_in, C_out // 2, 1, stride=2, padding=0, bias=False)
        self.norm = nn.GroupNorm(32, C_out) if affine else nn.Identity()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(x)
        out = torch.cat([self.conv_1(x), self.conv_2(x[:, :, 1:, 1:])], dim=1)
        out = self.norm(out)
        return out


class SepConv(nn.Module):
    """可分离卷积"""
    
    def __init__(self, C_in: int, C_out: int, kernel_size: int, stride: int, padding: int, affine: bool = True):
        super().__init__()
        self.op = nn.Sequential(
            nn.ReLU(inplace=False),
            nn.Conv2d(C_in, C_in, kernel_size=kernel_size, stride=stride, padding=padding, groups=C_in, bias=False),
            nn.Conv2d(C_in, C_in, 1, padding=0, bias=False),
            nn.GroupNorm(32, C_in) if affine else nn.Identity(),
            nn.ReLU(inplace=False),
            nn.Conv2d(C_in, C_in, kernel_size=kernel_size, stride=1, padding=padding, groups=C_in, bias=False),
            nn.Conv2d(C_in, C_out, 1, padding=0, bias=False),
            nn.GroupNorm(32, C_out) if affine else nn.Identity(),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


class DilConv(nn.Module):
    """膨胀卷积"""
    
    def __init__(self, C_in: int, C_out: int, kernel_size: int, stride: int, padding: int, dilation: int, affine: bool = True):
        super().__init__()
        self.op = nn.Sequential(
            nn.ReLU(inplace=False),
            nn.Conv2d(C_in, C_in, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, groups=C_in, bias=False),
            nn.Conv2d(C_in, C_out, 1, padding=0, bias=False),
            nn.GroupNorm(32, C_out) if affine else nn.Identity(),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


class GraphAttentionLayer(nn.Module):
    """
    图注意力层
    用于建模架构搜索空间中的节点关系
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        n_heads: int = 4,
        dropout: float = 0.1,
        alpha: float = 0.2
    ):
        super().__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self.n_heads = n_heads
        
        self.W = nn.Parameter(torch.empty(size=(in_features, n_heads * out_features)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)
        
        self.a = nn.Parameter(torch.empty(size=(n_heads, 2 * out_features, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)
        
        self.leakyrelu = nn.LeakyReLU(alpha)
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        h: torch.Tensor,
        adj: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            h: (batch_size, num_nodes, in_features) 节点特征
            adj: (batch_size, num_nodes, num_nodes) 邻接矩阵
        
        Returns:
            (batch_size, num_nodes, n_heads * out_features) 输出特征
        """
        batch_size, num_nodes, _ = h.shape
        
        Wh = torch.matmul(h, self.W)
        Wh = Wh.view(batch_size, num_nodes, self.n_heads, self.out_features)
        
        a_input = self._prepare_attentional_mechanism_input(Wh)
        
        e = torch.matmul(a_input, self.a).squeeze(-1)
        e = self.leakyrelu(e)
        
        if adj is not None:
            adj = adj.unsqueeze(-1).expand(-1, -1, -1, self.n_heads)
            e = e.masked_fill(adj == 0, float('-inf'))
        
        attention = F.softmax(e, dim=2)
        attention = self.dropout(attention)
        
        h_prime = torch.einsum('bnij,bjnh->bnih', attention, Wh)
        h_prime = h_prime.contiguous().view(batch_size, num_nodes, -1)
        
        return h_prime
    
    def _prepare_attentional_mechanism_input(self, Wh: torch.Tensor) -> torch.Tensor:
        """准备注意力机制输入"""
        batch_size, num_nodes, n_heads, out_features = Wh.shape
        
        Wh_repeat = Wh.repeat_interleave(num_nodes, dim=1)
        Wh_tiled = Wh.repeat(1, num_nodes, 1, 1)
        
        combined = torch.cat([Wh_repeat, Wh_tiled], dim=-1)
        return combined.view(batch_size, num_nodes, num_nodes, n_heads, 2 * out_features)


class ContextAwareGNN(nn.Module):
    """
    上下文感知的图神经网络
    根据输入语义动态调整架构拓扑
    """
    
    def __init__(
        self,
        hidden_dim: int = 256,
        context_dim: int = 768,
        num_nodes: int = 4,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.context_dim = context_dim
        self.num_nodes = num_nodes
        self.num_layers = num_layers
        
        self.context_proj = nn.Sequential(
            nn.Linear(context_dim, hidden_dim * 2),
            nn.GELU(),
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )
        
        self.node_init = nn.Parameter(torch.randn(num_nodes, hidden_dim) * 0.02)
        
        self.gnn_layers = nn.ModuleList([
            GraphAttentionLayer(
                in_features=hidden_dim,
                out_features=hidden_dim // num_heads,
                n_heads=num_heads,
                dropout=dropout
            ) for _ in range(num_layers)
        ])
        
        self.norm_layers = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)
        ])
        
        self.adj_predictor = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(
        self,
        context_embedding: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            context_embedding: (batch_size, context_dim) 上下文嵌入
        
        Returns:
            node_features: (batch_size, num_nodes, hidden_dim) 节点特征
            adj_matrix: (batch_size, num_nodes, num_nodes) 邻接矩阵
        """
        batch_size = context_embedding.shape[0]
        
        context_h = self.context_proj(
            context_embedding.mean(dim=1) if context_embedding.dim() == 3 else context_embedding
        )
        
        node_features = self.node_init.unsqueeze(0).expand(batch_size, -1, -1)
        node_features = node_features + context_h.unsqueeze(1)
        
        adj_matrix = self._predict_adjacency(node_features)
        
        for gnn_layer, norm_layer in zip(self.gnn_layers, self.norm_layers):
            residual = node_features
            node_features = gnn_layer(node_features, adj_matrix)
            node_features = norm_layer(node_features + residual)
        
        return node_features, adj_matrix
    
    def _predict_adjacency(self, node_features: torch.Tensor) -> torch.Tensor:
        """预测邻接矩阵"""
        batch_size, num_nodes, hidden_dim = node_features.shape
        
        node_i = node_features.unsqueeze(2).expand(-1, -1, num_nodes, -1)
        node_j = node_features.unsqueeze(1).expand(-1, num_nodes, -1, -1)
        
        combined = torch.cat([node_i, node_j], dim=-1)
        adj_logits = self.adj_predictor(combined).squeeze(-1)
        
        adj_matrix = torch.sigmoid(adj_logits)
        
        eye_mask = torch.eye(num_nodes, device=node_features.device).unsqueeze(0)
        adj_matrix = adj_matrix * (1 - eye_mask) + eye_mask
        
        return adj_matrix


class ArchitectureWeights(nn.Module):
    """
    架构权重
    可微分的架构参数
    """
    
    def __init__(
        self,
        num_nodes: int = 4,
        num_ops: int = 8,
        temperature: float = 1.0,
        use_gumbel_softmax: bool = True
    ):
        super().__init__()
        
        self.num_nodes = num_nodes
        self.num_ops = num_ops
        self.temperature = temperature
        self.use_gumbel_softmax = use_gumbel_softmax
        
        k = sum(1 for i in range(self.num_nodes) for n in range(2 + i))
        num_ops = num_ops
        
        self.alphas_normal = nn.Parameter(1e-3 * torch.randn(k, num_ops))
        self.alphas_reduce = nn.Parameter(1e-3 * torch.randn(k, num_ops))
        
        self._arch_parameters = [
            self.alphas_normal,
            self.alphas_reduce,
        ]
    
    def get_weights(self, reduce: bool = False) -> torch.Tensor:
        """获取架构权重"""
        alphas = self.alphas_reduce if reduce else self.alphas_normal
        
        if self.use_gumbel_softmax:
            return self._gumbel_softmax_sample(alphas, self.temperature)
        
        return F.softmax(alphas / self.temperature, dim=-1)
    
    def _gumbel_softmax_sample(
        self,
        logits: torch.Tensor,
        temperature: float = 1.0,
        hard: bool = False
    ) -> torch.Tensor:
        """Gumbel-Softmax采样"""
        gumbels = -torch.empty_like(logits).exponential_().log()
        y_soft = F.softmax((logits + gumbels) / temperature, dim=-1)
        
        if hard:
            index = y_soft.max(-1, keepdim=True)[1]
            y_hard = torch.zeros_like(logits).scatter_(-1, index, 1.0)
            y = y_hard - y_soft.detach() + y_soft
            return y
        
        return y_soft
    
    def arch_parameters(self) -> List[nn.Parameter]:
        """获取架构参数"""
        return self._arch_parameters


class MixedOp(nn.Module):
    """
    混合操作
    加权组合所有候选操作
    """
    
    def __init__(self, C: int, stride: int, num_ops: int = 8):
        super().__init__()
        
        self._ops = nn.ModuleList()
        
        for primitive in PRIMITIVES:
            op = OPS.get_op(primitive, C, stride, affine=False)
            self._ops.append(op)
    
    def forward(self, x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入特征
            weights: (num_ops,) 操作权重
        
        Returns:
            加权组合的输出
        """
        return sum(w * op(x) for w, op in zip(weights, self._ops))


class Cell(nn.Module):
    """
    单元（Cell）
    动态拓扑的基本构建块
    """
    
    def __init__(
        self,
        steps: int,
        multiplier: int,
        C_prev_prev: int,
        C_prev: int,
        C: int,
        reduction: bool,
        reduction_prev: bool,
        num_ops: int = 8
    ):
        super().__init__()
        
        self.reduction = reduction
        self.steps = steps
        self.multiplier = multiplier
        
        if reduction_prev:
            self.preprocess0 = FactorizedReduce(C_prev_prev, C, affine=False)
        else:
            self.preprocess0 = nn.Sequential(
                nn.Conv2d(C_prev_prev, C, 1, bias=False),
                nn.GroupNorm(32, C)
            )
        
        self.preprocess1 = nn.Sequential(
            nn.Conv2d(C_prev, C, 1, bias=False),
            nn.GroupNorm(32, C)
        )
        
        self._ops = nn.ModuleList()
        
        for i in range(self.steps):
            for j in range(2 + i):
                stride = 2 if reduction and j < 2 else 1
                op = MixedOp(C, stride, num_ops=num_ops)
                self._ops.append(op)
    
    def forward(
        self,
        s0: torch.Tensor,
        s1: torch.Tensor,
        weights: torch.Tensor,
        node_weights: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            s0: 前前状态
            s1: 前状态
            weights: 操作权重
            node_weights: 节点权重 (可选)
        
        Returns:
            单元输出
        """
        s0 = self.preprocess0(s0)
        s1 = self.preprocess1(s1)
        
        states = [s0, s1]
        offset = 0
        
        for i in range(self.steps):
            if node_weights is not None:
                node_weight = node_weights[:, offset:offset + 2 + i] if node_weights.dim() == 2 else None
            else:
                node_weight = None
            
            clist = []
            for j, h in enumerate(states):
                op_weights = weights[offset + j]
                op_out = self._ops[offset + j](h, op_weights)
                
                if node_weight is not None and node_weight.dim() == 2:
                    op_out = op_out * node_weight[:, j:j+1, None, None]
                
                clist.append(op_out)
            
            s = sum(clist)
            states.append(s)
            offset += 2 + i
        
        return torch.cat(states[-self.multiplier:], dim=1)


class GNNDartsArchitecture(nn.Module):
    """
    GNN-DARTS 架构
    基于图神经网络的可微分架构搜索
    """
    
    def __init__(
       self,
        config: Optional[GNNDartsConfig] = None,
        C: int = 16,
        num_classes: int = 10,
        layers: int = 8,
        steps: int = 4,
        multiplier: int = 4,
        stem_multiplier: int = 3
    ):
        super().__init__()
        
        self.config = config or GNNDartsConfig()
        
        self.C = C
        self.num_classes = num_classes
        self.layers = layers
        self.steps = steps
        self.multiplier = multiplier
        
        C_curr = stem_multiplier * C
        self.stem = nn.Sequential(
            nn.Conv2d(3, C_curr, 3, padding=1, bias=False),
            nn.GroupNorm(32, C_curr)
        )
        
        self.arch_weights = ArchitectureWeights(
            num_nodes=steps,
            num_ops=self.config.num_ops,
            temperature=self.config.temperature,
            use_gumbel_softmax=self.config.use_gumbel_softmax
        )
        
        self.context_gnn = ContextAwareGNN(
            hidden_dim=self.config.hidden_dim,
            context_dim=self.config.context_dim,
            num_nodes=steps,
            num_layers=self.config.num_layers,
            num_heads=self.config.gnn_num_heads,
            dropout=self.config.gnn_dropout
        )
        
        self.cells = nn.ModuleList()
        C_prev_prev, C_prev, C_curr = C_curr, C_curr, C
        reduction_prev = False
        
        for i in range(layers):
            if i in [layers // 3, 2 * layers // 3]:
                C_curr *= 2
                reduction = True
            else:
                reduction = False
            
            cell = Cell(
                steps, multiplier, C_prev_prev, C_prev, C_curr,
                reduction, reduction_prev, num_ops=self.config.num_ops
            )
            
            reduction_prev = reduction
            self.cells.append(cell)
            C_prev_prev, C_prev = C_prev, multiplier * C_curr
        
        self.global_pooling = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(C_prev, num_classes)
        
        self._initialize_alphas()
    
    def _initialize_alphas(self):
        """初始化架构参数"""
        k = sum(1 for i in range(self.steps) for n in range(2 + i))
        num_ops = self.config.num_ops
        
        self.alphas_normal = self.arch_weights.alphas_normal
        self.alphas_reduce = self.arch_weights.alphas_reduce
    
    def arch_parameters(self) -> List[nn.Parameter]:
        """获取架构参数"""
        return self.arch_weights.arch_parameters()
    
    def model_parameters(self) -> List[nn.Parameter]:
        """获取模型参数"""
        params = set(self.parameters())
        arch_params = set(self.arch_parameters())
        return list(params - arch_params)
    
    def forward(
        self,
        x: torch.Tensor,
        context_embedding: Optional[torch.Tensor] = None,
        temperature: Optional[float] = None
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入图像
            context_embedding: 上下文嵌入 (用于动态调整架构)
            temperature: 温度参数
        
        Returns:
            模型输出
        """
        if temperature is not None:
            original_temp = self.arch_weights.temperature
            self.arch_weights.temperature = temperature
        
        node_features = None
        adj_matrix = None
        if context_embedding is not None:
            node_features, adj_matrix = self.context_gnn(context_embedding)
        
        weights_normal = self.arch_weights.get_weights(reduce=False)
        weights_reduce = self.arch_weights.get_weights(reduce=True)
        
        s0 = s1 = self.stem(x)
        
        for i, cell in enumerate(self.cells):
            if cell.reduction:
                weights = weights_reduce
            else:
                weights = weights_normal
            
            node_weights = None
            if node_features is not None:
                node_weights = torch.softmax(
                    torch.matmul(node_features, node_features.transpose(-1, -2)) / 
                    math.sqrt(node_features.shape[-1]),
                    dim=-1
                )
            
            s0, s1 = s1, cell(s0, s1, weights, node_weights)
        
        out = self.global_pooling(s1)
        logits = self.classifier(out.view(out.size(0), -1))
        
        if temperature is not None:
            self.arch_weights.temperature = original_temp
        
        return logits
    
    def genotype(self) -> Genotype:
        """
        导出基因型（最终架构）
        
        Returns:
            Genotype 包含最终的架构配置
        """
        
        def _parse(weights: torch.Tensor) -> List[Tuple[str, int]]:
            """解析权重为操作列表"""
            gene = []
            n = 2
            start = 0
            for i in range(self.steps):
                end = start + n
                W = weights[start:end].copy()
                
                edges = sorted(
                    range(i + 2),
                    key=lambda x: -max(W[x][k] for k in range(len(W[x])) if k != PRIMITIVES.index('none'))
                )[:2]
                
                for j in edges:
                    k_best = None
                    for k in range(len(W[j])):
                        if k != PRIMITIVES.index('none'):
                            if k_best is None or W[j][k] > W[j][k_best]:
                                k_best = k
                    gene.append((PRIMITIVES[k_best], j))
                
                start = end
                n += 1
            return gene
        
        gene_normal = _parse(F.softmax(self.alphas_normal, dim=-1).data.cpu().numpy())
        gene_reduce = _parse(F.softmax(self.alphas_reduce, dim=-1).data.cpu().numpy())
        
        concat = range(2 + self.steps - self.multiplier, self.steps + 2)
        genotype = Genotype(
            normal=gene_normal, normal_concat=concat,
            reduce=gene_reduce, reduce_concat=concat
        )
        
        return genotype
