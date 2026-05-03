"""
EchoDistill 动态拓扑模块
包含动态卷积核生成器、GNN-DARTS架构搜索、神经图灵机核心
"""

from src.dynamic_topology.dynamic_kernel import (
    DynamicKernelGenerator,
    DynamicConvolution,
    DynamicResidualBlock,
    DynamicAttention,
    DynamicKernelConfig,
    KernelAttention
)

from src.dynamic_topology.gnn_darts import (
    GNNDartsConfig,
    GNNDartsArchitecture,
    ContextAwareGNN,
    GraphAttentionLayer,
    ArchitectureWeights,
    MixedOp,
    Cell,
    PRIMITIVES,
    Genotype
)

from src.dynamic_topology.neural_turing_machine import (
    DTNTMConfig,
    DynamicTopologyNeuralTuringMachine,
    DynamicTopologyController,
    DTNTMCell
)

__all__ = [
    "DynamicKernelGenerator",
    "DynamicConvolution",
    "DynamicResidualBlock",
    "DynamicAttention",
    "DynamicKernelConfig",
    "KernelAttention",
    "GNNDartsConfig",
    "GNNDartsArchitecture",
    "ContextAwareGNN",
    "GraphAttentionLayer",
    "ArchitectureWeights",
    "MixedOp",
    "Cell",
    "PRIMITIVES",
    "Genotype",
    "DTNTMConfig",
    "DynamicTopologyNeuralTuringMachine",
    "DynamicTopologyController",
    "DTNTMCell"
]
