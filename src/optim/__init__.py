"""
EchoDistill 优化模块
包含量子退火启发式优化器
"""

from src.optim.qa_sgd import (
    QuantumAnnealingSGD,
    QuantumAdamW,
    QASGDConfig
)

__all__ = [
    "QuantumAnnealingSGD",
    "QuantumAdamW",
    "QASGDConfig"
]
