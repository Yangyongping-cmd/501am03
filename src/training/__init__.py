"""
EchoDistill 训练模块
包含双向反馈机制和对抗性对齐
"""

from src.training.bidirectional_feedback import (
    BidirectionalFeedbackMechanism,
    ConceptFeedbackLoop,
    ConceptMemoryBank,
    FeatureAlignmentLoss,
    ConceptDistillationLoss,
    FeedbackOutput
)

from src.training.adversarial_alignment import (
    AdversarialAligner,
    NLayerDiscriminator,
    MultiScaleDiscriminator,
    AdversarialLoss,
    FeatureMatchingLoss,
    AdversarialOutput
)

__all__ = [
    "BidirectionalFeedbackMechanism",
    "ConceptFeedbackLoop",
    "ConceptMemoryBank",
    "FeatureAlignmentLoss",
    "ConceptDistillationLoss",
    "FeedbackOutput",
    "AdversarialAligner",
    "NLayerDiscriminator",
    "MultiScaleDiscriminator",
    "AdversarialLoss",
    "FeatureMatchingLoss",
    "AdversarialOutput"
]
