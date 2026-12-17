"""Cross-lingual Bradley-Terry and penultimate Euclidean contrastive alignment."""

from iwapele.alignment.contrastive import (
    ContrastiveLossBreakdown,
    build_language_pair_weights,
    compute_bradley_terry_loss,
    compute_contrastive_loss_from_outputs,
    compute_contrastive_step_loss,
    compute_length_normalized_log_ratio,
    compute_penultimate_euclidean_loss,
    reference_adapter_disabled_context,
)

__all__ = [
    "ContrastiveLossBreakdown",
    "build_language_pair_weights",
    "compute_bradley_terry_loss",
    "compute_contrastive_loss_from_outputs",
    "compute_contrastive_step_loss",
    "compute_length_normalized_log_ratio",
    "compute_penultimate_euclidean_loss",
    "reference_adapter_disabled_context",
]
