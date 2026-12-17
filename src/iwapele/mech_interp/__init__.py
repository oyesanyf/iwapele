"""Tier 1–3 Mechanistic Interpretability suite for Ìwà Pẹ̀lẹ́."""

from iwapele.mech_interp.charts import render_mech_interp_charts
from iwapele.mech_interp.contracts import (
    LANGUAGE_TOKEN_CONTRASTS,
    EvidenceLevel,
    MIOperationResult,
    OperationStatus,
    get_language_token_contrast,
)
from iwapele.mech_interp.runner import run_lora_static_only, run_mech_interp_suite
from iwapele.mech_interp.tier1_diagnostics import (
    LoRAModuleDelta,
    analyze_lora_weight_deltas,
    compute_direct_logit_attribution,
    compute_direction_rotation_and_crosslingual_matrix,
    compute_layer_refusal_trajectory,
    compute_subspace_rank_spectrum,
    run_activation_patching_sweep,
    run_fixed_vs_fresh_multi_direction_ablation,
)
from iwapele.mech_interp.tier2_probing_atp import (
    LinearRefusalProbe,
    compute_attribution_patching,
    compute_roc_auc,
    train_and_eval_crosslingual_probes,
    validate_atp_with_exact_patching,
)
from iwapele.mech_interp.tier3_circuits_sae import (
    MLPTranscoder,
    PathNode,
    SparseAutoencoder,
    compute_path_patching_graph,
    track_sae_feature_survival,
    train_sparse_autoencoder,
)

__all__ = [
    "LANGUAGE_TOKEN_CONTRASTS",
    "EvidenceLevel",
    "LinearRefusalProbe",
    "LoRAModuleDelta",
    "MIOperationResult",
    "MLPTranscoder",
    "OperationStatus",
    "PathNode",
    "SparseAutoencoder",
    "analyze_lora_weight_deltas",
    "compute_attribution_patching",
    "compute_direct_logit_attribution",
    "compute_direction_rotation_and_crosslingual_matrix",
    "compute_layer_refusal_trajectory",
    "compute_path_patching_graph",
    "compute_roc_auc",
    "compute_subspace_rank_spectrum",
    "get_language_token_contrast",
    "render_mech_interp_charts",
    "run_activation_patching_sweep",
    "run_fixed_vs_fresh_multi_direction_ablation",
    "run_lora_static_only",
    "run_mech_interp_suite",
    "track_sae_feature_survival",
    "train_and_eval_crosslingual_probes",
    "train_sparse_autoencoder",
    "validate_atp_with_exact_patching",
]
