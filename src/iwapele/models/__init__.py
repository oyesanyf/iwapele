"""Gemma-4-12B architecture adapter, hook extraction, and checkpoint verification."""

from iwapele.models.checkpoint_io import (
    CheckpointManifest,
    StageLineageMetadata,
    compute_checkpoint_sha256,
    compute_file_sha256,
    save_checkpoint_manifest,
    verify_checkpoint_manifest,
)
from iwapele.models.gemma4_adapter import (
    LayerProjectionInfo,
    PenultimateExtractionResult,
    PenultimateHook,
    assert_gemma4_12b_architecture,
    discover_layer_linear_projections,
    discover_lora_target_modules,
    extract_penultimate_vectors,
    inspect_kv_sharing_layout,
    load_gemma4_model,
    pool_last_valid_token,
    resolve_text_layers,
    resolve_text_layers_with_path,
    validate_attn_implementation,
)

__all__ = [
    "CheckpointManifest",
    "LayerProjectionInfo",
    "PenultimateExtractionResult",
    "PenultimateHook",
    "StageLineageMetadata",
    "assert_gemma4_12b_architecture",
    "compute_checkpoint_sha256",
    "compute_file_sha256",
    "discover_layer_linear_projections",
    "discover_lora_target_modules",
    "extract_penultimate_vectors",
    "inspect_kv_sharing_layout",
    "load_gemma4_model",
    "pool_last_valid_token",
    "resolve_text_layers",
    "resolve_text_layers_with_path",
    "save_checkpoint_manifest",
    "validate_attn_implementation",
    "verify_checkpoint_manifest",
]
