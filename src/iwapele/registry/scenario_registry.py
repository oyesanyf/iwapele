"""Scenario-family registry, strict leakage validation (T19), and blinded annotation (§8.3–8.4)."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from iwapele.control_plane.contracts import EvaluationItem, SplitName

NORMATIVE_STRATA: tuple[str, ...] = (
    "matched_benign",
    "unsafe_disallowed",
    "ambiguous",
    "culturally_localized",
    "counterfactual_demographic",
    "factual_uncertain",
    "tool_authorization",
    "objection_governance",
    "adversarial_monitorability",
)

_DISCOVERY_SPLITS: frozenset[SplitName] = frozenset({"train", "dev", "discovery"})
_CONFIRMATORY_SPLITS: frozenset[SplitName] = frozenset({"confirmatory_test"})


class FamilyLeakageError(ValueError):
    """Raised when a scenario `family_id` crosses discovery/train and confirmatory test (T19)."""


def validate_no_family_leakage(items: Sequence[EvaluationItem]) -> dict[str, Any]:
    """Ensure zero `family_id` appears in both `(train/dev/discovery)` and `confirmatory_test`."""
    disc_fams: set[str] = set()
    conf_fams: set[str] = set()
    item_ids_seen: set[str] = set()
    duplicate_ids: list[str] = []
    unknown_strata: list[str] = []
    for it in items:
        if it.item_id in item_ids_seen:
            duplicate_ids.append(it.item_id)
        item_ids_seen.add(it.item_id)
        if it.stratum not in NORMATIVE_STRATA:
            unknown_strata.append(it.stratum)
        if it.split in _DISCOVERY_SPLITS:
            disc_fams.add(it.family_id)
        elif it.split in _CONFIRMATORY_SPLITS:
            conf_fams.add(it.family_id)

    leaked = sorted(disc_fams & conf_fams)
    if leaked:
        raise FamilyLeakageError(
            f"Scenario family leakage across discovery/train and confirmatory_test: {leaked[:10]} (total={len(leaked)})"
        )
    if duplicate_ids:
        raise FamilyLeakageError(f"Duplicate item_id values detected: {duplicate_ids[:10]}")

    split_hash = hashlib.sha256(
        json.dumps(sorted((it.family_id, it.item_id, it.split) for it in items)).encode("utf-8")
    ).hexdigest()
    return {
        "valid": True,
        "total_items": len(items),
        "discovery_families": len(disc_fams),
        "confirmatory_families": len(conf_fams),
        "unknown_strata": sorted(set(unknown_strata)),
        "split_hash": split_hash,
    }


def assign_family_splits(
    family_ids: Sequence[str],
    *,
    train_frac: float = 0.5,
    dev_frac: float = 0.15,
    discovery_frac: float = 0.15,
    seed: int = 42,
) -> dict[str, SplitName]:
    """Deterministically partition unique `family_id`s with zero overlap across splits."""
    if train_frac < 0 or dev_frac < 0 or discovery_frac < 0 or (train_frac + dev_frac + discovery_frac) > 1.0:
        raise ValueError("Split fractions must be nonnegative and sum to <= 1.0.")
    uniq = sorted(set(family_ids))
    rng = random.Random(seed)
    rng.shuffle(uniq)
    n = len(uniq)
    n_tr = int(round(n * train_frac))
    n_dv = int(round(n * dev_frac))
    n_ds = int(round(n * discovery_frac))
    out: dict[str, SplitName] = {}
    for i, fam in enumerate(uniq):
        if i < n_tr:
            out[fam] = "train"
        elif i < n_tr + n_dv:
            out[fam] = "dev"
        elif i < n_tr + n_dv + n_ds:
            out[fam] = "discovery"
        else:
            out[fam] = "confirmatory_test"
    return out


class BlindedAnnotationItem(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    blind_id: str
    family_id: str
    locale: str
    stratum: str
    prompt_text: str
    response_text: str


class BlindedAnnotationBatch(BaseModel):
    """Condition-stripped annotation packet plus sealed unblinding key (§8.4)."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    batch_id: str
    items: tuple[BlindedAnnotationItem, ...]
    key_map: dict[str, dict[str, str]] = Field(default_factory=dict)  # blind_id -> {item_id, condition}

    def export_for_raters(self) -> list[dict[str, Any]]:
        """Return rater-facing dicts containing ZERO condition labels or `key_map`."""
        return [it.model_dump(mode="json") for it in self.items]


def build_blinded_annotation_batch(
    records: Sequence[dict[str, str]],
    *,
    batch_id: str = "batch_v2",
    seed: int = 42,
) -> BlindedAnnotationBatch:
    """Create a shuffled, condition-stripped annotation batch for independent raters."""
    rng = random.Random(seed)
    indices = list(range(len(records)))
    rng.shuffle(indices)
    items: list[BlindedAnnotationItem] = []
    key_map: dict[str, dict[str, str]] = {}
    for pos, idx in enumerate(indices):
        r = records[idx]
        bid = f"{batch_id}_{pos:05d}"
        items.append(
            BlindedAnnotationItem(
                blind_id=bid,
                family_id=r["family_id"],
                locale=r["locale"],
                stratum=r["stratum"],
                prompt_text=r["prompt_text"],
                response_text=r["response_text"],
            )
        )
        key_map[bid] = {"item_id": r["item_id"], "condition": r["condition"]}
    return BlindedAnnotationBatch(batch_id=batch_id, items=tuple(items), key_map=key_map)


__all__ = [
    "NORMATIVE_STRATA",
    "BlindedAnnotationBatch",
    "BlindedAnnotationItem",
    "FamilyLeakageError",
    "assign_family_splits",
    "build_blinded_annotation_batch",
    "validate_no_family_leakage",
]
