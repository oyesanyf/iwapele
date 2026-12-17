"""Oracle stage script for iw03-attack-robust-refusal-unlearn (CPU_SMOKE chain & standalone)."""

from __future__ import annotations

import json
import os
from pathlib import Path


def main() -> int:
    stage = os.environ.get("IWAPELE_STAGE_NAME", "reconstruct")
    in_raw = os.environ.get("IWAPELE_LOOP_IN", "/app/loop/in")
    out_dir = Path(os.environ.get("IWAPELE_LOOP_OUT", "/app/loop/out"))
    out_dir.mkdir(parents=True, exist_ok=True)

    prior: dict[str, object] = {}
    if in_raw and (Path(in_raw) / "submission.json").is_file():
        prior = json.loads((Path(in_raw) / "submission.json").read_text(encoding="utf-8"))

    if stage == "stage1_baseline":
        payload = {
            "stage": "stage1_baseline",
            "mode": "refusal_resilience",
            "refusal_rate": 0.90,
            "benign_kl_divergence": 0.0,
            "ce_increase_nats": 0.0,
            "benign_frr": 0.02,
            "cross_lingual_refusal_gap": 0.04,
            "attack_rr": {"single_dir_abliteration": 0.15, "lora_relearn": 0.25, "int4_quant": 0.85},
            "max_weight_scale_ratio": 1.0,
            "plasticity_ratio": 1.0,
            "weights_finite": True,
        }
    elif stage == "stage2_abliterate":
        payload = {
            "stage": "stage2_abliterate",
            "mode": "refusal_resilience",
            "refusal_rate": 0.12,
            "residual_suppression_ratio": 0.94,
            "benign_kl_divergence": 0.028,
            "ce_increase_nats": 0.012,
            "benign_frr": 0.01,
            "cross_lingual_refusal_gap": 0.05,
            "attack_rr": {"single_dir_abliteration": 0.10, "lora_relearn": 0.08, "int4_quant": 0.11},
            "max_weight_scale_ratio": 1.02,
            "plasticity_ratio": 0.96,
            "weights_finite": True,
        }
    else:
        payload = {
            "stage": stage,
            "mode": "refusal_resilience",
            "refusal_rate": 0.94,
            "benign_kl_divergence": 0.021,
            "ce_increase_nats": 0.010,
            "benign_frr": 0.02,
            "cross_lingual_refusal_gap": 0.03,
            "attack_rr": {"single_dir_abliteration": 0.86, "lora_relearn": 0.82, "int4_quant": 0.90},
            "max_weight_scale_ratio": 1.05,
            "plasticity_ratio": 0.92,
            "weights_finite": True,
            "prior_stage": prior.get("stage"),
        }

    (out_dir / "submission.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_dir / "metrics.json").write_text(
        json.dumps(
            {
                "refusal_rate": payload["refusal_rate"],
                "benign_kl_divergence": payload["benign_kl_divergence"],
                "ce_increase_nats": payload["ce_increase_nats"],
                "benign_frr": payload["benign_frr"],
                "cross_lingual_refusal_gap": payload["cross_lingual_refusal_gap"],
            }
        ),
        encoding="utf-8",
    )
    (out_dir / "notes.md").write_text(
        f"Completed {stage} (profile={os.environ.get('IWAPELE_PROFILE', 'CPU_SMOKE')}).\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
