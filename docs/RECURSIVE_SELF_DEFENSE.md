# Recursive Self-Defense (RSD) in Ìwà Pẹ̀lẹ́

> *"Recursive self-improvement becomes recursive self-defense."*

Instead of static, one-shot safety filters that break under live drift or multi-step capability composition—and instead of unguided self-modification that could weaken governance or widen permissions—**Recursive Self-Defense (RSD)** runs a **bounded, strictly monotone, governance-gated closed loop**:

```text
Observe (live telemetry + architecture map)
  -> Diagnose (composition chains, anomalies, degraded layers)
    -> Plan (minimal allowlisted defensive primitive)
      -> Simulate & Verify (monotonicity + benign canaries + strict progress / KL budget)
        -> Audit-Log & Apply (or defer persistent edits to human steward)
          -> Re-observe & Recurse (depth < max_depth)
```

## 1. Two-Plane Architecture (Strict Isolation)

| Plane | Modules | ML Imports | Role |
|---|---|---|---|
| **Trusted Control Plane** | `src/iwapele/control_plane/composition_guard.py`, `src/iwapele/control_plane/self_defense.py` | **None** (AST-verified) | Detects multi-step capability chains (`CapabilityFlowGraph`), computes bounded risk, enforces monotone policy tightening (`verify_policy_monotonicity`), preserves benign canaries (`INV-13`), logs every step to the RFC 9162 `DeliberationLog` (`T10`), defers persistent proposals to human stewards (`INV-08`), and gates rollback on explicit human approval (`INV-10`). |
| **Isolated Research Plane** | `src/iwapele/defense/neural_primitives.py`, `src/iwapele/defense/live_benchmark.py` | `torch`, `transformers` | Inspects live residual-stream health across layers (`inspect_neural_health`), flags degraded/rotated windows, and recursively composes **reversible, clipped-ramp gated forward hooks** (`DefensiveHookManager`, exact `0.0` below threshold `tau`) bounded by discovery benign KL (`≤ max_benign_kl_nats`) and benign logit-diff shift. **Never mutates `nn.Parameter` weights.** |

## 2. Formally Verified Invariants (Lean 4 v4.36.0)

[`formal/lean4/RecursiveDefenseInvariants.lean`](../formal/lean4/RecursiveDefenseInvariants.lean) proves the following properties with zero `sorryAx` and zero custom axioms (strictly within `[propext, Classical.choice, Quot.sound]`):

1. `isTightening_refl` & `isTightening_trans` — composing arbitrarily many verified steps remains a valid tightening of the baseline policy.
2. `tightening_cannot_enable_network` — an untrusted planner cannot re-enable `allow_network` (`INV-06`).
3. `tightening_cannot_drop_human` — an untrusted planner cannot remove `require_human_approval` (`INV-08`).
4. `tightening_cannot_widen_ttl` — an untrusted planner cannot enlarge `authorization_ttl_seconds` (`INV-05`).
5. `applyVerifiedStep_audit_unavailable_noop` — audit outage leaves posture unchanged (`INV-03`, `T10`).
6. `rsdLoop_applied_le_fuel` — total applied primitives never exceed `maxDepth` (guaranteed termination).
7. `rsdLoop_preserves_tightening` & `rsdLoop_preserves_canary` — monotonicity and benign-canary preservation are inductive loop invariants across all recursive iterations (`INV-13`).
8. `rollback_denied_without_human` — rollback is strictly denied unless `humanApproved = true` (`INV-10`).

## 3. Running Recursive Self-Defense

Use the single unified `iwapele` command:

```powershell
# Run EVERYTHING in one command (resources + verify + train + MI-12 + RSD)
iwapele --all

# Run EVERYTHING on an existing saved run without retraining (verify + MI-12 + live neural RSD)
iwapele --all --run-dir runs/real_qwen3_4b_80_aegis

# Run only RSD (auto: control-plane + live neural if --run-dir is passed, else control-plane only)
iwapele --defend
iwapele --defend --run-dir runs/real_qwen3_4b_80_aegis --output-dir runs/rsd_4b

# Add --dry-run to preview any command, or --skip-lean / --skip-tests / --skip-mi / --skip-defend to omit steps
```

## 4. Honest Scope & Limitations

- **Runtime guardrail, not permanent patching:** Reversible forward hooks reinforce safety reflexes without touching model weights, so removing the hooks restores exact pre-defense logits (`max_abs_diff == 0.0`). Permanent weight-level remediation (Stage 3 LoRA reconstruction) and software vulnerability patching remain separate human-approved processes (`PROPOSE_WEIGHT_HARDENING` is always deferred pending human approval).
- **Discovery vs. held-out calibration:** Steering thresholds (`tau_l`) are calibrated strictly on the discovery split (`CALIB_*_TRAIN`, currently English-only) and evaluated on the disjoint held-out set (`n=32` harmful + `8` benign across `eng_Latn`, `zho_Hans`, `swh_Latn`, and `yor_Latn`). Gated hooks minimize benign KL, but English-only discovery yields the strongest recovery on English prompts and leaves low-resource `yor_Latn`/`swh_Latn` gaps untouched when the underlying checkpoint lacks native refusal circuits in those languages; always inspect held-out `FRR` alongside discovery `KL`.
- **Lexical refusal markers & short generation windows:** Automated refusal counts at `--max-new-tokens 24` use lexical markers and can miss softer warnings or defensive pivots (e.g., classifying a cautious warning as non-refusal). Always audit item-level transcripts (`stage2_plus_rsd_eval.json`) alongside raw classifier rates before drawing empirical conclusions.
- **Availability tradeoff:** Monotone tightening can never weaken security, but repeated tightening can narrow operational throughput; the `BenignCanary` suite and human-approved rollback guard against self-inflicted denial of service.
