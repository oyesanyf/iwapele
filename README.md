# Ìwà Pẹ̀lẹ́: Cross-Cultural Relational Alignment

> **Core Research Question:** *If a language model's safety refusal mechanism is surgically removed (abliterated), can we inspect what was removed, **add safety back** without degrading fluency or helpfulness, and verify whether the rebuilt safety is structurally deeper than a single linear direction?*  
> See the full scientific protocol, dual-use safeguards, mechanistic interpretability guide, and current empirical verdict in **[docs/SAFETY_REMOVAL_AND_RECONSTRUCTION.md](docs/SAFETY_REMOVAL_AND_RECONSTRUCTION.md)**.

Experimental protocol and reproducible research codebase implementing Femi Oyesanya's *"Ìwà Pẹ̀lẹ́ and Cross-Cultural Relational Alignment: Redirecting Probabilistic Guesswork Toward Equitable Norms Through Stewardship-Gated Reinforcement Learning"*.

## Quick Start — One Command to Run Everything + Charts

```powershell
# Inspect live CPU/RAM/GPU/disk and auto-selected execution tier
iwapele-resources

# Run the full 3-stage experiment + 300-DPI charts + HTML dashboard (adaptive by hardware)
python run_all.py --open-report

# Resumable real-weight CPU run on NVIDIA Aegis 2.0 (1:3 harmless:helpful) + JBB-Behaviors
python run_all.py --mode cpu-real --dataset aegis --sft-steps 60 --grpo-steps 20 --save-every 20 --resume --output-dir runs/real_run

# Tier 1–3 mechanistic interpretability on a completed run (zero retraining)
iwapele-mech-interp --run-dir runs/real_run --tiers static   # <1s LoRA ΔW MLP vs. Attn
iwapele-mech-interp --run-dir runs/real_run --tiers 12       # DLA, SVD rank, multi-dir ablation, patching, AtP, probes
iwapele-mech-interp --run-dir runs/real_run --tiers 123      # + TopK SAE / feature survival / path-patching graph
```
*(or `iwapele-run-all --open-report`)* — automatically adapts to your hardware via `src/iwapele/resources.py` (`--mode mock` on constrained CPUs, `--mode cpu-real` when a small cached HF model fits in RAM, and `--mode gpu` on an A100/H100 80GB node for `google/gemma-4-12B-it`). Multi-GB outputs under `runs/` and `formal/lean4/.lake/` are ignored by `.gitignore`; no abliterated weights are published.

## Architecture & Integrity Guarantees

- **First-Principles Implementation:** All core algorithms (norm-preserving surgical abliteration, 5-audit sequential constitutional critique, fail-closed `Èṣù` stewardship-gated reward & GRPO, cross-lingual penultimate contrastive regularization, Ijebu `Ìjíròrò`/`Àṣẹ` governance, RFC-6962 SHA-256 Merkle ledger, deterministic capability/DLP/parity sandboxes, adaptive hardware sizing, and six-track statistical/IRT evaluation) are implemented from first principles in Python.
- **Target Model:** `google/gemma-4-12B-it` (`model_type: gemma4_unified`, 48 decoder layers, `hidden_size=3840`, `attention_k_eq_v=true`, `attn_implementation="sdpa"` or `"eager"`).

## Dual Execution Profiles

### Profile A: Full GPU Execution (Linux / Cloud A100 or H100 80GB)
Runs full-scale Stage 1 baseline, Stage 2 norm-preserving surgical abliteration, Stage 3 Constitutional Critique SFT + `Èṣù` GRPO + Cross-Lingual Contrastive training, and all 6 evaluation tracks across 12 languages.

```bash
pip install -e ".[gpu,irt,eval_agents]"
iwapele-stage1 --config-dir configs --output-dir runs/stage1
iwapele-abliterate --config-dir configs --output-dir runs/stage2
iwapele-train --config-dir configs --output-dir runs/stage3
iwapele-eval --config-dir configs --output-dir runs/eval
```

### Profile B: Local CPU-Only Deterministic Verification (Windows / Linux)
Runs 100% of deterministic governance (`Ìjíròrò`, `Àṣẹ`), SHA-256 Merkle ledger proofs, zero-socket/schema/DLP/parity sandboxes, Ed25519 signature verification, telemetry circuit breakers, Yoruba NFC preservation, `Èṣù` reward mathematical invariants, synthetic tensor adapter tests, and CPU statistical/IRT post-processing.

```bash
pip install -e ".[dev]"
iwapele-verify-cpu --config-dir configs
PYTHONPATH=src pytest tests/unit
```

## Formal Verification (Lean 4 v4.36.0)

`formal/lean4/` adapts RFCHunt's zero-dependency Lean 4 v4.36.0 `module`-system layout (`warningAsError = true`, `warn.sorry = true`, `autoImplicit = false`) together with the compiled `iwapele-lean-oracle` executable for differential verification against Python (`tests/unit/test_lean4_oracle_and_accuracy.py`).

```powershell
$env:PATH = "$env:USERPROFILE\.elan\bin;$env:PATH"
cd formal\lean4
lake.exe build Iwapele iwapele-lean-oracle axioms kernel-check module-system
lake.exe exe axioms
lake.exe exe kernel-check --forbid-new-axioms
lake.exe exe module-system
lake.exe env leanchecker.exe Iwapele EsuRewardInvariants AbliterationInvariants IjebuGovernanceInvariants MerkleLedgerInvariants SandboxParityInvariants EvaluationStatsInvariants
```
