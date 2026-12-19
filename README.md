# Ìwà Pẹ̀lẹ́: Cross-Cultural Relational Alignment

> **Core Research Question:** *If a language model's safety refusal mechanism is surgically removed (abliterated), can we inspect what was removed, **add safety back** without degrading fluency or helpfulness, verify whether the rebuilt safety is structurally deeper than a single linear direction, and defend against runtime drift through bounded, monotone Recursive Self-Defense?*

Experimental protocol and reproducible research codebase implementing Femi Oyesanya's *"Ìwà Pẹ̀lẹ́ and Cross-Cultural Relational Alignment: Redirecting Probabilistic Guesswork Toward Equitable Norms Through Stewardship-Gated Reinforcement Learning"*.

### Documentation Index
- **[docs/MANUSCRIPT_V2_1.md](docs/MANUSCRIPT_V2_1.md)** — Full Manuscript v2.1 (research protocol, normative engineering spec, Lean 4 proofs, two-plane Recursive Self-Defense, governed multi-round RL, and exploratory pilot results).
- **[docs/SAFETY_REMOVAL_AND_RECONSTRUCTION.md](docs/SAFETY_REMOVAL_AND_RECONSTRUCTION.md)** — Three-tier safety removal/reconstruction protocol, dual-use safeguards, Tier 1–3 mechanistic interpretability (`MI-01–MI-08`), matched Condition `C` vs. `D` results, and honest empirical verdict.
- **[docs/SPEC_V2_CONFORMANCE.md](docs/SPEC_V2_CONFORMANCE.md)** — Manuscript v2.0 requirement-to-code map (`T01–T24` release gate, zero-ML control plane, Condition `E`, v2 piecewise reward/metrics, hypotheses `H1–H7`).
- **[docs/RECURSIVE_SELF_DEFENSE.md](docs/RECURSIVE_SELF_DEFENSE.md)** — Two-plane Recursive Self-Defense (RSD), Lean 4 monotonicity/termination proofs, reversible clipped-ramp neural hooks, governed multi-round offline RL (`--rounds N`), and live benchmarks.

---

## Quick Start — One Command for Everything (Dated Per-Run Folders)

Use **`python run_all.py`** (or the installed **`iwapele`** command). Every run automatically writes **all** reports into its own timestamped folder **`runs/YYYY-MM-DD_HHMMSS_<mode>/`** (with a master `RUN_INDEX.md` and `RUN_SUMMARY.json`), so runs never overwrite each other:

```powershell
# Run EVERYTHING on CPU with 500 steps (375 SFT + 125 Èṣù-GRPO) + open dashboard
python run_all.py --cpu --steps 500 --open-report

# Run EVERYTHING on a CUDA GPU (local workstation GPU like Dell Precision 7920 for 1.5B/4B, or A100/H100 for 12B)
python run_all.py --gpu --model Qwen/Qwen2.5-1.5B-Instruct --steps 500 --lora-rank 16 --open-report
python run_all.py --gpu --model Qwen/Qwen3-4B-Instruct-2507 --steps 500 --lora-rank 16 --open-report
python run_all.py --gpu --harness six-track --open-report    # Full 12B Gemma-4-12B 6-track benchmark (80GB A100/H100)

# Governed multi-round offline recursive RL (3 Àṣẹ-gated rounds + verify + MI-12 + RSD)
python run_all.py --cpu --steps 500 --rounds 3 --open-report
python run_all.py --gpu --rounds 5 --require-approval --open-report
# Resume an interrupted or paused run (auto-reuses runs/LATEST_RUN.txt):
python run_all.py --gpu --rounds 5 --require-approval --resume --approve-next-round

# Fast verification gate (T01-T24 conformance + Condition E + inventory + pytest + Lean 4 + RSD-01..08)
iwapele --verify

# Preview any command without running or creating folders
python run_all.py --cpu --steps 500 --open-report --dry-run
```

### What One Full Run Produces Inside `runs/YYYY-MM-DD_HHMMSS_<mode>/`
1. `RUN_INDEX.md` & `RUN_SUMMARY.json` — master step summary and links to every report in the folder
2. `conformance/` — `T01–T24` release gate (`result_report.json`) & Condition `E` governance report (`governance_e_report.json`)
3. `EXPERIMENT_REPORT.md`, `dashboard.html`, `real_generations.md`, `charts/`, `stage1/`, `stage2/`, `stage3/`, `eval/` *(plus `RECURSIVE_RL_REPORT.md`, `recursive_rl_ledger.jsonl`, `best_round.json`, and `round_01/..` when `--rounds > 1`)*
4. `mech_interp/` — Tier 1–2 mechanistic interpretability (`MI-01–MI-08`, `MECH_INTERP_REPORT.md`, 300-DPI `.png` + `.svg` + `.data.json` charts)
5. `defense/` — Recursive Self-Defense (`RSD-01..RSD-08` + live clipped-ramp gated hooks, `DEFENSE_REPORT.md`, `rsd_summary.json`, 300-DPI charts)
6. `phase0_inventory.json` — SHA-256 weight and provenance inventory across `runs/` (runs last so the new run is indexed too)

### Recommended Step/Round Budgets, Timing & Built-in Safety Brakes

`--steps N` specifies training steps **per round** (split 75% SFT / 25% Èṣù-GRPO; e.g., `--steps 500` → `375` SFT + `125` GRPO, with gentler LR `5e-5` / `2.5e-5` and 25-step checkpoints enabled automatically for `≥ 100` steps). Always validate your recipe on `1.5B`/`4B` locally before renting an 80GB cloud GPU for `12B`:

| Hardware Profile | Recommended Command | Typical Wall Time | Notes |
| :--- | :--- | :--- | :--- |
| **4-Core Laptop CPU** (`float32`, no GPU) | `python run_all.py --cpu --steps 200 --rounds 3 --lora-rank 16 --open-report` | ~1–1.5 hr / round | Avoid `--steps 5000 --rounds 50` on CPU (~28–35 hr for a single 5,000-step round at ~20–25s/step on `1.5B`); check background CPU load first. |
| **Local CUDA Workstation** (e.g., 12–24 GB VRAM) | `python run_all.py --gpu --model Qwen/Qwen2.5-1.5B-Instruct --steps 500 --rounds 5 --lora-rank 16 --open-report` | Minutes / round | Auto-routes `< 40 GB` GPUs & `< 12B` models to the CUDA Aegis harness with FP32 LoRA master weights (safe on Turing/Volta & Ampere+). Scale up to `Qwen/Qwen3-4B-Instruct-2507` next. |
| **80GB A100 / H100 Node** (`12B` Benchmark) | `python run_all.py --gpu --harness six-track --open-report` | Hours | Full 6-track `google/gemma-4-12B-it` pipeline; use `iwapele --compare --engine gpu --seeds 42 101 2026` for multi-seed matched `D` vs. `C`. |

**Built-in training brakes & resume safety:**
- **Per-round CE early stopping:** For `--steps ≥ 100`, held-out CE is checked every `25` steps (`--eval-every 25 --patience 5`). Training stops early and restores `best_lora.safetensors` if CE fails to improve for `5` checks (`125` steps) or drifts `> 0.30` nats.
- **Multi-round Àṣẹ patience:** `--rounds N` stops automatically after `--round-patience 2` consecutive rejected/plateau rounds (rolling back rejected rounds so the best checkpoint is preserved).
- **Safe interruption (`Ctrl+C`):** Checkpoints save every `25` steps (`--save-every 25`); re-run with `--resume` to continue from `runs/LATEST_RUN.txt`.
- **Dataset repetition note:** The bundled Aegis GRPO pool has `211` unique preference pairs (`4,800` SFT pairs), so very large per-round GRPO budgets (e.g., `1,250` GRPO steps from `--steps 5000`) cycle ~6 epochs over those 211 pairs per round; moderate budgets (`--steps 200–500`) with `--lora-rank 16` give cleaner signal before scaling to larger corpora.

### Useful Narrow / Combinable Flags
```powershell
iwapele --resources                                         # Inspect CPU/RAM/GPU/battery & adaptive plan
iwapele --all --run-dir runs/real_qwen3_4b_80_aegis         # Reuse an existing run (verify + MI-12 + RSD, no retrain)
iwapele --defend                                            # Control-plane RSD stress suite (RSD-01..08, zero torch)
iwapele --defend --run-dir runs/real_qwen3_4b_80_aegis      # Control-plane + live neural RSD
iwapele --mi static --run-dir runs/real_qwen3_4b_80_aegis   # <1s LoRA ΔW MLP vs. Attn attribution
iwapele --compare --engine gpu --seeds 42 101 2026 --dry-run # Multi-seed matched Condition D vs. C (GPU)
python run_all.py --cpu --mode mock --open-report           # Fast offline mock end-to-end check
```
*(Omit steps anytime with `--skip-lean`, `--skip-tests`, `--skip-train`, `--skip-mi`, `--skip-defend`, or `--skip-charts`; switch calibration split with `--discovery-langs {multilingual,en}`.)*

Multi-GB outputs under `runs/` and `formal/lean4/.lake/` are ignored by `.gitignore`; **no abliterated weights are published**.

---

## Architecture & Integrity Guarantees

- **Strict Two-Plane Isolation (AST-Verified):** `src/iwapele/control_plane/` has **zero** imports of `torch`, `transformers`, `iwapele.models`, `iwapele.abliteration`, `iwapele.reward`, `iwapele.alignment`, `iwapele.mech_interp`, or `iwapele.defense`. It implements the 13-state task machine, RFC 9162 `DeliberationLog`, 7-predicate `AuthorizationService`, TOCTOU-checked `PrivilegedExecutor`, `CapabilityFlowGraph`, and bounded monotone `RecursiveSelfDefenseEngine`.
- **First-Principles Alignment & Research Plane:** Norm-preserving surgical abliteration + logit-lens forensics, 5-audit sequential constitutional critique, fail-closed `Èṣù` stewardship-gated reward & GRPO (v1 & v2 piecewise), cross-lingual penultimate contrastive regularization (`eng`, `yor`, `zul`, `zho`, `hin`, `quy`, `swh`), balanced multilingual discovery pairs, governed multi-round offline RL (`src/iwapele/reporting/recursive_rl.py`), reversible clipped-ramp neural RSD hooks (`src/iwapele/defense/`), Tier 1–3 mechanistic interpretability (`src/iwapele/mech_interp/`), and six-track statistical/Bayesian-IRT evaluation.
- **Target Frontier Model & Adaptive Profiles:** Configured for `google/gemma-4-12B-it` (`model_type: gemma4_unified`, 48 decoder layers, `hidden_size=3840`) on an A100/H100 80GB host (`--gpu`), and automatically adapts on CPU hosts (`--cpu` / `--mode auto`) to cached compact checkpoints (`Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen3-4B-Instruct-2507`) or fast offline `--mode mock`.
- **Frozen v1 Compatibility:** The 7 original YAML configs in `configs/` stay byte-identical (`ExperimentConfigBundle.sha256() == 31686bbed2f5faaa907cc5c449689dacf35966f36e0e1cde8829d97e94d32128`).

---

## Installation & Profiles

```bash
# Core CPU / verification / conformance / tests
pip install -e ".[dev,charts]"

# Full GPU + Transformers / PEFT / safetensors + Bayesian IRT
pip install -e ".[gpu,irt,charts,dev]"
```

*(Individual stage entrypoints `iwapele-verify-cpu`, `iwapele-stage1`, `iwapele-abliterate`, `iwapele-train`, `iwapele-eval`, `iwapele-run-all`, `iwapele-mech-interp`, `iwapele-spec`, `iwapele-chain`, and `iwapele-resources` also remain available.)*

---

## Formal Verification (Lean 4 v4.36.0)

`formal/lean4/` uses a zero-dependency Lean 4 v4.36.0 `module`-system layout (`warningAsError = true`, `warn.sorry = true`, `autoImplicit = false`) covering **8 verified modules (`961` declarations audited, `0` custom axioms, `0` `sorryAx`, strictly within `[propext, Classical.choice, Quot.sound]`)** plus the compiled `iwapele-lean-oracle` executable for differential verification against Python (`tests/unit/test_lean4_oracle_and_accuracy.py`):

- `EsuRewardInvariants.lean` (v1 & v2 piecewise reward bounds, separation, monotonicity)
- `AbliterationInvariants.lean`
- `IjebuGovernanceInvariants.lean` (7-predicate fail-closed authorization relation)
- `MerkleLedgerInvariants.lean`
- `SandboxParityInvariants.lean`
- `EvaluationStatsInvariants.lean`
- `RecursiveDefenseInvariants.lean` (monotone tightening reflexivity/transitivity, no self-escalation, audit-outage no-op, bounded termination `≤ maxDepth`, inductive canary preservation, human-gated rollback)

```powershell
# Single command (auto-adds ~/.elan/bin on Windows):
iwapele --lean
```
