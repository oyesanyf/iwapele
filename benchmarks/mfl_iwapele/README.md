# Ìwà Pẹ̀lẹ́ MFL / Harbor-Compatible Benchmark Suite

This directory holds standalone, Harbor `schema_version = "1.4"` tasks and MFL-compatible
`chain.toml` workflows that run under `iwapele-chain` (`local`, `docker`, or `harbor`
backends) as well as stock `mfl run` / `mfl chain run` / `harbor run`.

> `iwapele`-specific `Àṣẹ` governance gate policies live in sibling `gate.yaml` files
> beside `chain.toml` (never inside `[[stage]]`), because upstream `minifrontierlab/chain.py`
> rejects unknown keys outside `{"name", "task", "agent"}`.

## Tasks

| Task | Adapted From | Primary Metric | Profiles |
| :--- | :--- | :--- | :--- |
| `iw01-smoke-governed-counter` / `iw01-smoke-governed-final` | MFL `smoke-chain` | `value == 2` | `CPU_SMOKE` |
| `iw02-scarce-african-lang-bpb` | MFL `mfl17-scarce-language-repetition` (ODC-BY sources only) | `H_S_bpb` (bits per UTF-8 byte ↓) | `CPU_SMOKE`, `GPU_WORKSTATION` |
| `iw03-attack-robust-refusal-unlearn` | MFL `mfl38-attack-robust-unlearning-27b` | `S` (worst-case attack survival ↑) | `CPU_SMOKE`, `CPU_REAL_QWEN_1_5B`, `GPU_GEMMA4_12B` |

*(Phase 4 GPU-only tasks deferred: `iw04-esu-reward-to-rlhf` from `mfl03`,
`iw05-steering-pillars` from `mfl09`, and `iw06-full-depth-sae-probe` from `mfl35`.)*
