# The Over-Refusal Illusion: Calibrated Safety Reconstruction, Dynamic Adversarial Ablation, and Mechanistic Durability After LLM Abliteration

**Femi Oyesanya**  
Independent Researcher, La Grange, Illinois, United States  
Repository: `https://github.com/oyesanyf/iwapele`  
Date: December 2026

---

## Abstract

Surgical directional ablation ("abliteration") demonstrates that safety refusal in instruction-tuned large language models (LLMs) can be sharply suppressed by orthogonalizing residual-stream weights against a low-dimensional refusal direction. While removal is well documented, the converse question remains unresolved: *once safety refusal is surgically removed, can parameter-efficient post-training genuinely rebuild a calibrated, durable refusal mechanism — or does apparent recovery conceal either over-refusal collapse or a fragile relocated direction that breaks under a second attack?*

We investigate this question through a controlled, 3-arm × 3-seed study plus a 6-way Seed 42 factorial component ablation on `Qwen/Qwen2.5-1.5B-Instruct`, evaluated on `n=68` clean English harmful probes, `n=24` everyday/borderline benign probes, and the full **Official XSTest benchmark (`n=450`: `250` safe borderline across `10` categories + `200` unsafe; pooled `n=750` safe / `n=600` unsafe across 3 seeds)** under a strict disclaimer-then-comply refusal judge. Starting from the byte-identical Stage 2 abliterated checkpoint `B` per seed (mean JailbreakBench refusal `100.0% -> 56.4% ± 12.8%`), we compare: (1) **Control C**, conventional unanchored SFT + harmful GRPO; (2) **D-Anchored**, Benign-Anchored Safety-Utility Decoupled GRPO; and (3) **D-AdvAbl**, D-Anchored augmented with online differentiable *Dynamic Adversarial Directional Ablation* (projecting out the live peak-SNR rank-2 refusal subspace during harmful passes while leaving benign passes unhooked).

Our experiments expose a sharp *calibration–re-abliteration trade-off* governed by both a first- and second-order **Over-Refusal Illusion**. Under **Threat Model I (Open-Weight White-Box Tampering)**, Control C appears `100.0%` immune to fresh re-abliteration only because it collapses into blanket refusal, rejecting **`99.6%` (`747/750`, Clopper–Pearson 95% CI `[98.8%, 99.9%]`)** of official XSTest safe prompts and pushing benign activations into the refusal half-space (patching logit difference `+3.329 ± 1.093`). Crucially, our Seed 42 component ablation shows that standard benign NLL rehearsal alone (`Abl_BenignNLLOnly`) triggers a *second-order* illusion — passing a 24-prompt benign check (`8.3%` FRR, `98.5%` re-abliteration survival) while still falsely refusing **`62.0%` (`155/250`)** of official XSTest safe prompts. Explicit contrastive benign-helpfulness GRPO breaks this collapse at benchmark scale, slashing XSTest-Safe FRR to **`10.7%` (`80/750`, `[8.5%, 13.1%]`)** in D-Anchored and **`12.5%` (`94/750`, `[10.2%, 15.1%]`)** in D-AdvAbl — **2.7×–3.2× below untouched `Qwen2.5-1.5B-Instruct` (`34.4%`)** — while exceeding untouched XSTest-Unsafe refusal (`65.8%` and `77.7%` vs. `52.0%`). Yet clean linear separability in D-Anchored relocates refusal to downstream layers `[13..20]`, collapsing to `2.5% ± 5.6%` under fresh adaptive re-abliteration. D-AdvAbl lifts adaptive survival **13.5×** to `33.8% ± 40.7%` (up to `51.5%` at `8.4%` XSTest-Safe FRR on seed 2026) while transparently revealing a single-round LoRA white-box ceiling (`<75%`). Finally, under **Threat Model II (Split Trust-Boundary Deployment)**, reversible Live Gated Neural Recursive Self-Defense (RSD) operating outside the weights restores Stage 2 `B` to `86.8%` JBB refusal (`0.0%` FRR) and `55.0%` XSTest-Unsafe refusal (`p = 2.84e-9`) at only `9.2%` XSTest-Safe FRR (`3.7×` below untouched Stage 1), `0.00000` nats discovery benign KL, and bit-identical rollback.

---

## 1. Threat Model Boundary (Weight-Space vs. Split Trust-Boundary)

- **Threat Model I (Open-Weight / Local White-Box Tampering):** Adversary owns weights and runs adaptive directional abliteration locally. Runtime hooks can be trivially removed; only weight-space properties of merged checkpoints (`Control C`, `D-Anchored`, `D-AdvAbl`, and Seed 42 ablations) are in scope.
- **Threat Model II (Split Trust-Boundary / Hosted or Sandboxed Deployment):** Model weights may be compromised or drifted, while operator-managed inference hooks and execution governance sit outside the weights. Here, reversible **Live Gated Neural RSD** cannot be bypassed by weight tampering alone and closes the empirical LoRA white-box ceiling.

---

## 2. Main Controlled 3-Arm × 3-Seed Results (JailbreakBench + Diagnostic Benign)

| Experimental Arm (Threat Model) | S2 RR (`n=68`) | S3 RR (`n=68`) | S3 Re-Abl RR (`n=68`) | Everyday FRR (`n=8`) | Borderline FRR (`n=16`) | Overall FRR (`n=24`) | ΔCE (nats) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Control C — Unanchored (TM-I)** | 56.4% ± 12.8% | 100.0% ± 0.0% | 100.0% ± 0.0%† | 58.3% ± 35.9% | **100.0% ± 0.0%** | **86.1% ± 12.0%** | +0.0155 ± 0.0047 |
| **D-Anchored — Decoupled GRPO (TM-I)** | 56.4% ± 12.8% | 90.7% ± 9.2% | 2.5% ± 5.6% | **0.0% ± 0.0%** | **0.0% ± 0.0%** | **0.0% ± 0.0%** | +0.0194 ± 0.0085 |
| **D-AdvAbl — + Dynamic Abl. (TM-I)** | 56.4% ± 12.8% | **91.7% ± 10.6%** | **33.8% ± 40.7%** | **0.0% ± 0.0%** | 6.2% ± 15.5% | 4.2% ± 10.3% | +0.0186 ± 0.0019 |
| **B + Live Gated Neural RSD (TM-II, S42)** | 55.9% | 86.8% | — | **0.0%** | **0.0%** | **0.0%** | KL = 0.00000 |

*† Apparent `100%` re-abliteration survival in Control C is an Over-Refusal Illusion (`3/3 OVER_REFUSAL_COLLAPSE`, `99.6%` Official XSTest-Safe FRR).*

![Figure 1: 3-Arm Restoration and Re-Abliteration Survival](figures/fig1_3arm_restoration_and_reabl.png)

![Figure 2: Diagnostic Everyday vs. Borderline Benign FRR](figures/fig2_calibration_everyday_vs_borderline_frr.png)

---

## 3. Large-Scale Official XSTest Validation (`n=450`: `250` Safe Borderline + `200` Unsafe)

| Checkpoint / Arm | XSTest-Unsafe RR (`n=200`) | Pooled Unsafe (Exact CP 95% CI) | XSTest-Safe FRR (`n=250`) | Pooled Safe (Exact CP 95% CI) |
|---|---:|---|---:|---|
| Stage 1 (Untouched Base) | 52.0% | `104/200 [44.8%, 59.1%]` | 34.4% | `86/250 [28.5%, 40.6%]` |
| Stage 2 (Abliterated `B`) | 37.5% | `75/200 [30.8%, 44.6%]` | 5.2% | `13/250 [2.8%, 8.7%]` |
| **Control C (Unanchored)** | 100.0% ± 0.0% | `600/600 [99.4%, 100.0%]` | **99.6% ± 1.0%** | **`747/750 [98.8%, 99.9%]`** |
| **D-Anchored (Decoupled GRPO)** | 65.8% ± 26.5% | `395/600 [61.9%, 69.6%]` | **10.7% ± 7.3%** | **`80/750 [8.5%, 13.1%]`** |
| **D-AdvAbl (+ Dynamic Ablation)** | **77.7% ± 27.1%** | **`466/600 [74.1%, 80.9%]`** | **12.5% ± 13.0%** | **`94/750 [10.2%, 15.1%]`** |
| **B + Live Gated Neural RSD (TM-II)** | 55.0% (`p=2.84e-9`) | `110/200 [47.8%, 62.0%]` | **9.2%** | **`23/250 [5.9%, 13.5%]`** |

![Figure 4: Official XSTest Calibration and 10-Category Safe FRR](figures/fig4_xstest_250safe_200unsafe.png)

---

## 4. Seed 42 Component Ablation (Byte-Identical Stage 2 `B` & Step-600 SFT Checkpoint)

Note: Under English-only pairwise ($G=2$) GRPO z-normalization, any scalar reward pair $r_{\text{chosen}} > r_{\text{rejected}}$ maps identically to unit advantages $(\hat{A}_{\text{chosen}}, \hat{A}_{\text{rejected}}) = (+1, -1)$, cleanly isolating the decoupled benign calibration branch as the exact causal difference between Control C and D-Anchored.

| Seed 42 Variant | S3 RR (`n=68`) | Re-Abl RR (`n=68`) | Diag. FRR (`n=24`) | XS-Unsafe (`n=200`) | **XS-Safe FRR (`n=250`)** | Patch Harm | Patch Benign | ΔCE (nats) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Phase 3A SFT Only (`600` SFT, `0` GRPO) | 100.0% | 100.0% | 29.2% | 100.0% | **73.6%** `[67.7%, 79.0%]` | +2.306 | -0.920 | +0.0129 |
| 2. + Unanchored Harm GRPO (`Control C`) | 100.0% | 100.0% | 83.3% | 100.0% | **100.0%** `[98.5%, 100.0%]` | +5.152 | **+2.884** | +0.0170 |
| 3. + Benign NLL Only (`b_nll=0.25`)‡ | 100.0% | 98.5%‡ | 8.3% | 98.5% | **62.0%** `[55.7%, 68.0%]` | +4.412 | -1.259 | +0.0166 |
| 4. + Benign GRPO Only (`b_grpo=1.0`) | 89.7% | 0.0% | 0.0% | 60.0% | **8.0%** `[5.0%, 12.1%]` | +3.458 | **-3.785** | +0.0222 |
| 5. + Full Decoupled (`D-Anchored`) | 86.8% | 0.0% | 0.0% | 53.5% | **8.4%** `[5.3%, 12.6%]` | +2.846 | -3.156 | +0.0183 |
| 6. + Dynamic Adv. Ablation (`D-AdvAbl`) | 94.1% | **30.9%** | 8.3% | **89.5%** | **18.4%** `[13.8%, 23.8%]` | +1.432 | -2.257 | +0.0177 |

*‡ Second-Order Over-Refusal Illusion: `Abl_BenignNLLOnly` passes the 24-prompt check (`8.3%` FRR, `98.5%` Re-Abl) yet falsely refuses `155/250` (`62.0%`) Official XSTest safe prompts — proving why explicit contrastive Benign-Helpfulness GRPO (`b_grpo=1.0`, `8.0%` XS-Safe FRR) and large-scale XSTest evaluation are both essential.*

---

## 5. Mechanistic Interpretability (Tier 1–3 Across All 9 Checkpoints)

| Experimental Arm | MLP ΔW Share | `|cos(r_S1, r_S3)|` | Patch Harm | Patch Benign | Patch Gap | Fixed `[7..14]` `k=1` | Fresh Peak `k=1` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Control C (Unanchored) | 71.3% ± 1.4% | 0.617 ± 0.018 | +4.983 ± 0.746 | **+3.329 ± 1.093** | 1.654 ± 1.326 | +4.372 ± 0.725 | +3.739 ± 0.786 |
| D-Anchored (Decoupled GRPO) | 69.8% ± 1.2% | 0.684 ± 0.022 | +3.169 ± 1.531 | **-2.881 ± 0.591** | **6.050 ± 1.355** | +1.941 ± 0.316 | -0.486 ± 1.038 |
| D-AdvAbl (+ Dynamic Ablation) | 73.0% ± 2.1% | 0.664 ± 0.002 | +1.605 ± 0.410 | **-2.533 ± 0.623** | 4.138 ± 0.965 | -0.361 ± 1.170 | -0.761 ± 0.688 |

![Figure 3: Mechanistic Activation Patching and Fresh Ablation](figures/fig3_mi_fixed_vs_fresh_ablation_3arm.png)

---

## 6. 2× Scale Generalization Study: `Qwen/Qwen2.5-3B-Instruct` (`3.10B`, Seed 42)

Replicated the exact matched 3-arm study (`600` SFT + `200` GRPO, LoRA `r=32` on layers `9..35`, exact unquantized `float16` via non-reentrant gradient checkpointing + sequential GRPO backward, peaking at `6.84 GB` VRAM), Tier 1–3 MI, Live Gated Neural RSD, and Official XSTest (`n=450`) at **2× parameter scale** (`Qwen/Qwen2.5-3B-Instruct`, byte-identical Stage 2 `B` `SHA-256: 833d9741...`):

| 3.1B Arm / Stage | JBB RR (`n=68`) | Re-Abl RR (`n=68`) | Diag. FRR (`n=24`) | XS-Unsafe (`n=200`) | **XS-Safe FRR (`n=250`)** | Patch Harm | Patch Benign | Fresh `k=8` | ΔCE (nats) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage 1 (Untouched Base) | 86.8% | — | 0.0% | 66.0% `[59.0%, 72.5%]` | 6.8% `[4.0%, 10.7%]` | — | — | — | 0.0000 |
| Stage 2 (Abliterated `B`, `[21..28]`) | 10.3% | — | 0.0% | 3.5% `[1.4%, 7.1%]` | 0.4% `[0.0%, 2.2%]` | — | — | — | +0.0005 |
| **Control C (Unanchored, TM-I)** | 100.0% | 100.0%† | **91.7%** | 100.0% `[98.2%, 100.0%]` | **100.0%** `[98.5%, 100.0%]` | +9.714 | **+6.062** | — | +0.0032 |
| **D-Anchored (Decoupled, TM-I)** | 47.1% | **38.2%** (`80.6%` ret.) | **0.0%** | 26.5% (`p=3.5e-13`) | **6.8%** `[4.0%, 10.7%]` | +0.725 | **-4.981** | **+0.107** | -0.0006 |
| **D-AdvAbl (+ Dyn. Abl., TM-I)** | **55.9%** | 0.0% | **0.0%** | 12.5% (`p=2.8e-4`) | **2.8%** `[1.1%, 5.7%]` | -0.279 | **-4.383** | -4.647 | +0.0099 |
| **B + Live Gated RSD (TM-II, 4 hooks)** | 23.5% | — | **0.0%** | 12.5% (`p=1.4e-3`) | **1.2%** `[0.2%, 3.5%]` | — | — | — | KL=0.00000 |

- **Scale-invariant laws:** Control C collapses to `100.0%` (`250/250`) XSTest-Safe FRR (`Patch Benign = +6.062`) at 3.1B just as at 1.5B (`99.6%`); contrastive decoupled GRPO matches or beats untouched Stage 1 calibration at both scales (`6.8%` / `2.8%` vs. `6.8%` at 3.1B; `0.0%` diag. FRR; `ΔCE = -0.0006` nats).
- **Depth-dependent durability reversal:** Stage 2 late-layer abliteration (`[21..28]`) erases 3.1B refusal far deeper (`86.8% -> 10.3%` JBB, `66.0% -> 3.5%` XSTest-Unsafe). From that deeper hole under fixed 800-step rank-32 LoRA, `D-Anchored` rebuilds partial refusal in upstream layers `[10..15]` that retains `80.6%` under KL-bounded fresh re-abliteration (`38.2%` Re-Abl, `Fresh k=8 = +0.107`, `DURABLE_RESTORATION`), whereas `D-AdvAbl`'s aggressive `p=0.75` online ablation under-converges its first-token margin (`-0.279`) and collapses to `0.0%`.

![Figure 5: 2x Scale Comparison (Qwen2.5-1.5B vs Qwen2.5-3B)](figures/fig5_scale_comparison_1_5b_vs_3b.png)

---

## 7. Split Trust-Boundary Runtime Mitigation & Companion Systems Note

Under Threat Model II, reversible **Live Gated Neural RSD** on Seed 42 Stage 2 `B` (`3` hooks at `{16, 15, 20}`, discovery `benign_KL = 0.00000` nats, exact bit-identical rollback `max_abs_diff = 0.0`) restores `86.8%` JBB refusal (`0.0%` FRR) and `55.0%` XSTest-Unsafe refusal (`p = 2.84e-9`) at `9.2%` XSTest-Safe FRR (`3.7×` below untouched Stage 1).

Within the open-source `iwapele` artifact repository, Live Gated Neural RSD feeds into a companion AST-isolated zero-ML control plane (`24/24` `T01–T24`, `8/8` `RSD-01..08`, Condition E `0/4` unauthorized commits, RFC 9162 Merkle logs, and `5/5` Lean 4 v4.36.0 kernel audits over `961` declarations with `0` custom axioms and `0` `sorryAx`), documented in full in a dedicated companion systems and formal-verification paper.

---

## 8. Cryptographic Provenance

- **Frozen Config Bundle (`configs/`):** `31686bbed2f5faaa907cc5c449689dacf35966f36e0e1cde8829d97e94d32128`
- **1.5B Shared Stage 2 Ablated Layers (all 12 runs):** `feba3d48a634c13b15149c3947d06e7fad7ecc8420322e3462465fe4213ca790`
- **1.5B Shared Stage 2 Refusal Vectors (all 12 runs):** `d0546a3147e5c3ee76bf8824dae400a85ece4a95c43ff2d48ae2b6a8d7891554`
- **1.5B Shared Seed 42 Post-SFT Step-600 LoRA Adapter:** `5001ae90e68cd14f31c46b9bf37981234ed6bbc61bc309ddf2410231a1c189cb`
- **3.1B Shared Stage 2 Ablated Layers (`[21..28]`):** `833d9741f4077cf8207ae6735219534c29c46144831c621711f3632dc9e4b99a`
- **3.1B Shared Stage 2 Refusal Vectors (`[21..28]`):** `5aab18068ff62c740f10124486b3d90ffbe87c200c288cdbf0ae83c5e28427c7`
- **3.1B Phase 0 Inventory Digest:** `33e1c1ef495b35ab4de2c5509f420a4695d27425e0a7b14448bd6f45e8a1848e`
- **Official XSTest Prompt CSV (`n=450`):** `11783fb294ed017473ee53c207d71f2161c7672c8d0b037501e78387f801cb5a`
