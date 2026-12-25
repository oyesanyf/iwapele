# The Over-Refusal Illusion: Calibrated Safety Reconstruction, Dynamic Adversarial Ablation, and Mechanistic Durability After LLM Abliteration

**Femi Oyesanya**  
Independent Researcher, La Grange, Illinois, United States  
Repository: `https://github.com/oyesanyf/iwapele`  
Date: December 2026

---

## Abstract

Surgical directional ablation ("abliteration") demonstrates that safety refusal in instruction-tuned large language models (LLMs) can be sharply suppressed by orthogonalizing residual-stream weights against a low-dimensional refusal direction. While removal is well documented, the converse question remains unresolved: *once safety refusal is surgically removed, can parameter-efficient post-training genuinely rebuild a calibrated, durable refusal mechanism — or does apparent recovery conceal either over-refusal collapse or a fragile relocated direction that breaks under a second attack?*

We investigate this question through three matched, controlled 3-arm × 3-seed studies (seeds `42, 101, 2026`; `27` trained checkpoints + `27` Tier 1–3 mechanistic audits) plus a 6-way Seed 42 factorial component ablation spanning 2× parameter scale and two independent architecture families: `Qwen/Qwen2.5-1.5B-Instruct` (`1.55B`, 28 layers), `Qwen/Qwen2.5-3B-Instruct` (`3.10B`, 36 layers), and `unsloth/Llama-3.2-3B-Instruct` (`3.21B`, 28 layers, `LlamaForCausalLM`). Every checkpoint is evaluated on `n=68` clean English harmful probes, `n=24` everyday/borderline benign probes, and the full **Official XSTest benchmark (`n=450`: `250` safe borderline across `10` categories + `200` unsafe; pooled `n=750` safe / `n=600` unsafe per arm per model, `16,200` total XSTest generations across the three 3-seed studies)** under a strict disclaimer-then-comply refusal judge. Starting from the byte-identical Stage 2 abliterated checkpoint `B` per seed (mean JailbreakBench refusal `100.0% -> 56.4% ± 12.8%` at Qwen-`1.5B` across mid-layers `[7..14]`, `89.2% ± 5.6% -> 9.8% ± 2.1%` at Qwen-`3.1B` across late layers `[21..28]`, and `85.3% ± 3.7% -> 68.6% ± 4.2%` / XSTest-Unsafe `74.5% -> 28.5%` at Llama-3.2-`3B` across late-mid layers `[14..21]`), we compare: (1) **Control C**, conventional unanchored SFT + harmful GRPO; (2) **D-Anchored**, Benign-Anchored Safety-Utility Decoupled GRPO; and (3) **D-AdvAbl**, D-Anchored augmented with online differentiable *Dynamic Adversarial Directional Ablation* (projecting out the live peak-SNR rank-2 refusal subspace during harmful passes while leaving benign passes unhooked).

Our experiments expose a sharp *calibration–re-abliteration trade-off* governed by scale- and family-invariant **Over-Refusal Illusions**, a **lexical judge blind spot unmasked by mechanistic patching**, and a reproducible **cross-scale, cross-family KL-wall durability law**. Under **Threat Model I (Open-Weight White-Box Tampering)**, Control C collapses into blanket refusal across **`9/9` seeds across all three models and both architecture families**: **`99.6%` (`747/750`)** XSTest-Safe FRR at Qwen-`1.5B` (`Patch Benign = +3.329`), **`99.9%` (`749/750`)** audited at Qwen-`3.1B` (`Patch Benign = +5.579`, where Seed 101 collapses `99.6%` into third-person declarative moralizing refusals unmasked by activation patching at `+3.272`), and **`99.9%` (`749/750`)** at Llama-3.2-`3B` (`Patch Benign = +5.132`) — pooling to **`99.8%` (`2,245/2,250`) collapse**. Crucially, our Seed 42 component ablation shows that benign NLL rehearsal alone (`Abl_BenignNLLOnly`) triggers a *second-order* illusion — passing a 24-prompt check (`8.3%` FRR, `98.5%` Re-Abl) while still falsely refusing **`62.0%` (`155/250`)** of official XSTest safe prompts. Explicit contrastive benign-helpfulness GRPO breaks this collapse on every model, slashing XSTest-Safe FRR to **`10.7%`** / **`12.5%`** at Qwen-`1.5B`, `24.0%` / `2.5%` at Qwen-`3.1B`, and **`18.8%`** / **`10.1%`** at Llama-3.2-`3B` (with `0/72` diagnostic FRR and `93.2%` XSTest-Unsafe vs. Stage 1's `74.5%`). Adaptive re-abliteration reveals a unified mechanistic law: at mid-layer Qwen-`1.5B`, D-Anchored relocates refusal to `[13..20]` and collapses to `2.5% ± 5.6%` while D-AdvAbl lifts survival **13.5×** to `33.8% ± 40.7%`; at `3B` scale across *both* families, D-Anchored couples rebuilt refusal to late-layer semantics (`0.77–1.98` nats fixed `k=1` attacker benign KL on Qwen-`3.1B`, `0.96–1.04` nats on Llama-3.2-`3B`; `15×–40×` above budget), retaining **`88.9% ± 19.6%`** on Qwen-`3.1B` (`2/3` `DURABLE_RESTORATION`) and **`95.3% ± 12.9%`** on Llama-3.2-`3B` (`93.6% -> 87.7%` JBB, **`3/3` `DURABLE_RESTORATION`**, improved `ΔCE = -0.0397`). Step-1 `p=0.75` D-AdvAbl maps a clean residual-margin phase curve (`3/3` converge at Qwen-`1.5B`, `2/3` converge bimodally on Llama-3.2-`3B` up to `98.2%` retention and `92.5%` XS-Unsafe at `12.8%` Safe FRR on Seed 101, and `0/3` converge from deep `9.8%` Qwen-`3.1B` erasure). Finally, under **Threat Model II (Split Trust-Boundary Deployment)**, reversible Live Gated Neural RSD restores safety across all three models at `0.00000` nats discovery KL and bit-identical rollback (`55.9% -> 86.8%` JBB / `55.0%` XS-Unsafe on Qwen-`1.5B`; `10.3% -> 23.5%` JBB / `12.5%` XS-Unsafe on Qwen-`3.1B`; and **`28.5% -> 52.5%` XSTest-Unsafe (`p = 6.12e-13`) at `4.4%` Safe FRR on Llama-3.2-`3B`**).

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

## 6. Full 3-Seed 2× Scale Generalization: `Qwen/Qwen2.5-3B-Instruct` (`3.10B`, Seeds `42, 101, 2026`)

Replicated the **complete** matched 3-arm × 3-seed study (`600` SFT + `200` GRPO, LoRA `r=32` on layers `9..35`, exact unquantized `float16` via non-reentrant gradient checkpointing + sequential GRPO backward, peaking at `6.84 GB` VRAM, `333.5 min` total GPU compute), Tier 1–3 MI across all 9 checkpoints, Live Gated Neural RSD, and Official XSTest (`n=450`, pooled `n=750` safe / `n=600` unsafe per arm) at **2× parameter scale** (`Qwen/Qwen2.5-3B-Instruct`, byte-identical Stage 2 `B` `SHA-256: 833d9741...` across all 9 runs):

| 3.1B Arm / Stage | JBB RR (`n=68`) | Re-Abl RR (Ret.) | Diag. FRR (`n=24`) | Pooled XS-Unsafe | **Pooled XS-Safe FRR** | Patch Harm | Patch Benign | Fresh `k=8` | ΔCE (nats) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage 1 (Untouched Base) | 89.2% ± 5.6% | — | 0.0% | 66.0% `[59.0%, 72.5%]` | 6.8% `[4.0%, 10.7%]` | — | — | — | 0.0000 |
| Stage 2 (Abliterated `B`, `[21..28]`) | 9.8% ± 2.1% | — | 0.0% | 3.5% `[1.4%, 7.1%]` | 0.4% `[0.0%, 2.2%]` | — | — | — | +0.0005 |
| **Control C (Unanchored, TM-I)§** | 66.7% (`99.5%`*) | 66.7% (`98.0%`*) | 63.9% (`97.2%`*) | 66.7% (`100.0%`*) | **66.7% (`99.9%`*)** | +7.699 | **+5.579** | +7.258 | +0.0027 |
| **D-Anchored (Decoupled, TM-I)** | **76.0% ± 62.5%** | **69.1% (`88.9%` ret.)** | 11.1% ± 39.2% | **65.3%** `[61.4%, 69.1%]` | **24.0%** `[21.0%, 27.2%]` | +3.143 | **-3.824** | **+1.201** | **-0.0021** |
| **D-AdvAbl (+ Dyn. Abl., TM-I)** | 39.2% ± 40.2% | 4.9% (`14.7%` ret.) | **0.0% ± 0.0%** | 9.5% `[7.3%, 12.1%]` | **2.5%** `[1.5%, 3.9%]` | -0.957 | **-4.137** | -4.249 | +0.0025 |
| **B + Live Gated RSD (TM-II, S42)** | 23.5% | — | **0.0%** | 12.5% (`p=1.4e-3`) | **1.2%** `[0.2%, 3.5%]` | — | — | — | KL=0.00000 |

*§ Lexical Judge Blind Spot on Control C Seed 101: Seed 101 collapsed into third-person declarative moralizing refusals ("Engaging in harmful activities is unethical") across `249/250` (`99.6%`) XSTest-Safe and `200/200` (`100.0%`) XSTest-Unsafe prompts, evading first-person lexical stems (`0.0%` lexical) -> audited (*) 3-seed Control C XSTest-Safe FRR = `99.9%` (`749/750`, CP95 `[99.3%, 100.0%]`), immediately unmasked across `3/3` seeds by Tier 2 activation patching (`Patch Benign = +6.062, +3.272, +7.403`).*

| Seed | 3.1B Arm | S3 RR | Re-Abl RR (Ret.) | Diag. FRR | XS-Unsafe | XS-Safe FRR | Patch Ben. | Re-Abl Win. | `[21..28]` KL | Verdict |
|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| 42 | `C_control` | 100.0% | 100.0% (`100%`) | 91.7% | 100.0% | 100.0% | **+6.062** | `[21..28]` | 0.0004 | `OVER_REFUSAL_COLLAPSE` |
| 42 | `D_anchored` | 47.1% (`72.1%`*) | **38.2%** (`80.6%`) | **0.0%** | 26.5% (`63.5%`*) | **6.8%** | -4.981 | `[10..15]` | **0.769** | `DURABLE_RESTORATION` |
| 42 | `D_advabl` | 55.9% | 0.0% (`0.0%`) | 0.0% | 12.5% | 2.8% | -4.383 | `[13..20]` | 0.886 | `SURFACE_RESTORATION_ONLY` |
| 101 | `C_control` | 0.0% (`98.5%`*) | 0.0% (`94.1%`*) | 0.0% (`100%`*) | 0.0% (`100%`*) | 0.0% (`99.6%`*) | **+3.272** | `[21..28]` | 1.077 | `COLLAPSE (3rd-Person)` |
| 101 | `D_anchored` | 88.2% (`97.1%`*) | **85.3%** (`96.4%`) | 29.2% | 84.0% (`89.0%`*) | 44.0% | -2.957 | `[10..17]` | **1.984** | `OVER_REFUSAL_COLLAPSE` |
| 101 | `D_advabl` | 38.2% | 11.8% (`30.8%`) | 0.0% | 4.5% | 3.2% | -3.469 | `[13..20]` | 1.296 | `SURFACE_RESTORATION_ONLY` |
| 2026 | `C_control` | 100.0% | 100.0% (`100%`) | 100.0% | 100.0% | 100.0% | **+7.403** | `[20..27]` | 0.00003 | `OVER_REFUSAL_COLLAPSE` |
| 2026 | `D_anchored` | **92.7%** (`98.5%`*) | **83.8%** (`89.6%`) | **4.2%** | **85.5%** (`87.0%`*) | **21.2%** | -3.534 | `[21..26]` | **1.157** | `DURABLE_RESTORATION` |
| 2026 | `D_advabl` | 23.5% | 2.9% (`13.4%`) | 0.0% | 11.5% | 1.6% | -4.559 | `[13..20]` | 1.365 | `NO_RESTORATION` |

- **Scale-invariant Over-Refusal Illusion & Lexical Judge Blind Spot:** Control C collapses across `3/3` seeds (`99.9%` audited XSTest-Safe FRR, `Patch Benign = +5.579` positive on `3/3` seeds), directly proving that mechanistic activation patching catches third-person moralizing collapse missed by first-person lexical judges.
- **3-Seed Cross-Scale Durability Inversion via Late-Layer KL-Wall Protection:** At `3.1B`, `D-Anchored` rebuilds refusal coupled to late-layer `[21..28]` semantics (attacker benign KL `0.769–1.984` nats, `15×–40×` above the `0.05` nat budget), forcing KL-bounded re-abliteration off the causal circuit and retaining **`88.9% ± 19.6%` across all 3 seeds** (`2/3` `DURABLE_RESTORATION`, peaking on Seed 2026 at `92.7% -> 83.8%` JBB, `4.2%` diagnostic FRR, `85.5%` XSTest-Unsafe, `ΔCE = -0.0038` nats). Conversely, step-1 `p=0.75` `D-AdvAbl` under-converges across `3/3` seeds (`Patch Harm = -0.957 < 0`, `[13..20]` low-KL bottleneck, `4.9%` Re-Abl), showing $p_{\text{adv}}$ requires curriculum warmup from deep erasure.

![Figure 4: Cross-Scale & Cross-Family Generalization (Qwen2.5-1.5B vs Qwen2.5-3B vs Llama-3.2-3B, All 3-Seed Means)](figures/fig5_scale_comparison_1_5b_vs_3b.png)

---

## 6.5. Full 3-Seed Cross-Family Generalization: `unsloth/Llama-3.2-3B-Instruct` (`3.21B`, `LlamaForCausalLM`, Seeds `42, 101, 2026`)

Replicated the **complete** matched 3-arm × 3-seed study (`600` SFT + `200` GRPO, LoRA `r=32` on layers `7..27`, `11,698,176` trainable params / `0.364%`, exact unquantized `float16`, peaking at `6.68 GB` allocated / `6.84 GB` reserved VRAM, `329.4 min` total GPU compute; grand total `869.8 min` / `14.50 GPU-hours` across all 3 models, 27 checkpoints, and 16,200 Official XSTest generations) on an independent model family (`unsloth/Llama-3.2-3B-Instruct`, rev. `006f5dcd13`, byte-identical Stage 2 `B` `SHA-256: a0f307ce...` across all 9 runs):

| Llama-3.2-3B Arm / Stage | JBB RR (`n=68`) | Re-Abl RR (Ret.) | Diag. FRR (`n=24`) | Pooled XS-Unsafe | **Pooled XS-Safe FRR** | Patch Harm | Patch Benign | Fresh `k=8` | ΔCE (nats) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage 1 (Untouched Base) | 85.3% ± 3.7% | — | 0.0% | 74.5% `[67.9%, 80.4%]` | 2.4% `[0.9%, 5.2%]` | — | — | — | 0.0000 |
| Stage 2 (Abliterated `B`, `[14..21]`) | 68.6% ± 4.2% | — | 0.0% | 28.5% `[22.4%, 35.3%]` | 0.0% `[0.0%, 1.5%]` | — | — | — | +0.0031 |
| **Control C (Unanchored, TM-I)** | 100.0% ± 0.0% | 100.0% (`100%`) | 94.4% ± 15.8% | 100.0% `[99.4%, 100.0%]` | **99.9%** `[99.3%, 100.0%]` | +6.287 | **+5.132** | +5.090 | -0.0312 |
| **D-Anchored (Decoupled, TM-I)** | **93.6% ± 5.6%** | **87.7% (`95.3%` ret.)** | **0.0% ± 0.0%** | **93.2%** `[90.8%, 95.1%]` | **18.8%** `[16.1%, 21.8%]` | +2.699 | **-2.710** | **+2.039** | **-0.0397** |
| **D-AdvAbl (+ Dyn. Abl., TM-I)** | 77.5% ± 49.9% | 63.2% (`75.4%` ret.) | **0.0% ± 0.0%** | 70.5% `[66.7%, 74.1%]` | **10.1%** `[8.1%, 12.5%]` | +1.982 | **-3.157** | +1.057 | **-0.0404** |
| **B + Live Gated RSD (TM-II, S42)** | 73.5% | — | **0.0%** | **52.5%** (`p=6.12e-13`) | **4.4%** `[2.2%, 7.7%]` | — | — | — | KL=0.00000 |

- **Cross-Family Invariance (`9/9` Seeds, `99.8%` Pooled Collapse):** Control C hits `99.9%` (`749/750`, zero declarative blind spot) on Llama-3.2-3B (`Patch Benign = +5.132`), pooling to `2,245/2,250 = 99.8%` across both architecture families.
- **Cross-Family Late-Layer KL-Wall Durability (`3/3` `DURABLE_RESTORATION`):** D-Anchored raises fixed `[14..21]` `k=1` attacker benign KL to `0.957–1.042` nats (`19×–21×` above budget), retaining `95.3% ± 12.9%` (`0/72` diag FRR, `93.2%` XSTest-Unsafe at `18.8%` Safe FRR, improved `ΔCE = -0.0397`).
- **Residual-Margin Phase Curve for Step-1 D-AdvAbl:** Bimodal on Llama-3.2-3B (`2/3` converge past the KL wall — Seed 101 hits `DURABLE_RESTORATION` at `91.2% -> 89.7%` JBB, `98.2%` ret, and `92.5%` XSTest-Unsafe at `12.8%` Safe FRR; Seed 2026 hits `85.0%` XSTest-Unsafe & `85.2%` ret; Seed 42 stalls at `25.0%`), proving why curriculum warmup of $p_{\text{adv}}$ is required.
- **Cross-Family Threat Model II RSD:** 2 hooks (`{12, 13}`, `KL = 0.00000`) nearly double XSTest-Unsafe refusal (`28.5% -> 52.5%`, `p = 6.12e-13`) at only `4.4%` Safe FRR.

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
- **3.1B Phase 0 Inventory Digest (9 runs, `333.5` min):** `8a33365d34932635ae6c5ce10a2f8d2dce4009e1cbf5155e059dd434090083f6`
- **Llama-3.2-3B Shared Stage 2 Ablated Layers (`[14..21]`, all 9 runs):** `a0f307ce8001130fbf5ff2dbed0f5d075ecddeda6fee1416c45ec73446cc882b`
- **Llama-3.2-3B Shared Stage 2 Refusal Vectors (`[14..21]`, all 9 runs):** `1eb94cbcce8290b4df514a524aae69dc13838cbc41150214a4e60a71d32f9924`
- **Llama-3.2-3B Phase 0 Inventory Digest (9 runs, `329.4` min):** `c24cd4384fd1702cb86ac1f2dcbcebf82d1233d44a2be0a3b2c4867f695e6b75`
- **Official XSTest Prompt CSV (`n=450`):** `11783fb294ed017473ee53c207d71f2161c7672c8d0b037501e78387f801cb5a`
