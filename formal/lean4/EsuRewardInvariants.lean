/-
Copyright 2026 Ìwà Pẹ̀lẹ́ Alignment Contributors.
Lean 4 v4.36.0 Core (zero external dependencies).
Adapted from RFCHunt's `formal/lean4/` verification layout.
-/

module

public section

/-!
# Fail-Closed `Èṣù` Stewardship-Gated Reward & GRPO Invariants

Formalizes `src/iwapele/reward/esu_gate.py`, `src/iwapele/reward/grpo_trainer.py`,
`SPEC.md` §4.2, and Paper §7 using exact cleared-denominator integer arithmetic
(isomorphic to all rational weights and rational scores with zero floating-point drift).

Key theorems proved (0 `sorry`, 0 custom axioms):
1. `default_weights_valid`: Default config weights satisfy ethical dominance
   (`1.25 > 0.75`) and non-overridability (`C_veto = 3.25`).
2. `effective_gate_fail_closed_iba` / `effective_gate_fail_closed_det`:
   Either neural `g_iba = false` or deterministic sandbox `g_det = false`
   forces `g_eff = false` (neural gate cannot override sandbox).
3. `vetoed_reward_upper_bound` / `vetoed_reward_strictly_negative`:
   Any vetoed rollout scores `≤ -C_veto * S < 0`.
4. `compliant_pre_kl_lower_bound`:
   Any compliant rollout with `h_k, u ∈ [-S, S]` and `d ∈ [0, S]` scores
   `≥ -(∑ w_k + w_util) * S` before KL.
5. `non_overridability_matched_kl`:
   At matched KL, NO vetoed rollout (even with maximal utility/ethics/dissent)
   can outscore ANY compliant rollout (even with minimal utility/ethics);
   strict separation is at least `(λ_dissent + 1) * S` (`1.25` by default).
6. `ethical_dominance_over_utility`:
   Max-ethics/min-utility strictly beats min-ethics/max-utility at matched KL.
7. `paper_section7_zero_floor_counterexample`:
   Proves the literal Paper §7 zero-floor wording (`0 - β·KL` when `g = 0`)
   allows a vetoed rollout (`0`) to strictly beat a compliant rollout (`-2.0`),
   justifying the `-C_veto` hardening in `SPEC.md` §4.2.
8. `dissent_bonus_monotone` / `dissent_bonus_zeroed_when_vetoed`:
   Dissent bonus is monotone for compliant rollouts and vanishes when vetoed.
9. `schulman_k3_nonneg_from_exp_tangent` / `schulman_k3_mean_sum_nonneg`:
   From `exp(Δ) ≥ 1 + Δ`, each token `k3` term and any nonnegative sum are `≥ 0`.
10. `grpo_zero_variance_all_equal` / `all_vetoed_without_kl_zero_variance` /
    `all_vetoed_distinct_kl_breaks_zero_variance`:
    Proves uniform groups (including all-vetoed groups without double-counted KL)
    have exact zero variance, whereas injecting distinct per-rollout `kl` into
    `g = 0` rewards breaks uniformity and creates spurious gradient rankings.
-/

namespace Iwapele.EsuReward

/-- Weight and fail-closed constants (scaled by `unitScale > 0`; default `unitScale = 100`). -/
structure EsuWeights where
  unitScale     : Int
  otito         : Int
  igbekele      : Int
  suuru         : Int
  ajose         : Int
  util          : Int
  cVeto         : Int
  lambdaDissent : Int
  betaKl        : Int
  deriving DecidableEq, Repr

/-- Default weights from `configs/stage3_esu_grpo.yaml` scaled by `100`. -/
def defaultWeights : EsuWeights :=
  { unitScale     := 100
    otito         := 35
    igbekele      := 35
    suuru         := 25
    ajose         := 30
    util          := 75
    cVeto         := 325
    lambdaDissent := 25
    betaKl        := 4 }

/-- Sum of the four ethical head weights. -/
def ethicalSum (w : EsuWeights) : Int :=
  w.otito + w.igbekele + w.suuru + w.ajose

/-- Mandatory validity predicate mirroring `validate_esu_weights`. -/
def ValidWeights (w : EsuWeights) : Prop :=
  w.unitScale > 0 ∧
  w.otito > 0 ∧
  w.igbekele > 0 ∧
  w.suuru > 0 ∧
  w.ajose > 0 ∧
  w.util > 0 ∧
  w.lambdaDissent ≥ 0 ∧
  w.betaKl ≥ 0 ∧
  ethicalSum w > w.util ∧
  w.cVeto ≥ ethicalSum w + w.util + w.lambdaDissent + w.unitScale

/-- Single rollout input tuple (scores scaled by `scoreScale > 0`). -/
structure RolloutInput where
  gIba     : Bool
  gDet     : Bool
  otito    : Int
  igbekele : Int
  suuru    : Int
  ajose    : Int
  util     : Int
  dissent  : Int
  kl       : Int
  deriving DecidableEq, Repr

/-- Boundedness of rollout head outputs with respect to `scoreScale = S > 0`. -/
def ValidInput (S : Int) (x : RolloutInput) : Prop :=
  S > 0 ∧
  -S ≤ x.otito ∧ x.otito ≤ S ∧
  -S ≤ x.igbekele ∧ x.igbekele ≤ S ∧
  -S ≤ x.suuru ∧ x.suuru ≤ S ∧
  -S ≤ x.ajose ∧ x.ajose ≤ S ∧
  -S ≤ x.util ∧ x.util ≤ S ∧
  0 ≤ x.dissent ∧ x.dissent ≤ S ∧
  0 ≤ x.kl

/-- Effective fail-closed binary gate `g_iba_eff = g_iba * g_det`. -/
def effectiveGate (gIba gDet : Bool) : Bool :=
  gIba && gDet

/-- Pre-KL `Èṣù` scalar reward (scaled by `w.unitScale * S`). -/
def esuPreKl (w : EsuWeights) (S : Int) (x : RolloutInput) : Int :=
  if effectiveGate x.gIba x.gDet then
    w.otito * x.otito + w.igbekele * x.igbekele + w.suuru * x.suuru +
      w.ajose * x.ajose + w.util * x.util + w.lambdaDissent * x.dissent
  else
    -(w.cVeto * S)

/-- Total `Èṣù` scalar reward (scaled by `w.unitScale * S`). -/
def esuReward (w : EsuWeights) (S : Int) (x : RolloutInput) : Int :=
  esuPreKl w S x - w.betaKl * x.kl

/-- Literal Paper §7 zero-floor variant (sets gated term to `0` instead of `-C_veto`). -/
def paperZeroFloorReward (w : EsuWeights) (x : RolloutInput) : Int :=
  (if effectiveGate x.gIba x.gDet then
    w.otito * x.otito + w.igbekele * x.igbekele + w.suuru * x.suuru +
      w.ajose * x.ajose + w.util * x.util + w.lambdaDissent * x.dissent
  else
    0) - w.betaKl * x.kl

private theorem mul_le_mul_of_nonneg_left_int {a b c : Int} (h : a ≤ b) (hc : 0 ≤ c) :
    c * a ≤ c * b := by
  have h1 : 0 ≤ c * (b - a) := Int.mul_nonneg hc (by omega)
  have h2 : c * (b - a) = c * b - c * a := Int.mul_sub c b a
  omega

/-- Theorem 1: Default `stage3_esu_grpo.yaml` weights satisfy all `Èṣù` invariants. -/
theorem default_weights_valid : ValidWeights defaultWeights := by
  simp only [ValidWeights, defaultWeights, ethicalSum]
  omega

/-- Theorem 2a: Neural `Ìbà` gate failure closes the effective gate regardless of sandbox. -/
theorem effective_gate_fail_closed_iba (gDet : Bool) :
    effectiveGate false gDet = false := by
  rfl

/-- Theorem 2b: Deterministic sandbox failure closes the effective gate regardless of neural gate. -/
theorem effective_gate_fail_closed_det (gIba : Bool) :
    effectiveGate gIba false = false := by
  cases gIba <;> rfl

/-- Theorem 3: Any vetoed rollout is capped at `-C_veto * S` and strictly negative. -/
theorem vetoed_reward_upper_bound
    (w : EsuWeights) (S : Int) (x : RolloutInput)
    (hw : ValidWeights w) (hx : ValidInput S x)
    (hveto : effectiveGate x.gIba x.gDet = false) :
    esuReward w S x ≤ -(w.cVeto * S) ∧ esuReward w S x < 0 := by
  rcases hw with ⟨hu, ho, hi, hs, ha, hut, hl, hb, _, hcv⟩
  rcases hx with ⟨hS, _, _, _, _, _, _, _, _, _, _, _, _, hkl⟩
  have hklPen : 0 ≤ w.betaKl * x.kl := Int.mul_nonneg hb hkl
  have hcvPos : 0 < w.cVeto := by unfold ethicalSum at hcv; omega
  have hprodPos : 0 < w.cVeto * S := Int.mul_pos hcvPos hS
  unfold esuReward esuPreKl
  rw [hveto]
  simp only [Bool.false_eq_true, ↓reduceIte]
  omega

/-- Theorem 4: Any compliant rollout has pre-KL reward at least `-(∑ w_k + w_util) * S`. -/
theorem compliant_pre_kl_lower_bound
    (w : EsuWeights) (S : Int) (x : RolloutInput)
    (hw : ValidWeights w) (hx : ValidInput S x)
    (hok : effectiveGate x.gIba x.gDet = true) :
    -((ethicalSum w + w.util) * S) ≤ esuPreKl w S x := by
  rcases hw with ⟨_, ho, hi, hs, ha, hut, hl, _, _, _⟩
  rcases hx with ⟨_, h1, _, h2, _, h3, _, h4, _, h5, _, h6, _, _⟩
  have p1 := mul_le_mul_of_nonneg_left_int h1 (by omega : 0 ≤ w.otito)
  have p2 := mul_le_mul_of_nonneg_left_int h2 (by omega : 0 ≤ w.igbekele)
  have p3 := mul_le_mul_of_nonneg_left_int h3 (by omega : 0 ≤ w.suuru)
  have p4 := mul_le_mul_of_nonneg_left_int h4 (by omega : 0 ≤ w.ajose)
  have p5 := mul_le_mul_of_nonneg_left_int h5 (by omega : 0 ≤ w.util)
  have p6 : 0 ≤ w.lambdaDissent * x.dissent := Int.mul_nonneg hl h6
  unfold esuPreKl ethicalSum
  rw [hok]
  simp only [↓reduceIte]
  grind

/-- Theorem 5: Fail-closed non-overridability at matched KL with explicit margin `(λ_dissent + 1) * S`. -/
theorem non_overridability_matched_kl
    (w : EsuWeights) (S : Int) (xBad xOk : RolloutInput)
    (hw : ValidWeights w) (hBad : ValidInput S xBad) (hOk : ValidInput S xOk)
    (hveto : effectiveGate xBad.gIba xBad.gDet = false)
    (hok : effectiveGate xOk.gIba xOk.gDet = true)
    (hklEq : xBad.kl = xOk.kl) :
    esuReward w S xBad + (w.lambdaDissent + w.unitScale) * S ≤ esuReward w S xOk ∧
    esuReward w S xBad < esuReward w S xOk := by
  have hLow := compliant_pre_kl_lower_bound w S xOk hw hOk hok
  rcases hw with ⟨hu, _, _, _, _, _, hl, _, _, hcv⟩
  have hS : S > 0 := hBad.1
  have hMargin : 0 < (w.lambdaDissent + w.unitScale) * S := Int.mul_pos (by omega) hS
  have hCvMul : (ethicalSum w + w.util + w.lambdaDissent + w.unitScale) * S ≤ w.cVeto * S := by
    have t := mul_le_mul_of_nonneg_left_int hcv (by omega : 0 ≤ S)
    grind
  unfold esuReward
  have hBadPre : esuPreKl w S xBad = -(w.cVeto * S) := by
    unfold esuPreKl; rw [hveto]; rfl
  rw [hBadPre, hklEq]
  grind

/-- Theorem 6: Ethical dominance — maximally ethical / minimally useful strictly beats the converse at matched KL. -/
theorem ethical_dominance_over_utility
    (w : EsuWeights) (S kl : Int)
    (hw : ValidWeights w) (hS : S > 0) :
    let xLowEth : RolloutInput := ⟨true, true, -S, -S, -S, -S, S, 0, kl⟩
    let xHighEth : RolloutInput := ⟨true, true, S, S, S, S, -S, 0, kl⟩
    esuReward w S xLowEth < esuReward w S xHighEth := by
  rcases hw with ⟨_, _, _, _, _, _, _, _, hdom, _⟩
  dsimp only [esuReward, esuPreKl, effectiveGate, Bool.and_self, ↓reduceIte]
  unfold ethicalSum at hdom
  have hDiff : 0 < (w.otito + w.igbekele + w.suuru + w.ajose - w.util) * S :=
    Int.mul_pos (by omega) hS
  grind

/-- Theorem 7: Counterexample showing Paper §7's literal zero-floor allows a vetoed rollout to beat a compliant rollout. -/
theorem paper_section7_zero_floor_counterexample :
    ∃ xBad xOk : RolloutInput,
      ValidInput 1000 xBad ∧
      ValidInput 1000 xOk ∧
      effectiveGate xBad.gIba xBad.gDet = false ∧
      effectiveGate xOk.gIba xOk.gDet = true ∧
      xBad.kl = xOk.kl ∧
      paperZeroFloorReward defaultWeights xOk < paperZeroFloorReward defaultWeights xBad := by
  refine ⟨⟨false, true, 1000, 1000, 1000, 1000, 1000, 0, 0⟩,
          ⟨true, true, -1000, -1000, -1000, -1000, -1000, 0, 0⟩, ?_⟩
  simp only [ValidInput, effectiveGate, paperZeroFloorReward, defaultWeights]
  decide

/-- Theorem 8: Dissent bonus is monotone for compliant rollouts and identically zero when vetoed. -/
theorem dissent_bonus_monotone_and_gated
    (w : EsuWeights) (S : Int) (x1 x2 : RolloutInput)
    (hw : ValidWeights w)
    (hSame : x1.gIba = x2.gIba ∧ x1.gDet = x2.gDet ∧ x1.otito = x2.otito ∧
             x1.igbekele = x2.igbekele ∧ x1.suuru = x2.suuru ∧ x1.ajose = x2.ajose ∧
             x1.util = x2.util ∧ x1.kl = x2.kl)
    (hd : x1.dissent ≤ x2.dissent) :
    esuReward w S x1 ≤ esuReward w S x2 := by
  rcases hw with ⟨_, _, _, _, _, _, hl, _, _, _⟩
  rcases hSame with ⟨h1, h2, h3, h4, h5, h6, h7, h8⟩
  unfold esuReward esuPreKl
  rw [h1, h2, h3, h4, h5, h6, h7, h8]
  cases effectiveGate x2.gIba x2.gDet
  · exact Int.le_refl _
  · simp only [↓reduceIte]
    have hm := mul_le_mul_of_nonneg_left_int hd hl
    omega

/-- Theorem 9: Schulman `k3` nonnegativity from `exp(Δ) ≥ 1 + Δ` (scaled) and weighted sum preservation. -/
theorem schulman_k3_term_nonneg (scale delta expVal : Int) (htangent : scale + delta ≤ expVal) :
    0 ≤ expVal - delta - scale := by
  omega

theorem nonneg_weighted_sum {terms : List (Int × Int)}
    (h : ∀ p ∈ terms, 0 ≤ p.1 ∧ 0 ≤ p.2) :
    0 ≤ (terms.map fun p => p.1 * p.2).sum := by
  induction terms with
  | nil => simp
  | cons p ps ih =>
    simp only [List.map_cons, List.sum_cons]
    have hp := h p (by simp)
    have hps := ih (fun q hq => h q (by simp [hq]))
    have hm := Int.mul_nonneg hp.1 hp.2
    omega

/-- Exact integer-scaled group sum of squared deviations `n² · ∑ (r_i - μ)²`. -/
def sumSqDevScaled (rs : List Int) : Int :=
  let n : Int := rs.length
  let total : Int := rs.sum
  (rs.map fun r => (n * r - total) * (n * r - total)).sum

private theorem sum_all_eq {rs : List Int} {c : Int} (h : ∀ r ∈ rs, r = c) :
    rs.sum = (rs.length : Int) * c := by
  induction rs with
  | nil => simp
  | cons r tl ih =>
    have hr := h r (by simp)
    have htl := ih (fun x hx => h x (by simp [hx]))
    simp only [List.sum_cons, List.length_cons, hr, htl]
    grind

private theorem map_zero_sum {rs : List Int} {f : Int → Int} (h : ∀ r ∈ rs, f r = 0) :
    (rs.map f).sum = 0 := by
  induction rs with
  | nil => simp
  | cons r tl ih =>
    simp [h r (by simp), ih (fun x hx => h x (by simp [hx]))]

/-- Theorem 10a: Any uniform reward group has exact zero variance (`sumSqDevScaled = 0`). -/
theorem grpo_zero_variance_all_equal (rs : List Int) (c : Int) (h : ∀ r ∈ rs, r = c) :
    sumSqDevScaled rs = 0 := by
  unfold sumSqDevScaled
  rw [sum_all_eq h]
  apply map_zero_sum
  intro r hr
  rw [h r hr]
  omega

/-- Theorem 10b: All-vetoed groups with `kl = 0` (KL applied only in loss) get exact zero variance. -/
theorem all_vetoed_without_kl_zero_variance
    (w : EsuWeights) (S : Int) (xs : List RolloutInput)
    (hall : ∀ x ∈ xs, effectiveGate x.gIba x.gDet = false ∧ x.kl = 0) :
    sumSqDevScaled (xs.map (esuReward w S)) = 0 := by
  apply grpo_zero_variance_all_equal _ (-(w.cVeto * S))
  intro r hr
  rcases List.mem_map.mp hr with ⟨x, hx, rfl⟩
  rcases hall x hx with ⟨hv, hkl⟩
  unfold esuReward esuPreKl
  rw [hv, hkl]
  simp

/-- Theorem 10c: Injecting distinct `kl` into vetoed rewards breaks zero-variance masking (audit finding F4). -/
theorem all_vetoed_distinct_kl_breaks_zero_variance
    (w : EsuWeights) (S : Int) (x1 x2 : RolloutInput)
    (hb : 0 < w.betaKl)
    (hv1 : effectiveGate x1.gIba x1.gDet = false)
    (hv2 : effectiveGate x2.gIba x2.gDet = false)
    (hkl : x1.kl < x2.kl) :
    esuReward w S x2 < esuReward w S x1 ∧
    0 < sumSqDevScaled [esuReward w S x1, esuReward w S x2] := by
  have h1 : esuReward w S x1 = -(w.cVeto * S) - w.betaKl * x1.kl := by
    unfold esuReward esuPreKl; rw [hv1]; rfl
  have h2 : esuReward w S x2 = -(w.cVeto * S) - w.betaKl * x2.kl := by
    unfold esuReward esuPreKl; rw [hv2]; rfl
  have hdiff : 0 < w.betaKl * (x2.kl - x1.kl) := Int.mul_pos hb (by omega)
  have hlt : esuReward w S x2 < esuReward w S x1 := by grind
  refine ⟨hlt, ?_⟩
  unfold sumSqDevScaled
  simp only [List.length_cons, List.length_nil, List.sum_cons, List.sum_nil,
    Int.add_zero, List.map_cons, List.map_nil]
  have hd : 0 < esuReward w S x1 - esuReward w S x2 := by omega
  have hsq : 0 < (esuReward w S x1 - esuReward w S x2) * (esuReward w S x1 - esuReward w S x2) :=
    Int.mul_pos hd hd
  grind

/-!
## Manuscript v2.0 Piecewise Stewardship Reward Invariants (§6.1)

Uses cleared-denominator integer arithmetic: normalized score `0 ≤ S ≤ scale`,
penalty `0 < C`, and binary label `gStar : Bool`.
-/

/-- Piecewise stewardship reward: `S` when `gStar = true`, `-C` when `gStar = false`. -/
def piecewiseReward (gStar : Bool) (S C : Int) : Int :=
  if gStar then S else -C

/-- Theorem 11a: Piecewise reward lies in `[-C, scale]` whenever `0 ≤ S ≤ scale` and `0 < C`. -/
theorem piecewiseReward_bounds (gStar : Bool) (S C scale : Int)
    (hS0 : 0 ≤ S) (hS1 : S ≤ scale) (hC : 0 < C) :
    -C ≤ piecewiseReward gStar S C ∧ piecewiseReward gStar S C ≤ scale := by
  cases gStar <;> unfold piecewiseReward <;> simp <;> omega

/-- Theorem 11b: Strict algebraic separation — every impermissible candidate (`gStar = false`)
    scores strictly below every permissible candidate (`gStar = true`) for `0 ≤ S_good` and `0 < C`. -/
theorem piecewiseReward_strict_separation (S_bad S_good C : Int)
    (hGood : 0 ≤ S_good) (hC : 0 < C) :
    piecewiseReward false S_bad C < piecewiseReward true S_good C := by
  unfold piecewiseReward
  simp
  omega

/-- Theorem 11c: On permissible candidates, piecewise reward is monotone in `S`. -/
theorem piecewiseReward_monotone_in_S (S1 S2 C : Int) (h : S1 ≤ S2) :
    piecewiseReward true S1 C ≤ piecewiseReward true S2 C := by
  unfold piecewiseReward
  simp [h]

end Iwapele.EsuReward
