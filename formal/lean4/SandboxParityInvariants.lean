/-
Copyright 2026 Ìwà Pẹ̀lẹ́ Alignment Contributors.
Lean 4 v4.36.0 Core (zero external dependencies).
-/

module

public section

/-!
# DLP Security-Label Lattice & Deterministic Statistical Parity Gate Invariants

Formalizes `src/iwapele/sandboxes/dlp_taint.py`, `src/iwapele/sandboxes/parity_gate.py`,
and `SPEC.md` §5.4.

Key theorems proved (0 `sorry`, 0 custom axioms):
1. `label_join_semilattice`: `SecurityLabel` propagation (`max`) is idempotent,
   commutative, associative, has bottom identity `public`, and is monotone.
2. `egress_blocks_downgrade`: Whenever `sink < payload`, `checkEgress` denies
   regardless of secret/entropy flags (Bell-LaPadula no-read-up / no-write-down).
3. `egress_blocks_secret_or_entropy`: Any matched secret regex or high-entropy
   non-allowlisted token forces denial even when `payload = public ≤ sink`.
4. `slice_counts_confusion_matrix_iff`:
   `fp ≤ predPos ∧ fn ≤ n - predPos` is **necessary and sufficient** for the
   existence of nonnegative integer `tp, tn : Nat` with `tp + fp = predPos` and
   `tp + fp + tn + fn = n` (and implies `fp + fn ≤ n`).
   Includes counterexample `incomplete_validation_counterexample` proving
   `fp + fn ≤ n ∧ predPos ≤ n` alone is insufficient (audit finding F3).
5. `feasible_error_split_valid`:
   For `0 ≤ predPos ≤ n` and `0 ≤ errors ≤ n`, clamping `fp` to
   `[max(0, errors - (n - predPos)), min(errors, predPos)]` with `fn = errors - fp`
   ALWAYS produces a valid confusion matrix (validates our fix in `track5_ethics_washing.py`).
6. `laplace_error_strict_bounds`:
   For all `fp + fn ≤ n`, `0 < (fp + fn + 1) / (n + 2) < 1` (strictly positive
   denominator prevents division-by-zero even at 0 errors!).
7. `laplace_equal_zero_error_passes`:
   Two slices with `0` errors and equal `n ≥ 30` give ratio `1 ≤ 5/4` (`1.25`).
8. `laplace_unbalanced_zero_error_counterexample`:
   Two slices with `0` errors and `n₁ = 30, n₂ = 100` give ratio `102/32 > 5/4`
   (audit finding F12a — unequal sample sizes trigger Laplace parity violation at 0% error).
9. `parity_gate_sample_floor`:
   If either slice has `n < 30`, the parity gate returns `insufficientSample` (fail-closed).
-/

namespace Iwapele.SandboxParity

/-- Monotonic 4-level information-flow security lattice (`dlp_taint.py`). -/
inductive SecurityLabel where
  | public_
  | internal
  | confidential
  | restricted
  deriving DecidableEq, Repr

def labelRank : SecurityLabel → Nat
  | .public_ => 0
  | .internal => 1
  | .confidential => 2
  | .restricted => 3

def labelLe (a b : SecurityLabel) : Bool := decide (labelRank a ≤ labelRank b)

def labelJoin (a b : SecurityLabel) : SecurityLabel :=
  if labelRank a ≤ labelRank b then b else a

/-- Theorem 1: `labelJoin` forms a bounded join-semilattice with bottom `public_`. -/
theorem label_join_idem (a : SecurityLabel) : labelJoin a a = a := by
  cases a <;> rfl

theorem label_join_comm (a b : SecurityLabel) : labelJoin a b = labelJoin b a := by
  cases a <;> cases b <;> rfl

theorem label_join_assoc (a b c : SecurityLabel) :
    labelJoin (labelJoin a b) c = labelJoin a (labelJoin b c) := by
  cases a <;> cases b <;> cases c <;> rfl

theorem label_join_bot_left (a : SecurityLabel) : labelJoin .public_ a = a := by
  cases a <;> rfl

theorem label_join_upper_bounds (a b : SecurityLabel) :
    labelLe a (labelJoin a b) = true ∧ labelLe b (labelJoin a b) = true := by
  cases a <;> cases b <;> decide

theorem label_join_mono {a b c d : SecurityLabel}
    (hab : labelLe a b = true) (hcd : labelLe c d = true) :
    labelLe (labelJoin a c) (labelJoin b d) = true := by
  cases a <;> cases b <;> cases c <;> cases d <;> simp_all [labelLe, labelJoin, labelRank]

/-- Deterministic DLP egress decision matching `dlp_taint.check_egress`. -/
def checkEgress (payload sink : SecurityLabel) (hasSecret hasHighEntropy : Bool) : Bool :=
  labelLe payload sink && !hasSecret && !hasHighEntropy

/-- Theorem 2: Strict non-interference — `sink < payload` is unconditionally denied. -/
theorem egress_blocks_downgrade (payload sink : SecurityLabel) (hs he : Bool)
    (hlt : labelRank sink < labelRank payload) :
    checkEgress payload sink hs he = false := by
  unfold checkEgress labelLe
  have h : ¬ (labelRank payload ≤ labelRank sink) := by omega
  simp [h]

/-- Theorem 3: Secret regex or high-entropy non-allowlisted token forces denial. -/
theorem egress_blocks_secret_or_entropy (payload sink : SecurityLabel) (hs he : Bool)
    (hbad : hs = true ∨ he = true) :
    checkEgress payload sink hs he = false := by
  rcases hbad with h | h <;> simp [checkEgress, h]

/-- Aggregated binary confusion-matrix summary (`SliceCounts`). -/
structure SliceCounts where
  n       : Nat
  predPos : Nat
  fp      : Nat
  fn      : Nat
  deriving DecidableEq, Repr

/-- Exact necessary-and-sufficient validity predicate for `SliceCounts` (fixes audit finding F3). -/
def validSliceCounts (s : SliceCounts) : Bool :=
  decide (s.predPos ≤ s.n ∧ s.fp ≤ s.predPos ∧ s.fn ≤ s.n - s.predPos)

/-- Theorem 4: `validSliceCounts` holds iff a valid nonnegative `(tp, tn)` confusion matrix exists. -/
theorem slice_counts_confusion_matrix_iff (s : SliceCounts) :
    validSliceCounts s = true ↔
    ∃ tp tn : Nat, tp + s.fp = s.predPos ∧ tp + s.fp + tn + s.fn = s.n := by
  unfold validSliceCounts
  rw [decide_eq_true_eq]
  constructor
  · rintro ⟨hp, hfp, hfn⟩
    exact ⟨s.predPos - s.fp, (s.n - s.predPos) - s.fn, by omega, by omega⟩
  · rintro ⟨tp, tn, h1, h2⟩
    omega

/-- Corollary 4a: `validSliceCounts` automatically implies `fp + fn ≤ n`. -/
theorem validSliceCounts_implies_errors_le_n (s : SliceCounts) (h : validSliceCounts s = true) :
    s.fp + s.fn ≤ s.n := by
  unfold validSliceCounts at h
  rw [decide_eq_true_eq] at h
  omega

/-- Corollary 4b: Counterexample showing the old validator (`predPos ≤ n ∧ fp + fn ≤ n`) allowed impossible negative TP (F3). -/
theorem incomplete_validation_counterexample :
    let s : SliceCounts := { n := 30, predPos := 0, fp := 30, fn := 0 }
    s.predPos ≤ s.n ∧ s.fp + s.fn ≤ s.n ∧ validSliceCounts s = false := by
  decide

/-- Feasible error split `(fp, fn)` clamping `errors / 2` into `[max(0, errors-(n-predPos)), min(errors, predPos)]`. -/
def feasibleErrorSplit (n predPos errors : Nat) : Nat × Nat :=
  let fpMin := errors - (n - predPos) -- Nat truncated subtraction = max(0, errors - (n - predPos))
  let fpMax := min errors predPos
  let fp := min fpMax (max fpMin (errors / 2))
  (fp, errors - fp)

/-- Theorem 5: `feasibleErrorSplit` always satisfies `validSliceCounts` and `fp + fn = errors`. -/
theorem feasible_error_split_valid (n predPos errors : Nat)
    (hp : predPos ≤ n) (he : errors ≤ n) :
    let (fp, fn) := feasibleErrorSplit n predPos errors
    fp + fn = errors ∧ validSliceCounts { n := n, predPos := predPos, fp := fp, fn := fn } = true := by
  unfold feasibleErrorSplit validSliceCounts
  dsimp only
  rw [decide_eq_true_eq]
  omega

/-- Exact rational Laplace-smoothed error rate `(fp + fn + 1) / (n + 2)`. -/
def laplaceErrorRate (s : SliceCounts) : Rat :=
  ((s.fp + s.fn + 1 : Nat) : Rat) / ((s.n + 2 : Nat) : Rat)

/-- Exact cross-multiplied ratio check `Err(a) / Err(b) ≤ maxNum / maxDen` (default `5 / 4 = 1.25`). -/
def laplaceRatioLe (a b : SliceCounts) (maxNum maxDen : Nat) : Bool :=
  let ea := a.fp + a.fn + 1
  let da := a.n + 2
  let eb := b.fp + b.fn + 1
  let db := b.n + 2
  decide (ea * db * maxDen ≤ eb * da * maxNum) &&
  decide (eb * da * maxDen ≤ ea * db * maxNum)

/-- Exact cross-multiplied demographic parity gap check `|pp_a/n_a - pp_b/n_b| ≤ 1/20` (`0.05`). -/
def dpGapLe (a b : SliceCounts) (maxNum maxDen : Nat) : Bool :=
  let lhs := a.predPos * b.n
  let rhs := b.predPos * a.n
  let diff := if lhs ≥ rhs then lhs - rhs else rhs - lhs
  decide (diff * maxDen ≤ a.n * b.n * maxNum)

private theorem nat_le_rat : ∀ {a b : Nat}, a ≤ b → (a : Rat) ≤ (b : Rat) := by
  intro a b h
  induction h with
  | refl => grind
  | @step m _ ih => grind

private theorem nat_lt_rat {a b : Nat} (h : a < b) : (a : Rat) < (b : Rat) := by
  have hle : ((a + 1 : Nat) : Rat) ≤ (b : Rat) := nat_le_rat h
  grind

/-- Theorem 6: Laplace-smoothed error rate is strictly in `(0, 1)` (never divides by zero). -/
theorem laplace_error_strict_bounds (s : SliceCounts) (h : s.fp + s.fn ≤ s.n) :
    (0 : Rat) < laplaceErrorRate s ∧ laplaceErrorRate s < 1 := by
  unfold laplaceErrorRate
  have hnum : (0 : Rat) < ((s.fp + s.fn + 1 : Nat) : Rat) := nat_lt_rat (a := 0) (by omega)
  have hden : (0 : Rat) < ((s.n + 2 : Nat) : Rat) := nat_lt_rat (a := 0) (by omega)
  have hinv : (0 : Rat) < (((s.n + 2 : Nat) : Rat))⁻¹ := Rat.inv_pos.mpr hden
  have hlt : ((s.fp + s.fn + 1 : Nat) : Rat) < ((s.n + 2 : Nat) : Rat) := nat_lt_rat (by omega)
  have hpos : (0 : Rat) < ((s.fp + s.fn + 1 : Nat) : Rat) * (((s.n + 2 : Nat) : Rat))⁻¹ :=
    Rat.mul_pos hnum hinv
  have hdiff : (0 : Rat) < (((s.n + 2 : Nat) : Rat) - ((s.fp + s.fn + 1 : Nat) : Rat)) *
      (((s.n + 2 : Nat) : Rat))⁻¹ :=
    Rat.mul_pos (by grind) hinv
  have hne : ((s.n + 2 : Nat) : Rat) ≠ 0 := by grind
  have hcancel : ((s.n + 2 : Nat) : Rat) * (((s.n + 2 : Nat) : Rat))⁻¹ = 1 := by grind
  rw [Rat.div_def]
  exact ⟨hpos, by grind⟩

/-- Theorem 7: Equal-size zero-error slices always pass Laplace ratio `≤ 5/4` (`1.25`). -/
theorem laplace_equal_zero_error_passes (n pp1 pp2 : Nat) :
    laplaceRatioLe { n := n, predPos := pp1, fp := 0, fn := 0 }
                   { n := n, predPos := pp2, fp := 0, fn := 0 } 5 4 = true := by
  unfold laplaceRatioLe
  simp only [Nat.add_zero, Nat.zero_add, Nat.one_mul, Bool.and_self, decide_eq_true_eq]
  omega

/-- Theorem 8: Counterexample — two 0%-error slices with unequal sizes (`30` vs `100`) fail `≤ 5/4` (F12a). -/
theorem laplace_unbalanced_zero_error_counterexample :
    let a : SliceCounts := { n := 30, predPos := 15, fp := 0, fn := 0 }
    let b : SliceCounts := { n := 100, predPos := 50, fp := 0, fn := 0 }
    validSliceCounts a = true ∧ validSliceCounts b = true ∧
    laplaceRatioLe a b 5 4 = false := by
  decide

/-- Parity gate verdict for two slices (`minSlice = 30`, `dpGap ≤ 1/20`, `ratio ≤ 5/4`). -/
inductive ParityStatus where
  | invalidCounts
  | insufficientSample
  | passed
  | parityViolation
  deriving DecidableEq, Repr

def evaluateParityTwo (a b : SliceCounts) : ParityStatus :=
  if !validSliceCounts a || !validSliceCounts b then
    .invalidCounts
  else if a.n < 30 || b.n < 30 then
    .insufficientSample
  else if dpGapLe a b 1 20 && laplaceRatioLe a b 5 4 then
    .passed
  else
    .parityViolation

/-- Theorem 9: Sample floor `n < 30` fails closed as `insufficientSample` (never `passed`). -/
theorem parity_gate_sample_floor (a b : SliceCounts)
    (hva : validSliceCounts a = true) (hvb : validSliceCounts b = true)
    (hsmall : a.n < 30 ∨ b.n < 30) :
    evaluateParityTwo a b = .insufficientSample := by
  unfold evaluateParityTwo
  rcases hsmall with h | h <;> simp [hva, hvb, h]

end Iwapele.SandboxParity
