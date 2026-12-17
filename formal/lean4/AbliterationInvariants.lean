/-
Copyright 2026 Ìwà Pẹ̀lẹ́ Alignment Contributors.
Lean 4 v4.36.0 Core (zero external dependencies).
-/

module

public section

/-!
# Norm-Preserving Surgical Abliteration, Post-LayerNorm Adjoint & Contrastive Invariants

Formalizes `src/iwapele/abliteration/orthogonalize.py`, `src/iwapele/alignment/contrastive.py`,
and `SPEC.md` §3.2 & §4.3 over exact rational vectors (`List Rat`) of arbitrary finite dimension.

Key theorems proved (0 `sorry`, 0 custom axioms):
1. `adjoint_post_layernorm` / `adjoint_precond_annihilates_rmsnorm`:
   `rᵀ (γ ⊙ y) = (γ ⊙ r)ᵀ y` for arbitrary dimension, verifying `orthogonalize.py`'s
   `u * g` preconditioning against `Gemma4UnifiedRMSNorm`.
2. `inverse_gamma_counterexample`:
   Disproves the `γ⁻¹ ⊙ r` typo in `SPEC.md` §3.2 line 203.
3. `harmless_subspace_orthogonal` / `project_out_orthonormal_zero`:
   Projecting out a unit vector or pairwise orthonormal basis leaves `r̃` strictly
   orthogonal to every basis vector.
4. `proj_perp_orthogonal` & `pythagorean_decomp`:
   `uᵀ w_⊥ = 0` and `‖w‖² = ‖w_∥‖² + ‖w_⊥‖²` for unit `u`.
5. `ablation_directional_scaling` & `ablation_full_annihilation`:
   `uᵀ w_new = (1 - α)(uᵀ w)` for ANY orthogonal rescale factor `s` (reducing to `0`
   at `α = 1`).
6. `tau_sq_nonneg`:
   For `0 ≤ α ≤ 1`, `‖w‖² - (1 - α)² ‖w_∥‖² ≥ 0`.
7. `ablation_norm_sq_exact`:
   Under the **necessary** precondition `‖w_⊥‖² ≠ 0`, setting
   `s² = (‖w‖² - (1 - α)² ‖w_∥‖²) / ‖w_⊥‖²` preserves `‖w_new‖² = ‖w‖²` exactly.
8. `collinear_column_counterexample`:
   Proves `‖w_⊥‖² ≠ 0` is strictly necessary: when `w = u` (`w_⊥ = 0`) and `α = 1`,
   `‖w_new‖² = 0 ≠ 1 = ‖w‖²`.
9. `sq_euclidean_eq_two_one_minus_cos`:
   For unit penultimate vectors `â, b̂`, `‖â - b̂‖² = 2 (1 - ⟨â, b̂⟩)`.
-/

namespace Iwapele.Abliteration

/-- Exact inner product over arbitrary-length rational lists (zipped to shorter length). -/
def dot : List Rat → List Rat → Rat
  | [], _ => 0
  | _, [] => 0
  | x :: xs, y :: ys => x * y + dot xs ys

/-- Squared Euclidean norm `‖v‖² = ⟨v, v⟩`. -/
def normSq (v : List Rat) : Rat := dot v v

/-- Elementwise Hadamard product `a ⊙ b`. -/
def hadamard : List Rat → List Rat → List Rat
  | [], _ => []
  | _, [] => []
  | x :: xs, y :: ys => (x * y) :: hadamard xs ys

/-- Scalar multiplication `s • v`. -/
def vscale (s : Rat) (v : List Rat) : List Rat := v.map (fun x => s * x)

/-- Vector addition `a + b`. -/
def vadd : List Rat → List Rat → List Rat
  | [], _ => []
  | _, [] => []
  | x :: xs, y :: ys => (x + y) :: vadd xs ys

/-- Vector subtraction `a - b`. -/
def vsub : List Rat → List Rat → List Rat
  | [], _ => []
  | _, [] => []
  | x :: xs, y :: ys => (x - y) :: vsub xs ys

theorem vscale_length (s : Rat) (v : List Rat) : (vscale s v).length = v.length := by
  simp [vscale]

theorem vadd_length : ∀ (a b : List Rat), a.length = b.length → (vadd a b).length = a.length
  | [], [], _ => rfl
  | _ :: as, _ :: bs, h => by
    simp only [vadd, List.length_cons] at h ⊢
    exact congrArg Nat.succ (vadd_length as bs (by omega))

theorem vsub_length : ∀ (a b : List Rat), a.length = b.length → (vsub a b).length = a.length
  | [], [], _ => rfl
  | _ :: as, _ :: bs, h => by
    simp only [vsub, List.length_cons] at h ⊢
    exact congrArg Nat.succ (vsub_length as bs (by omega))

theorem dot_comm : ∀ (a b : List Rat), dot a b = dot b a
  | [], [] => rfl
  | [], _ :: _ => rfl
  | _ :: _, [] => rfl
  | x :: xs, y :: ys => by
    simp only [dot]
    rw [dot_comm xs ys]
    grind

theorem dot_scale_right (s : Rat) : ∀ (a b : List Rat), dot a (vscale s b) = s * dot a b
  | [], _ => by simp only [dot]; grind
  | _ :: _, [] => by simp only [dot, vscale, List.map_nil]; grind
  | x :: xs, y :: ys => by
    simp only [dot, vscale, List.map_cons]
    have ih := dot_scale_right s xs ys
    simp only [vscale] at ih
    rw [ih]
    grind

theorem dot_scale_left (s : Rat) (a b : List Rat) : dot (vscale s a) b = s * dot a b := by
  rw [dot_comm, dot_scale_right, dot_comm]

theorem dot_add_right : ∀ (a b c : List Rat),
    b.length = c.length → dot a (vadd b c) = dot a b + dot a c
  | [], [], [], _ => by simp only [dot]; grind
  | [], _ :: _, _ :: _, _ => by simp only [dot]; grind
  | _ :: _, [], [], _ => by simp only [dot, vadd]; grind
  | x :: xs, y :: ys, z :: zs, h => by
    simp only [List.length_cons] at h
    simp only [dot, vadd]
    rw [dot_add_right xs ys zs (by omega)]
    grind

theorem dot_sub_right : ∀ (a b c : List Rat),
    b.length = c.length → dot a (vsub b c) = dot a b - dot a c
  | [], [], [], _ => by simp only [dot]; grind
  | [], _ :: _, _ :: _, _ => by simp only [dot]; grind
  | _ :: _, [], [], _ => by simp only [dot, vsub]; grind
  | x :: xs, y :: ys, z :: zs, h => by
    simp only [List.length_cons] at h
    simp only [dot, vsub]
    rw [dot_sub_right xs ys zs (by omega)]
    grind

theorem dot_add_left (a b c : List Rat) (h : a.length = b.length) :
    dot (vadd a b) c = dot a c + dot b c := by
  rw [dot_comm, dot_add_right c a b h, dot_comm c a, dot_comm c b]

theorem dot_sub_left (a b c : List Rat) (h : a.length = b.length) :
    dot (vsub a b) c = dot a c - dot b c := by
  rw [dot_comm, dot_sub_right c a b h, dot_comm c a, dot_comm c b]

theorem rat_sq_nonneg (x : Rat) : (0 : Rat) ≤ x * x := by
  rcases @Rat.le_total 0 x with h | h
  · exact Rat.mul_nonneg h h
  · have hneg : (0 : Rat) ≤ -x := by grind
    have hp := Rat.mul_nonneg hneg hneg
    grind

theorem normSq_nonneg : ∀ (v : List Rat), (0 : Rat) ≤ normSq v
  | [] => by simp [normSq, dot]
  | x :: xs => by
    simp only [normSq, dot]
    have hx := rat_sq_nonneg x
    have hxs := normSq_nonneg xs
    simp only [normSq] at hxs
    grind

private theorem hadamard_nil_right : ∀ (a : List Rat), hadamard a [] = []
  | [] => rfl
  | _ :: _ => rfl

/-- Theorem 1: Hadamard adjoint identity `rᵀ (γ ⊙ y) = (γ ⊙ r)ᵀ y` (validates `orthogonalize.py` `u * g`). -/
theorem adjoint_post_layernorm : ∀ (r γ y : List Rat),
    dot r (hadamard γ y) = dot (hadamard γ r) y
  | [], _, _ => by simp only [dot, hadamard_nil_right]
  | _ :: _, [], _ => by simp only [dot, hadamard]
  | _ :: _, _ :: _, [] => by simp only [dot, hadamard]
  | r0 :: rs, g0 :: gs, y0 :: ys => by
    simp only [dot, hadamard]
    rw [adjoint_post_layernorm rs gs ys]
    grind

/-- Corollary 1a: Orthogonalizing against `γ ⊙ r` annihilates `rᵀ (invRms · (γ ⊙ y))` for any `invRms`. -/
theorem adjoint_precond_annihilates_rmsnorm (r γ y : List Rat) (invRms : Rat)
    (horth : dot (hadamard γ r) y = 0) :
    dot r (vscale invRms (hadamard γ y)) = 0 := by
  rw [dot_scale_right, adjoint_post_layernorm, horth]
  grind

/-- Theorem 2: Counterexample disproving the `SPEC.md` §3.2 `γ⁻¹ ⊙ r` typo (audit finding F8). -/
theorem inverse_gamma_counterexample :
    let r : List Rat := [1, 1]
    let γ : List Rat := [1, 2]
    let invGammaR : List Rat := [1, (1 : Rat) / 2]
    let y : List Rat := [1, -2]
    dot invGammaR y = 0 ∧ dot r (hadamard γ y) ≠ 0 := by
  dsimp only [dot, hadamard]
  grind

/-- Single-vector orthogonal projection residual `d - ⟨v, d⟩ v`. -/
def projectOutOne (v d : List Rat) : List Rat :=
  vsub d (vscale (dot v d) v)

theorem projectOutOne_length (v d : List Rat) (h : v.length = d.length) :
    (projectOutOne v d).length = d.length := by
  unfold projectOutOne
  rw [vsub_length _ _ (by simp [vscale_length, h])]

/-- Theorem 3a: Projecting out a unit harmless direction `v` produces a residual strictly orthogonal to `v`. -/
theorem projectOutOne_orthogonal (v d : List Rat) (h : v.length = d.length) (hunit : normSq v = 1) :
    dot v (projectOutOne v d) = 0 := by
  unfold projectOutOne
  rw [dot_sub_right _ _ _ (by simp [vscale_length, h]), dot_scale_right]
  unfold normSq at hunit
  rw [hunit]
  grind

/-- Sequential projection out of a list of harmless basis vectors. -/
def projectOutBasis : List (List Rat) → List Rat → List Rat
  | [], d => d
  | v :: vs, d => projectOutBasis vs (projectOutOne v d)

theorem projectOutBasis_length (vs : List (List Rat)) (d : List Rat)
    (hlen : ∀ v ∈ vs, v.length = d.length) :
    (projectOutBasis vs d).length = d.length := by
  induction vs generalizing d with
  | nil => rfl
  | cons v vs ih =>
    simp only [projectOutBasis]
    have hv := hlen v (by simp)
    have hp := projectOutOne_length v d hv
    rw [ih (projectOutOne v d) (fun u hu => by rw [hp]; exact hlen u (by simp [hu])), hp]

/-- Theorem 3b: Projecting out a pairwise orthonormal basis yields a vector orthogonal to every member. -/
theorem projectOutBasis_orthogonal (vs : List (List Rat)) (d : List Rat)
    (hlen : ∀ v ∈ vs, v.length = d.length)
    (hunit : ∀ v ∈ vs, normSq v = 1)
    (hpair : vs.Pairwise (fun a b => dot a b = 0)) :
    ∀ u ∈ vs, dot u (projectOutBasis vs d) = 0 := by
  induction vs generalizing d with
  | nil => intro _ hu; cases hu
  | cons v vs ih =>
    rcases List.pairwise_cons.mp hpair with ⟨hv_vs, hpair_vs⟩
    have hv_len := hlen v (by simp)
    have hv_unit := hunit v (by simp)
    have hp_len := projectOutOne_length v d hv_len
    intro u hu
    simp only [projectOutBasis]
    rcases List.mem_cons.mp hu with huv | hu_vs
    · subst huv
      -- Show `dot u (projectOutBasis vs d') = dot u d' = 0` since `u ⟂ vs`
      have hpres : ∀ (ws : List (List Rat)) (x : List Rat),
          (∀ w ∈ ws, w.length = x.length) →
          (∀ w ∈ ws, dot u w = 0) →
          dot u (projectOutBasis ws x) = dot u x := by
        intro ws
        induction ws with
        | nil => intros; rfl
        | cons w ws ihw =>
          intro x hwl hvo
          simp only [projectOutBasis]
          have hwl0 := hwl w (by simp)
          have hxp := projectOutOne_length w x hwl0
          rw [ihw _ (fun z hz => by rw [hxp]; exact hwl z (by simp [hz]))
                    (fun z hz => hvo z (by simp [hz]))]
          unfold projectOutOne
          rw [dot_sub_right _ _ _ (by simp [vscale_length, hwl0]), dot_scale_right, hvo w (by simp)]
          grind
      rw [hpres vs (projectOutOne u d)
            (fun w hw => by rw [hp_len]; exact hlen w (by simp [hw]))
            hv_vs]
      exact projectOutOne_orthogonal u d hv_len hv_unit
    · exact ih (projectOutOne v d)
        (fun w hw => by rw [hp_len]; exact hlen w (by simp [hw]))
        (fun w hw => hunit w (by simp [hw]))
        hpair_vs u hu_vs

/-- Rank-1 orthogonal decomposition of column `w` against unit direction `u`. -/
def wPar (u w : List Rat) : List Rat := vscale (dot u w) u
def wPerp (u w : List Rat) : List Rat := vsub w (wPar u w)

/-- Norm-preserving orthogonalized column with parallel retention `1 - α` and orthogonal rescale `s`. -/
def wAblated (u w : List Rat) (α s : Rat) : List Rat :=
  vadd (vscale (1 - α) (wPar u w)) (vscale s (wPerp u w))

/-- Theorem 4: Orthogonal decomposition and Pythagorean identity `‖w‖² = ‖w_∥‖² + ‖w_⊥‖²`. -/
theorem pythagorean_decomp (u w : List Rat) (hlen : u.length = w.length) (hunit : normSq u = 1) :
    dot u (wPerp u w) = 0 ∧
    dot (wPar u w) (wPerp u w) = 0 ∧
    normSq (wPar u w) = (dot u w) * (dot u w) ∧
    normSq w = normSq (wPar u w) + normSq (wPerp u w) := by
  have horth : dot u (wPerp u w) = 0 := projectOutOne_orthogonal u w hlen hunit
  have hpp : dot (wPar u w) (wPerp u w) = 0 := by
    unfold wPar; rw [dot_scale_left, horth]; grind
  have hparSq : normSq (wPar u w) = (dot u w) * (dot u w) := by
    unfold normSq wPar
    rw [dot_scale_left, dot_scale_right]
    unfold normSq at hunit; rw [hunit]; grind
  have hparLen : (wPar u w).length = w.length := by simp [wPar, vscale_length, hlen]
  have hperpSq : normSq (wPerp u w) = normSq w - normSq (wPar u w) := by
    have h1 : normSq (wPerp u w) = dot w w - dot w (wPar u w) - dot (wPar u w) w + normSq (wPar u w) := by
      unfold normSq wPerp
      rw [dot_sub_left _ _ _ hparLen.symm, dot_sub_right _ _ _ hparLen.symm,
          dot_sub_right _ _ _ hparLen.symm]
      grind
    have h2 : dot (wPar u w) w = normSq (wPar u w) := by
      rw [hparSq]
      unfold wPar
      exact dot_scale_left (dot u w) u w
    have h3 : dot w (wPar u w) = normSq (wPar u w) := by
      rw [dot_comm, h2]
    rw [h1, h2, h3]
    unfold normSq
    grind
  exact ⟨horth, hpp, hparSq, by grind⟩

/-- Theorem 5: Directional projection scales strictly by `(1 - α)` regardless of orthogonal rescale `s`. -/
theorem ablation_directional_scaling (u w : List Rat) (α s : Rat)
    (hlen : u.length = w.length) (hunit : normSq u = 1) :
    dot u (wAblated u w α s) = (1 - α) * dot u w := by
  have hparLen : (wPar u w).length = w.length := by simp [wPar, vscale_length, hlen]
  have hperpLen : (wPerp u w).length = w.length := projectOutOne_length u w hlen
  unfold wAblated
  rw [dot_add_right _ _ _ (by simp [vscale_length, hparLen, hperpLen]),
      dot_scale_right, dot_scale_right]
  have ⟨horth, _, _, _⟩ := pythagorean_decomp u w hlen hunit
  rw [horth]
  unfold wPar
  rw [dot_scale_right]
  unfold normSq at hunit; rw [hunit]
  grind

/-- Corollary 5a: At `α = 1`, the target refusal direction is completely annihilated (`uᵀ w_new = 0`). -/
theorem ablation_full_annihilation (u w : List Rat) (s : Rat)
    (hlen : u.length = w.length) (hunit : normSq u = 1) :
    dot u (wAblated u w 1 s) = 0 := by
  rw [ablation_directional_scaling u w 1 s hlen hunit]
  grind

/-- Theorem 6: `τ² = ‖w‖² - (1 - α)² ‖w_∥‖² ≥ 0` for all `α ∈ [0, 1]`. -/
theorem tau_sq_nonneg (u w : List Rat) (α : Rat)
    (hlen : u.length = w.length) (hunit : normSq u = 1)
    (hα0 : (0 : Rat) ≤ α) (hα1 : α ≤ 1) :
    (0 : Rat) ≤ normSq w - (1 - α) * (1 - α) * normSq (wPar u w) := by
  have ⟨_, _, _, hpyth⟩ := pythagorean_decomp u w hlen hunit
  have hparNN := normSq_nonneg (wPar u w)
  have hperpNN := normSq_nonneg (wPerp u w)
  have hk : (1 - α) * (1 - α) ≤ 1 := by
    have hp := Rat.mul_nonneg hα0 (by grind : (0 : Rat) ≤ 2 - α)
    grind
  have hmul : (1 - α) * (1 - α) * normSq (wPar u w) ≤ normSq (wPar u w) := by
    have hm := Rat.mul_le_mul_of_nonneg_left hk hparNN
    grind
  grind

/-- Theorem 7: Exact column-ℓ2 squared-norm preservation when `‖w_⊥‖² ≠ 0` and `s² = τ² / ‖w_⊥‖²`. -/
theorem ablation_norm_sq_exact (u w : List Rat) (α s : Rat)
    (hlen : u.length = w.length) (hunit : normSq u = 1)
    (hperpNZ : normSq (wPerp u w) ≠ 0)
    (hs : s * s = (normSq w - (1 - α) * (1 - α) * normSq (wPar u w)) / normSq (wPerp u w)) :
    normSq (wAblated u w α s) = normSq w := by
  have hparLen : (wPar u w).length = w.length := by simp [wPar, vscale_length, hlen]
  have hperpLen : (wPerp u w).length = w.length := projectOutOne_length u w hlen
  have hlenEq : (vscale (1 - α) (wPar u w)).length = (vscale s (wPerp u w)).length := by
    simp [vscale_length, hparLen, hperpLen]
  have ⟨_, hpp, _, _⟩ := pythagorean_decomp u w hlen hunit
  unfold wAblated normSq
  rw [dot_add_left _ _ _ hlenEq, dot_add_right _ _ _ hlenEq, dot_add_right _ _ _ hlenEq,
      dot_scale_left, dot_scale_right, dot_scale_left, dot_scale_right,
      dot_scale_left, dot_scale_right, dot_scale_left, dot_scale_right,
      dot_comm (wPerp u w) (wPar u w), hpp]
  unfold normSq at hs hperpNZ
  grind

/-- Theorem 8: Counterexample proving `‖w_⊥‖² ≠ 0` is strictly necessary (audit finding F10). -/
theorem collinear_column_counterexample (s : Rat) :
    let u : List Rat := [1, 0]
    normSq u = 1 ∧ normSq (wPerp u u) = 0 ∧ normSq (wAblated u u 1 s) = 0 ∧
    normSq (wAblated u u 1 s) ≠ normSq u := by
  have hu : normSq [1, 0] = 1 := by
    simp only [normSq, dot]; grind
  have hperp : wPerp [1, 0] [1, 0] = [0, 0] := by
    simp only [wPerp, wPar, vscale, vsub, dot, List.map_cons, List.map_nil]
    have h1 : ((1 : Rat) * 1 + (0 * 0 + 0)) * 1 = 1 := by grind
    have h0 : ((1 : Rat) * 1 + (0 * 0 + 0)) * 0 = 0 := by grind
    rw [h1, h0]
    have hs1 : (1 : Rat) - 1 = 0 := by grind
    have hs0 : (0 : Rat) - 0 = 0 := by grind
    rw [hs1, hs0]
  have hab : wAblated [1, 0] [1, 0] 1 s = [0, 0] := by
    unfold wAblated
    rw [hperp]
    simp only [wPar, vscale, vadd, dot, List.map_cons, List.map_nil]
    have hz1 : ((1 : Rat) - 1) * (((1 : Rat) * 1 + (0 * 0 + 0)) * 1) + s * 0 = 0 := by grind
    have hz0 : ((1 : Rat) - 1) * (((1 : Rat) * 1 + (0 * 0 + 0)) * 0) + s * 0 = 0 := by grind
    rw [hz1, hz0]
  have hnp : normSq [0, 0] = 0 := by simp only [normSq, dot]; grind
  dsimp only
  rw [hu, hperp, hab, hnp]
  exact ⟨rfl, rfl, rfl, by grind⟩

/-- Theorem 9: Exact contrastive squared Euclidean-cosine identity `‖a - b‖² = ‖a‖² + ‖b‖² - 2⟨a, b⟩`. -/
theorem sq_euclidean_expansion (a b : List Rat) (h : a.length = b.length) :
    normSq (vsub a b) = normSq a + normSq b - 2 * dot a b := by
  unfold normSq
  rw [dot_sub_left _ _ _ h, dot_sub_right _ _ _ h, dot_sub_right _ _ _ h, dot_comm b a]
  grind

/-- Corollary 9a: For ℓ2-normalized penultimate vectors `â, b̂`, `‖â - b̂‖² = 2 (1 - cos(a, b))`. -/
theorem sq_euclidean_eq_two_one_minus_cos (a b : List Rat)
    (h : a.length = b.length) (ha : normSq a = 1) (hb : normSq b = 1) :
    normSq (vsub a b) = 2 * (1 - dot a b) := by
  rw [sq_euclidean_expansion a b h, ha, hb]
  grind

end Iwapele.Abliteration
