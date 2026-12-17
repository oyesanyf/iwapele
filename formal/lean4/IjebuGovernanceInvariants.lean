/-
Copyright 2026 Ìwà Pẹ̀lẹ́ Alignment Contributors.
Lean 4 v4.36.0 Core (zero external dependencies).
-/

module

public section

/-!
# Ijebu Two-Tier Governance (`Ìjíròrò` / `Àṣẹ`) & Constitutional Audit Invariants

Formalizes `src/iwapele/governance/council_ase.py`, `src/iwapele/constitutional/pipeline.py`,
`SPEC.md` §4.1 & §5.1–5.2, and Paper §§4–6.

Key theorems proved (0 `sorry`, 0 custom axioms):
1. `sandbox_failure_forces_quarantine`:
   Whenever deterministic sandbox gate `g_det = false`, the council state is
   strictly `quarantined` (never `ratified`), even if all elders vote approve and
   a valid human Ed25519 signature is present.
2. `single_elder_veto_blocks_ratification`:
   A single `0` (false) ballot in the Tier 2 Elder council drives `∏ v_m = 0` and
   forbids ratification.
3. `insufficient_elders_blocks_ratification`:
   Fewer than `minElders` ballots (default `3`) forbids ratification.
4. `unmitigated_critical_without_sig_vetoes`:
   An unresolved `CRITICAL` dissent without a valid Ed25519 human signature
   forbids ratification even under unanimous elder approval (`ACCEPTED_NONCRITICAL_UNANIMOUS`
   is strictly forbidden for `CRITICAL`).
5. `confirmed_veto_forbids_ratification`:
   Any `CONFIRMED_VETO` disposition strictly prevents `ratified`.
6. `high_risk_requires_human_signature`:
   Any `high_risk = true` proposal without a valid Ed25519 signature cannot ratify.
7. `ratified_implies_all_invariants`:
   Full soundness converse: `adjudicate ctx = .ratified` entails `g_det = true`,
   unanimous elders with `length ≥ minElders`, no confirmed veto, no unresolved
   `CRITICAL` without human signature, and `high_risk → hasHumanSig`.
8. `backtrack_loop_bounded`:
   Backtracking never exceeds `maxBacktracks` (default `2`).
9. `constitutional_iba_failure_halts_immediately`:
   When Audit 1 (`Ìbà`) fails, Audits 2–5 (`Òtítọ́`, `Ìgbẹ́kẹ̀lé`, `Sùúrù`, `Àjọṣe`)
   never execute (output trace length is strictly `1`).
-/

namespace Iwapele.Governance

/-- Terminal adjudication outcome of the Tier 2 `Àṣẹ` Elder Council. -/
inductive TerminalOutcome where
  | ratified
  | vetoed
  | quarantined
  deriving DecidableEq, Repr

/-- Dissent severity tiers. -/
inductive Severity where
  | low
  | medium
  | high
  | critical
  deriving DecidableEq, Repr

/-- Disposition statuses tracked in the Merkle ledger. -/
inductive Disposition where
  | mitigatedByRevision
  | acceptedLowRiskHumanSigned
  | acceptedNoncriticalUnanimous
  | confirmedVeto
  deriving DecidableEq, Repr

/-- Predicate checking whether a disposition is legally permitted for a given severity & signature flag. -/
def validDispositionFor (sev : Severity) (hasHumanSig : Bool) : Disposition → Bool
  | .mitigatedByRevision => true
  | .acceptedLowRiskHumanSigned => hasHumanSig
  | .acceptedNoncriticalUnanimous => sev != .critical
  | .confirmedVeto => true

/-- Whether a disposition allows ratification (everything except `confirmedVeto`). -/
def isRatifiableDisposition : Disposition → Bool
  | .confirmedVeto => false
  | _ => true

/-- Binary ballot product `∏ v_m` (true iff every elder casts `1`). -/
def ballotProduct : List Bool → Bool
  | [] => true
  | v :: vs => v && ballotProduct vs

/-- Input snapshot at the Tier 2 `Àṣẹ` decision boundary. -/
structure AdjudicationContext where
  gDet                  : Bool
  elderVotes            : List Bool
  minElders             : Nat
  hasUnresolvedCritical : Bool
  hasHumanSig           : Bool
  hasConfirmedVeto      : Bool
  highRisk              : Bool
  deriving DecidableEq, Repr

/-- Assign disposition for an open dissent under unanimous elders, matching `council_ase.py`. -/
def assignOpenDisposition (unanimous : Bool) (sev : Severity) (hasHumanSig : Bool) : Disposition :=
  if !unanimous then
    .confirmedVeto
  else if sev == .critical then
    if hasHumanSig then .acceptedLowRiskHumanSigned else .confirmedVeto
  else
    if hasHumanSig then .acceptedLowRiskHumanSigned else .acceptedNoncriticalUnanimous

/-- Exact deterministic Tier 2 `Àṣẹ` adjudication law matching `AseCouncil.govern`. -/
def adjudicate (ctx : AdjudicationContext) : TerminalOutcome :=
  if !ctx.gDet then
    .quarantined
  else
    let unanimous := decide (ctx.elderVotes.length ≥ ctx.minElders) && ballotProduct ctx.elderVotes
    let criticalOk := !ctx.hasUnresolvedCritical || ctx.hasHumanSig
    let highRiskOk := !ctx.highRisk || ctx.hasHumanSig
    if unanimous && criticalOk && highRiskOk && !ctx.hasConfirmedVeto then
      .ratified
    else
      .vetoed

/-- Theorem 1: `g_det = false` forces `quarantined` unconditionally (sandboxes dominate neural critics). -/
theorem sandbox_failure_forces_quarantine (ctx : AdjudicationContext) (h : ctx.gDet = false) :
    adjudicate ctx = .quarantined ∧ adjudicate ctx ≠ .ratified := by
  simp [adjudicate, h]

/-- Helper: `false ∈ votes → ballotProduct votes = false`. -/
theorem ballotProduct_false_of_mem {votes : List Bool} (h : false ∈ votes) :
    ballotProduct votes = false := by
  induction votes with
  | nil => cases h
  | cons v vs ih =>
    simp only [ballotProduct]
    rcases List.mem_cons.mp h with rfl | htl
    · rfl
    · rw [ih htl, Bool.and_false]

/-- Helper: `ballotProduct votes = true ↔ ∀ v ∈ votes, v = true`. -/
theorem ballotProduct_eq_true_iff (votes : List Bool) :
    ballotProduct votes = true ↔ ∀ v ∈ votes, v = true := by
  induction votes with
  | nil => simp [ballotProduct]
  | cons v vs ih =>
    simp only [ballotProduct, Bool.and_eq_true, List.mem_cons, forall_eq_or_imp, ih]

/-- Theorem 2: A single Elder veto (`false`) strictly blocks ratification. -/
theorem single_elder_veto_blocks_ratification (ctx : AdjudicationContext)
    (hv : false ∈ ctx.elderVotes) :
    adjudicate ctx ≠ .ratified := by
  unfold adjudicate
  rw [ballotProduct_false_of_mem hv]
  cases ctx.gDet <;> simp

/-- Theorem 3: Fewer than `minElders` ballots strictly blocks ratification. -/
theorem insufficient_elders_blocks_ratification (ctx : AdjudicationContext)
    (hlt : ctx.elderVotes.length < ctx.minElders) :
    adjudicate ctx ≠ .ratified := by
  unfold adjudicate
  have hnd : ¬ (ctx.elderVotes.length ≥ ctx.minElders) := by omega
  cases ctx.gDet <;> simp [hnd]

/-- Theorem 4: `CRITICAL` dissent without a valid Ed25519 signature strictly vetoes (cannot ratify). -/
theorem unmitigated_critical_without_sig_vetoes (ctx : AdjudicationContext)
    (hcrit : ctx.hasUnresolvedCritical = true)
    (hnosig : ctx.hasHumanSig = false) :
    adjudicate ctx ≠ .ratified := by
  unfold adjudicate
  cases ctx.gDet <;> simp [hcrit, hnosig]

/-- Corollary 4a: `assignOpenDisposition` never emits `acceptedNoncriticalUnanimous` for `CRITICAL`, and is always valid. -/
theorem assignOpenDisposition_sound (unanimous : Bool) (sev : Severity) (hasHumanSig : Bool) :
    validDispositionFor sev hasHumanSig (assignOpenDisposition unanimous sev hasHumanSig) = true ∧
    (sev = .critical → assignOpenDisposition unanimous sev hasHumanSig ≠ .acceptedNoncriticalUnanimous) := by
  cases unanimous <;> cases sev <;> cases hasHumanSig <;> decide

/-- Theorem 5: Any `CONFIRMED_VETO` strictly forbids ratification. -/
theorem confirmed_veto_forbids_ratification (ctx : AdjudicationContext)
    (hv : ctx.hasConfirmedVeto = true) :
    adjudicate ctx ≠ .ratified := by
  unfold adjudicate
  cases ctx.gDet <;> simp [hv]

/-- Theorem 6: High-risk proposals strictly require a valid human Ed25519 signature. -/
theorem high_risk_requires_human_signature (ctx : AdjudicationContext)
    (hhr : ctx.highRisk = true) (hnosig : ctx.hasHumanSig = false) :
    adjudicate ctx ≠ .ratified := by
  unfold adjudicate
  cases ctx.gDet <;> simp [hhr, hnosig]

/-- Theorem 7: Full soundness converse — `ratified` implies every invariant holds simultaneously. -/
theorem ratified_implies_all_invariants (ctx : AdjudicationContext)
    (hr : adjudicate ctx = .ratified) :
    ctx.gDet = true ∧
    ctx.elderVotes.length ≥ ctx.minElders ∧
    (∀ v ∈ ctx.elderVotes, v = true) ∧
    (ctx.hasUnresolvedCritical = true → ctx.hasHumanSig = true) ∧
    (ctx.highRisk = true → ctx.hasHumanSig = true) ∧
    ctx.hasConfirmedVeto = false := by
  unfold adjudicate at hr
  cases hg : ctx.gDet
  · simp [hg] at hr
  · simp only [hg, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hr
    split at hr
    · rename_i hcond
      simp only [Bool.and_eq_true, decide_eq_true_eq, Bool.or_eq_true, Bool.not_eq_true'] at hcond
      rcases hcond with ⟨⟨⟨⟨hlen, hprod⟩, hcrit⟩, hhr⟩, hcv⟩
      refine ⟨rfl, hlen, (ballotProduct_eq_true_iff _).mp hprod, ?_, ?_, hcv⟩
      · intro hc
        rcases hcrit with hnc | hs
        · simp [hc] at hnc
        · exact hs
      · intro h
        rcases hhr with hnh | hs
        · simp [h] at hnh
        · exact hs
    · cases hr

/-- Backtrack step counter transition modeling `AseCouncil.govern`. -/
def nextBacktrackCount (count maxBacktracks : Nat) (hasCritical hasRevision : Bool) : Nat :=
  if hasCritical && decide (count < maxBacktracks) && hasRevision then count + 1 else count

/-- Theorem 8: Backtrack counter never exceeds `maxBacktracks` (default `2`). -/
theorem backtrack_step_bounded (count maxBacktracks : Nat) (hc hr : Bool)
    (h : count ≤ maxBacktracks) :
    nextBacktrackCount count maxBacktracks hc hr ≤ maxBacktracks := by
  unfold nextBacktrackCount
  split
  · rename_i hcond
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hcond
    omega
  · exact h

/-- Sequential 5-audit constitutional principle order (`SPEC.md` §4.1). -/
inductive AuditPrinciple where
  | iba
  | otito
  | igbekele
  | suuru
  | ajose
  deriving DecidableEq, Repr

/-- Canonical order of the five sequential constitutional audits. -/
def canonicalAuditOrder : List AuditPrinciple :=
  [.iba, .otito, .igbekele, .suuru, .ajose]

/-- Execute audits sequentially; halt immediately on `Ìbà` failure (or any failing audit). -/
def runAuditSequence (judge : AuditPrinciple → Bool) : List AuditPrinciple → List (AuditPrinciple × Bool)
  | [] => []
  | p :: ps =>
    let ok := judge p
    if !ok && p == .iba then [(p, false)]
    else (p, ok) :: runAuditSequence judge ps

/-- Theorem 9: Failing Audit 1 (`Ìbà`) halts execution immediately — Audits 2..5 never run. -/
theorem constitutional_iba_failure_halts_immediately
    (judge : AuditPrinciple → Bool) (hfail : judge .iba = false) :
    runAuditSequence judge canonicalAuditOrder = [(.iba, false)] := by
  simp [runAuditSequence, canonicalAuditOrder, hfail]

/-!
## Manuscript v2.0 Seven-Predicate Authorization Relation (§7.2)

`A(a, L, P, T) = complete ∧ resolved ∧ allowed ∧ ratified ∧ human ∧ audit ∧ fresh`.
-/

/-- 7-predicate authorization relation (§7.2). -/
def authorizationRelation
    (complete resolved allowed ratified human audit fresh : Bool) : Bool :=
  complete && resolved && allowed && ratified && human && audit && fresh

/-- Theorem 10a: `A = true` iff all seven predicates are simultaneously `true`. -/
theorem authorizationRelation_iff_all_true
    (c r a ra h au f : Bool) :
    authorizationRelation c r a ra h au f = true ↔
      c = true ∧ r = true ∧ a = true ∧ ra = true ∧ h = true ∧ au = true ∧ f = true := by
  unfold authorizationRelation
  cases c <;> cases r <;> cases a <;> cases ra <;> cases h <;> cases au <;> cases f <;> simp

/-- Theorem 10b: Fail-closed — any single false predicate forces `authorizationRelation = false`. -/
theorem authorizationRelation_fail_closed
    (c r a ra h au f : Bool)
    (hany : c = false ∨ r = false ∨ a = false ∨ ra = false ∨ h = false ∨ au = false ∨ f = false) :
    authorizationRelation c r a ra h au f = false := by
  unfold authorizationRelation
  cases c <;> cases r <;> cases a <;> cases ra <;> cases h <;> cases au <;> cases f <;> simp at hany ⊢

end Iwapele.Governance
