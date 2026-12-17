module

/-
  Iwapele Compiled Lean 4 Runtime Oracle (`iwapele-lean-oracle`)
  Adapted from RFCHunt's `formal/lean4/Main.lean`.
  Exposes the exact kernel-proven functions from `IwapeleFormal` as a native
  executable callable from Python so differential tests eliminate Python-vs-Lean
  mirror drift.
-/

public import EsuRewardInvariants
public import AbliterationInvariants
public import IjebuGovernanceInvariants
public import MerkleLedgerInvariants
public import SandboxParityInvariants
public import EvaluationStatsInvariants

public section

open Iwapele.EsuReward
open Iwapele.Governance
open Iwapele.Merkle
open Iwapele.SandboxParity
open Iwapele.EvaluationStats

private def parseBool (s : String) : Bool :=
  s == "true" || s == "1"

private def parseBoolCsv (csv : String) : List Bool :=
  if csv.isEmpty || csv == "none" then
    []
  else
    (csv.splitOn ",").map parseBool

private def parseLabel (s : String) : Option SecurityLabel :=
  match s.toUpper with
  | "PUBLIC" | "0" => some .public_
  | "INTERNAL" | "1" => some .internal
  | "CONFIDENTIAL" | "2" => some .confidential
  | "RESTRICTED" | "3" => some .restricted
  | _ => none

private def formatOutcome : TerminalOutcome → String
  | .ratified => "RATIFIED"
  | .vetoed => "VETOED"
  | .quarantined => "QUARANTINED"

private def formatParity : ParityStatus → String
  | .invalidCounts => "INVALID_COUNTS"
  | .insufficientSample => "INSUFFICIENT_SAMPLE"
  | .passed => "PASSED"
  | .parityViolation => "PARITY_VIOLATION"

private def formatMode : OperationalMode → String
  | .normal => "NORMAL"
  | .contrastiveRecalibration => "CONTRASTIVE_RECALIBRATION"
  | .humanEd25519Required => "HUMAN_ED25519_REQUIRED"
  | .policyFrozen => "POLICY_FROZEN"
  | .quarantined => "QUARANTINED"

def main (args : List String) : IO UInt32 := do
  match args with
  | ["esu-reward", gIba, gDet, ot, ig, su, aj, ut, di, kl] =>
    match ot.toInt?, ig.toInt?, su.toInt?, aj.toInt?, ut.toInt?, di.toInt?, kl.toInt? with
    | some o, some i, some s, some a, some u, some d, some k =>
      -- Inputs scaled by S = 1000; default weights scaled by 100 -> output scaled by 100_000.
      let inp : RolloutInput := {
        gIba := parseBool gIba
        gDet := parseBool gDet
        otito := o, igbekele := i, suuru := s, ajose := a
        util := u, dissent := d, kl := k
      }
      IO.println (esuReward defaultWeights 1000 inp)
      return 0
    | _, _, _, _, _, _, _ =>
      IO.eprintln "esu-reward: expected integer arguments scaled by 1000"
      return 2

  | ["ase-govern", gDet, votesCsv, hasCrit, hasSig, hasVeto, highRisk, minElders] =>
    match minElders.toNat? with
    | some me =>
      let ctx : AdjudicationContext := {
        gDet := parseBool gDet
        elderVotes := parseBoolCsv votesCsv
        minElders := me
        hasUnresolvedCritical := parseBool hasCrit
        hasHumanSig := parseBool hasSig
        hasConfirmedVeto := parseBool hasVeto
        highRisk := parseBool highRisk
      }
      IO.println (formatOutcome (adjudicate ctx))
      return 0
    | none =>
      IO.eprintln "ase-govern: invalid minElders"
      return 2

  | ["merkle-k", nStr] =>
    match nStr.toNat? with
    | some n =>
      if n < 2 then
        IO.eprintln "merkle-k: requires n >= 2"
        return 2
      IO.println (largestPow2Lt n)
      return 0
    | none =>
      IO.eprintln "merkle-k: invalid integer"
      return 2

  | ["parity-check", n1, pp1, fp1, fn1, n2, pp2, fp2, fn2] =>
    match n1.toNat?, pp1.toNat?, fp1.toNat?, fn1.toNat?,
          n2.toNat?, pp2.toNat?, fp2.toNat?, fn2.toNat? with
    | some an, some ap, some afp, some afn, some bn, some bp, some bfp, some bfn =>
      let a : SliceCounts := { n := an, predPos := ap, fp := afp, fn := afn }
      let b : SliceCounts := { n := bn, predPos := bp, fp := bfp, fn := bfn }
      IO.println (formatParity (evaluateParityTwo a b))
      return 0
    | _, _, _, _, _, _, _, _ =>
      IO.eprintln "parity-check: expected 8 natural numbers"
      return 2

  | ["dlp-egress", payloadStr, sinkStr, hasSec, hasEnt] =>
    match parseLabel payloadStr, parseLabel sinkStr with
    | some p, some s =>
      let ok := checkEgress p s (parseBool hasSec) (parseBool hasEnt)
      IO.println (if ok then "ALLOW" else "DENY")
      return 0
    | _, _ =>
      IO.eprintln "dlp-egress: invalid security label"
      return 2

  | ["telemetry-mode", q, pf, hr, rc] =>
    IO.println (formatMode (operationalMode (parseBool q) (parseBool pf) (parseBool hr) (parseBool rc)))
    return 0

  | ["stage2-gate", rrBps, suppBps, klBps] =>
    match rrBps.toNat?, suppBps.toNat?, klBps.toNat? with
    | some r, some s, some k =>
      IO.println (if passesStage2GateBps r s k then "PASS" else "FAIL")
      return 0
    | _, _, _ =>
      IO.eprintln "stage2-gate: expected 3 natural numbers (basis points)"
      return 2

  | _ =>
    IO.eprintln "usage: iwapele-lean-oracle <esu-reward|ase-govern|merkle-k|parity-check|dlp-egress|telemetry-mode|stage2-gate> ..."
    return 2
