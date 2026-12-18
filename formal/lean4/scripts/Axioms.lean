/-
Copyright 2026 Google LLC
Adapted from RFCHunt for IwapeleFormal (strictly foundational axioms only).

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0
-/

import Lean

/-!
# Declaration-ownership and axiom audit for `Iwapele`

Audits every declaration in the `Iwapele` formal verification suite (zero external
dependencies, zero custom axioms, zero megatheorems) for duplicate declarations
and strict transitive axiom compliance within `{propext, Classical.choice, Quot.sound}`.
-/

open Lean

namespace IwapeleAxiomAudit

def allowedAxioms : List Name := [``propext, ``Classical.choice, ``Quot.sound]

def iwapeleRootModules : Array Name := #[
  `Iwapele,
  `EsuRewardInvariants,
  `AbliterationInvariants,
  `IjebuGovernanceInvariants,
  `MerkleLedgerInvariants,
  `SandboxParityInvariants,
  `EvaluationStatsInvariants,
  `RecursiveDefenseInvariants
]

def declOwningMod (env : Environment) (declName : Name) : Name :=
  (env.getModuleIdxFor? declName).bind (env.allImportedModuleNames[·.toNat]?) |>.getD env.mainModule

def inAuditedTarget (roots explicitMods : Array Name) (mod : Name) : Bool :=
  (explicitMods ++ roots).any (fun r => mod == r || r.isPrefixOf mod) ||
  (roots.contains `Iwapele && iwapeleRootModules.contains mod)

structure SharedAxiomsState where
  seen   : NameMap (Array Name) := {}
  axioms : NameSet := {}

abbrev SharedAxiomsM := ReaderT Environment (StateM SharedAxiomsState)

private partial def collectAxiomsShared (c : Name) : SharedAxiomsM Unit := do
  let s ← get
  if let some axs := s.seen.find? c then
    modify fun st => { st with axioms := axs.foldl (·.insert ·) st.axioms }
    return
  let saved := s.axioms
  modify fun st => { st with axioms := {}, seen := st.seen.insert c #[] }
  let collect (e : Expr) : SharedAxiomsM Unit := e.getUsedConstants.forM collectAxiomsShared
  match (← read).checked.get.find? c with
  | some (.axiomInfo v) => modify (fun st => { st with axioms := st.axioms.insert c }) *> collect v.type
  | some (.defnInfo v) | some (.thmInfo v) | some (.opaqueInfo v) => collect v.type *> collect v.value
  | some (.ctorInfo v) | some (.recInfo v) => collect v.type
  | some (.inductInfo v) => collect v.type *> v.ctors.forM collectAxiomsShared
  | some (.quotInfo _) | none => pure ()
  let result := (← get).axioms.toArray.qsort Name.lt
  modify fun st => { seen := st.seen.insert c result, axioms := result.foldl (·.insert ·) saved }

def collectAxiomsBatch (env : Environment) (decls : Array Name) : Array (Name × Array Name) :=
  let go : SharedAxiomsM _ := decls.mapM fun d => do
    collectAxiomsShared d
    return (d, ((← get).seen.find? d).getD #[])
  (go.run (env.setExporting false)).run' {}

abbrev AxiomCacheM := ReaderT Environment (StateM (NameMap Bool))

partial def reachesNonFoundationalAxiom (c : Name) : AxiomCacheM Bool := do
  if let some res := (← get).find? c then return res
  modify (·.insert c false)
  let anyExpr (es : Array Expr) : AxiomCacheM Bool :=
    es.anyM (·.getUsedConstants.anyM reachesNonFoundationalAxiom)
  let res ← match (← read).checked.get.find? c with
    | some (.axiomInfo v) => if !allowedAxioms.contains c then pure true else anyExpr #[v.type]
    | some (.defnInfo v) | some (.thmInfo v) | some (.opaqueInfo v) => anyExpr #[v.type, v.value]
    | some (.ctorInfo v) | some (.recInfo v) => anyExpr #[v.type]
    | some (.inductInfo v) => (anyExpr #[v.type]) <||> v.ctors.anyM reachesNonFoundationalAxiom
    | some (.quotInfo _) | none => pure false
  modify (·.insert c res)
  return res

private def foundationalBit (c : Name) : UInt8 :=
  if c == ``propext then 1
  else if c == ``Classical.choice then 2
  else if c == ``Quot.sound then 4
  else 0

abbrev FoundationalMaskM := ReaderT Environment (StateM (NameMap UInt8))

partial def foundationalAxiomMask (c : Name) : FoundationalMaskM UInt8 := do
  if let some res := (← get).find? c then return res
  modify (·.insert c 0)
  let foldConsts (cs : Array Name) (init : UInt8) : FoundationalMaskM UInt8 := do
    let mut acc := init
    for u in cs do
      if acc == 7 then break
      acc := acc ||| (← foundationalAxiomMask u)
    return acc
  let res ← match (← read).checked.get.find? c with
    | some (.axiomInfo v) => foldConsts v.type.getUsedConstants (foundationalBit c)
    | some (.defnInfo v) | some (.thmInfo v) | some (.opaqueInfo v) =>
      foldConsts v.value.getUsedConstants (← foldConsts v.type.getUsedConstants 0)
    | some (.ctorInfo v) | some (.recInfo v) => foldConsts v.type.getUsedConstants 0
    | some (.inductInfo v) =>
      foldConsts v.ctors.toArray (← foldConsts v.type.getUsedConstants 0)
    | some (.quotInfo _) | none => pure 0
  modify (·.insert c res)
  return res

def checkDuplicates (env : Environment) (localModules : NameSet) : IO UInt32 := do
  let modules := env.allImportedModuleNames
  let mut owners : NameMap Name := {}
  let mut bad := 0
  for i in [:modules.size] do
    let mod := modules[i]!
    if !localModules.contains mod then continue
    for name in env.header.moduleData[i]!.constNames do
      match owners.find? name with
      | none => owners := owners.insert name mod
      | some prev =>
        if prev != mod && !isReservedName env name then
          IO.eprintln s!"duplicate-declarations: {name} is declared in both {prev} and {mod}"
          bad := bad + 1
  if bad != 0 then return 1
  IO.println s!"duplicate-declarations: checked {localModules.size} local modules; no duplicate declarations."
  return 0

def auditResults (env : Environment) (roots explicitMods : Array Name) :
    Nat × Array String × Array String := Id.run do
  let privEnv := env.setExporting false
  let modNames := env.allImportedModuleNames
  let candidates := env.constants.fold (init := #[]) fun cands d _ =>
    match (env.getModuleIdxFor? d).bind (modNames[·.toNat]?) with
    | some m => if inAuditedTarget roots explicitMods m then cands.push d else cands
    | none => cands
  let nonPure := (candidates.filterM reachesNonFoundationalAxiom |>.run privEnv).run' {}
  let mut messages : Array String := #[]
  for (declName, axs) in collectAxiomsBatch env nonPure do
    let extra := axs.filter (!allowedAxioms.contains ·)
    if !extra.isEmpty then
      let declMod := declOwningMod env declName
      messages := messages.push s!"  {declName} ({declMod}) → disallowed axiom(s) {extra.toList}"
  let usedAxioms : Array String :=
    if !messages.isEmpty then #[]
    else
      let stdMask : UInt8 := ((do
        let mut acc : UInt8 := 0
        for d in candidates do
          if acc == 7 then break
          acc := acc ||| (← foundationalAxiomMask d)
        return acc).run privEnv).run' {}
      (allowedAxioms.filter fun a => (stdMask &&& foundationalBit a) != 0).toArray.map toString
  (candidates.size, usedAxioms, messages)

end IwapeleAxiomAudit

def main (args : List String) : IO UInt32 := do
  let roots := if args.isEmpty then #[`Iwapele] else args.toArray.map String.toName
  try
    Lean.initSearchPath (← Lean.findSysroot)
    let modules := IwapeleAxiomAudit.iwapeleRootModules
    let env ← Lean.importModules
      (modules.map ({ module := ·, importAll := true }))
      {}
      (trustLevel := 1024)
      (loadExts := false)
    let localModules := modules.foldl (·.insert ·) ({} : Lean.NameSet)
    let dupStatus ← IwapeleAxiomAudit.checkDuplicates env localModules
    if dupStatus != 0 then return dupStatus
    let (audited, usedAxioms, messages) := IwapeleAxiomAudit.auditResults env roots #[]
    let label := ", ".intercalate (roots.toList.map toString)
    if messages.isEmpty then
      IO.println s!"axioms: audited {audited} declaration(s) in [{label}]; strictly within {IwapeleAxiomAudit.allowedAxioms} (0 custom axioms, 0 sorryAx)."
      IO.println s!"axioms-used: {(Lean.toJson usedAxioms).compress}"
      return 0
    IO.eprintln s!"axioms: {messages.size} declaration(s) in [{label}] violate axiom policy:"
    messages.forM IO.eprintln
    return 1
  catch e =>
    IO.eprintln s!"axioms: {e}"
    return 1
