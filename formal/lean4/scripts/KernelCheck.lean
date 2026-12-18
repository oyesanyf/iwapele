/-
Copyright 2026 Google LLC
Adapted from RFCHunt for IwapeleFormal.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0
-/

import Lean

/-!
# `KernelCheck.lean`: kernel-level hygiene audit for `IwapeleFormal`

Inspects compiled `.olean` module data in the Lean kernel to reject:
- `import all`
- compiler overrides (`@[csimp]`, `@[extern]`, `@[implemented_by]`)
- `unsafe` declarations and `initialize` / `@[init]` hooks
- custom `axiom` declarations (when `--forbid-new-axioms` is passed)
-/

open Lean

private def iwapeleModules : Array Name := #[
  `Iwapele,
  `EsuRewardInvariants,
  `AbliterationInvariants,
  `IjebuGovernanceInvariants,
  `MerkleLedgerInvariants,
  `SandboxParityInvariants,
  `EvaluationStatsInvariants,
  `RecursiveDefenseInvariants
]

private def isLocalMultiCtorInd (env : Environment) (modIdx : ModuleIdx) (ind : Name) : Bool :=
  env.getModuleIdxFor? ind == some modIdx &&
    match env.checked.get.find? ind with
    | some (.inductInfo iv) => iv.ctors.length >= 2
    | _ => false

private def isCompilerCtorIdxImpl (env : Environment) (modIdx : ModuleIdx) : Name → Bool
  | .str (.str ind "ctorIdx") "_impl" => isLocalMultiCtorInd env modIdx ind
  | _ => false

private def isCompilerCtorIdx (env : Environment) (modIdx : ModuleIdx) (n target : Name) : Bool :=
  match n with
  | .str ind "ctorIdx" => target == .str n "_impl" && isLocalMultiCtorInd env modIdx ind
  | _ => false

private unsafe def checkModule (mod : Name) (forbidAxioms : Bool) : IO (Array String) := do
  let mut issues : Array String := #[]
  let note (msg : String) : String := s!"{mod}: {msg}"
  let privEnv := (← importModules #[{ module := mod, importAll := true }] {}).setExporting false
  let some modIdx := privEnv.getModuleIdx? mod
    | return #[s!"{mod}: module not found in environment"]
  let modData := privEnv.header.moduleData[modIdx.toNat]!
  if modData.imports.any (·.importAll) then
    issues := issues.push (note "`import all` is forbidden")
  if !(Compiler.CSimp.ext.ext.getModuleEntries privEnv modIdx).isEmpty then
    issues := issues.push (note "@[csimp] is forbidden")
  for name in modData.constNames do
    if let some ci := privEnv.checked.get.find? name then
      if ci.isUnsafe && !isCompilerCtorIdxImpl privEnv modIdx name then
        issues := issues.push (note s!"{name}: unsafe declaration")
      if forbidAxioms then
        if ci matches .axiomInfo _ then
          issues := issues.push (note s!"{name}: custom axiom is forbidden")
    if isExtern privEnv name then
      issues := issues.push (note s!"{name}: @[extern] is forbidden")
    if let some impl := Compiler.getImplementedBy? privEnv name then
      if !isCompilerCtorIdx privEnv modIdx name impl then
        issues := issues.push (note s!"{name}: @[implemented_by] is forbidden")
    if hasInitAttr privEnv name || isIOUnitInitFn privEnv name
        || (getInitFnNameFor? privEnv name).isSome then
      issues := issues.push (note s!"{name}: initialize/@[init] is forbidden")
  return issues

private partial def parseArgs (args : List String) (forbid : Bool) (mods : Array Name) :
    Except String (Bool × Array Name) :=
  match args with
  | [] => .ok (forbid, mods)
  | "--forbid-new-axioms" :: rest => parseArgs rest true mods
  | "--module" :: m :: rest => parseArgs rest forbid (mods.push m.toName)
  | flag :: _ => .error s!"kernel-check: invalid or incomplete argument `{flag}`"

unsafe def main (args : List String) : IO UInt32 := do
  let (forbid, parsedMods) ← match parseArgs args true #[] with
    | .ok v => pure v
    | .error msg => IO.eprintln msg; return 2
  let targets := if parsedMods.isEmpty then iwapeleModules else parsedMods
  initSearchPath (← findSysroot)
  let mut failed := false
  for mod in targets do
    for msg in ← checkModule mod forbid do
      IO.eprintln msg
      failed := true
  unless failed do
    IO.println s!"kernel-check: verified {targets.size} module(s) with zero hygiene/override/axiom violations."
  return if failed then 1 else 0
