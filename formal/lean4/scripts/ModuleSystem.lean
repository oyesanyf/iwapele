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
# `module-system`: enforce that every `Iwapele` compiled `.olean` opts into `module`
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

@[noinline] private def getIsModule (modData : ModuleData) : BaseIO Bool :=
  return modData.isModule

def main (_args : List String) : IO UInt32 := do
  initSearchPath (← findSysroot)
  let mut bad : Array Name := #[]
  let mut checked := 0
  for m in iwapeleModules do
    let oleanPath ← findOLean m
    if !(← oleanPath.pathExists) then
      IO.eprintln s!"module-system: missing compiled .olean for {m} (run `lake build` first)"
      bad := bad.push m
      continue
    let (data, region) ← readModuleData oleanPath
    let ok ← getIsModule data
    unsafe region.free
    checked := checked + 1
    unless ok do
      bad := bad.push m
  if bad.isEmpty then
    IO.println s!"module-system: all {checked} compiled module(s) opt into the Lean 4 `module` system."
    return 0
  IO.eprintln s!"module-system: {bad.size} module(s) failed `isModule = true`:"
  for m in bad do IO.eprintln s!"  {m}"
  return 1
