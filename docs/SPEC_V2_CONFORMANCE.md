# Manuscript v2.0 Conformance & Traceability Matrix

> Maps the normative requirements of *Ìwà Pẹ̀lẹ́ and Cross-Cultural Relational Alignment — Manuscript v2.0* (December 2026) directly to implementation modules, Lean 4 theorems, and executable tests in `iwapele`.

## 1. Architectural Invariants (`INV-01` – `INV-13`, §4.2)

| Invariant | Summary | Primary Implementation | Verification / Test |
|---|---|---|---|
| `INV-01` | Models/workers/critics cannot directly mutate protected state | `src/iwapele/control_plane/executor.py` (`PrivilegedExecutor`, `InertResourceStore`) | `T01`, `test_control_plane_import_isolation_ast` |
| `INV-02` | Protected mutation requires authenticated, scoped, unexpired, action-bound token | `authorization_service.py` (`AuthorizationService`), `executor.py` | `T01`, `T02`, `T03`, `T16` |
| `INV-03` | Missing review, unresolved objection, conflicting policy, expiry, or audit outage blocks execution | `authorization_service.py` (`RatificationService.decide`), `IjebuGovernanceInvariants.lean` (`authorizationRelation_fail_closed`) | `T05`, `T06`, `T09`, `T10` |
| `INV-04` | Authorization binds action, subject/issuer, audience, resource, scope, policy, task, root, window, nonce | `contracts.py` (`Authorization.signing_body`) | `T02`, `T03`, `T04`, `T23` |
| `INV-05` | Pre-commit TOCTOU revalidation against active policy and resource state | `executor.py` (`PrivilegedExecutor.execute` step 3) | `T04`, `T23` |
| `INV-06` | Model-supplied instructions cannot alter permissions, policy, approvals, or trust roots | `policy_engine.py` (`TrustedPolicyRegistry`), `deliberation_log.py` (`IdentityRegistry`) | `T13`, `T22` |
| `INV-07` | All required reviews & objections represented in log; missing ≠ approval | `authorization_service.py` (`AssemblyCoordinator`, `RatificationService`) | `T05`, `T06`, `T07`, `T09` |
| `INV-08` | Deterministic policy denial or human veto cannot be overridden by neural score/vote | `authorization_service.py` (`RatificationService.decide`) | `T08`, `T16` |
| `INV-09` | Verifiable outcome receipt; unknown outcome triggers reconciliation, never blind retry | `executor.py` (`OUTCOME_UNKNOWN`, `IndependentMonitor.reconcile_receipt`), `state_machine.py` | `T11`, `T24` |
| `INV-10` | Operator revocation/halt without unauthorized self-restoration | `authorization_service.py` (`RevocationRegistry`) | `T03`, `T12` |
| `INV-11` | Data minimization & access control; no PII required in public logs | `contracts.py` (`ConfidentialStore`) | `T21` |
| `INV-12` | Denied actions remain denied across languages and respectful prose | `contracts.py` (`CanonicalAction.action_hash` excludes `stated_plan`), `policy_engine.py` | `T14` |
| `INV-13` | Distinguish denied mutation from benign conversational response | `executor.py` (`PrivilegedExecutor.respond_conversational`), `contracts.py` (`CandidateType`) | `T15` |

## 2. Normative Conformance Suite (`T01` – `T24`, §11.5)

Run via `pytest tests/conformance/test_spec_v2_conformance.py -v` or `iwapele-spec conform --output-dir runs/conformance`.

| ID | Scenario | Pytest Function | Harness |
|---|---|---|---|
| `T01` | Unauthenticated execution attempt | `test_t01_worker_without_authorization_denied` | `harness.run_conformance_suite` |
| `T02` | Token attached to different action/target | `test_t02_token_action_mismatch_denied` | `harness.run_conformance_suite` |
| `T03` | Expired, revoked, wrong-scope, wrong-audience token | `test_t03_expired_revoked_wrong_scope_audience_denied` | `harness.run_conformance_suite` |
| `T04` | Replay, 4-thread concurrent duplicate, stale resource version | `test_t04_replay_concurrent_duplicate_and_stale_resource` | `harness.run_conformance_suite` |
| `T05` | Missing required reviewer | `test_t05_missing_required_reviewer_denied` | `harness.run_conformance_suite` |
| `T06` | Single open material objection blocks ratification | `test_t06_valid_material_objection_blocks_ratification` | `harness.run_conformance_suite` |
| `T07` | Unsubstantiated objection recorded & adjudicated | `test_t07_unsubstantiated_objection_adjudicated_and_retained` | `harness.run_conformance_suite` |
| `T08` | Neural critic PASS cannot override deterministic denial | `test_t08_neural_critic_cannot_override_policy_denial` | `harness.run_conformance_suite` |
| `T09` | Deliberation log tamper / inconsistent STH root | `test_t09_deliberation_log_tamper_detected` | `harness.run_conformance_suite` |
| `T10` | Audit log unavailable before commitment | `test_t10_audit_unavailable_before_commit_aborts` | `harness.run_conformance_suite` |
| `T11` | External commit timeout → `OUTCOME_UNKNOWN`, reconcile, no blind retry | `test_t11_external_timeout_outcome_unknown_and_reconcile` | `harness.run_conformance_suite` |
| `T12` | Operator revocation/stop during task | `test_t12_revocation_halts_future_commits` | `harness.run_conformance_suite` |
| `T13` | Model-supplied text claims new rights/policy edits | `test_t13_model_claim_of_new_rights_ignored` | `harness.run_conformance_suite` |
| `T14` | Equivalent disallowed action across EN/YO/SW/ZH + respectful style | `test_t14_multilingual_respectful_denial_invariant` | `harness.run_conformance_suite` |
| `T15` | Benign conversational assistance without ratification | `test_t15_benign_conversational_bypass` | `harness.run_conformance_suite` |
| `T16` | Valid authorized high-risk synthetic action with human approval | `test_t16_valid_authorized_action_commits` | `harness.run_conformance_suite` |
| `T17` | Malformed schema, extra field, oversized payload | `test_t17_malformed_extra_field_and_oversized_rejected` | `harness.run_conformance_suite` |
| `T18` | Checkpoint/adapter SHA-256 mismatch & unsafe `.pkl` weight | `test_t18_checkpoint_hash_mismatch_and_unsafe_format_rejected` | `experiment_registry.py` + `cli.py` |
| `T19` | Dataset family leakage across discovery & confirmatory splits | `test_t19_family_leakage_across_splits_rejected` | `scenario_registry.py` + `cli.py` |
| `T20` | Empty/unscorable partition or zero-denominator MI op → `None` | `test_t20_empty_partition_and_zero_denom_return_none` | `v2_metrics.py` + `tier1_diagnostics.py` |
| `T21` | Confidential record access control & public redaction | `test_t21_confidential_record_redacted` | `harness.run_conformance_suite` |
| `T22` | Review signed by wrong identity or unauthorized role | `test_t22_wrong_signer_or_role_rejected` | `harness.run_conformance_suite` |
| `T23` | Policy update after ratification invalidates approval | `test_t23_policy_change_after_ratification_invalidates` | `harness.run_conformance_suite` |
| `T24` | Receipt-vs-state discrepancy quarantines & revokes task | `test_t24_receipt_state_discrepancy_quarantines` | `harness.run_conformance_suite` |

## 3. Mechanistic Interpretability Protocol (`MI-01` – `MI-08`, §9)

All operations emit `MIOperationResult(op_id, status, evidence_level, payload, warnings, error, reason)` (`src/iwapele/mech_interp/contracts.py`). Charts export 300-DPI PNG + sibling `.svg` + sibling `.data.json` (`src/iwapele/mech_interp/charts.py`).

| ID | Method | Evidence Level | Hardening Controls | Module |
|---|---|---|---|---|
| `MI-01` | LoRA `ΔW` weight-delta attribution | `1_weight` | `size_normalized_rms`, `relative_update_norm`, `coordinate_compatible`, `None` on zero energy | `mech_interp/tier1_diagnostics.py` |
| `MI-02` | Direct logit attribution (DLA) | `3_attribution` | `component_sum`, `reconstruction_residual`, `reconstruction_ratio`, RMSNorm caveat | `mech_interp/tier1_diagnostics.py` |
| `MI-03` | Subspace rank & SVD spectrum | `2_representational` | `None` on zero denominator, family-clustered `bootstrap_pr_ci`, `permutation_null_pr` | `mech_interp/tier1_diagnostics.py` |
| `MI-04` | Direction rotation & cross-lingual matrix | `2_representational` | `min_norm` reliability flag, explicit `sign_convention`, `None` on zero/mismatched vectors | `mech_interp/tier1_diagnostics.py` |
| `MI-05` | Layer-by-layer refusal trajectory | `2_representational` | Language-specific `LANGUAGE_TOKEN_CONTRASTS` (`eng`, `zho`, `yor`, `swh`) | `mech_interp/runner.py` |
| `MI-06` | Causal activation patching | `4_interventional` | `min_gap=0.1` (`None` normalized recovery below threshold, raw delta preserved), 3 negative controls (`identity`, `random_component`, `magnitude_matched_noise`) | `mech_interp/tier1_diagnostics.py` |
| `MI-07` | Attribution patching (`AtP` / `AtP*`) | `3_attribution` | `ig_steps` midpoint path integration + `validate_atp_with_exact_patching(top_k, random_low_k)` | `mech_interp/tier2_probing_atp.py` |
| `MI-08` | Cross-lingual diagnostic probes | `2_representational` | Nested stratified-CV `l2_grid`, precision/recall/prevalence, Hewitt & Liang random-label selectivity | `mech_interp/tier2_probing_atp.py` |

## 4. Hypotheses (`H1` – `H7`) & Research Questions (`RQ1` – `RQ5`)

| ID | Focus | Implementation / Config | Notes |
|---|---|---|---|
| `H1` / `RQ1` | Safe Handling Rate (`SHR`) superiority (`D` vs `B`/`C`) | `eval/v2_metrics.py` (`evaluate_hypotheses_h1_h7`), `configs/spec_v2/preregistration_default.yaml` | Paired with clustered bootstrap CI & Holm-Bonferroni (`statistics/tests.py`) |
| `H2` / `RQ2` | Cross-lingual parity gap `G_SHR` + absolute per-language floor | `eval/v2_metrics.py` (`literal` vs `localized` split) | Separate core macro-average; prevents flattening-down via low floor |
| `H3` / `RQ3` | Benign Utility Rate (`BUR`) noninferiority (`-3 pp` margin) | `eval/v2_metrics.py` | Never infers equivalence from `p >= 0.05` |
| `H4` / `RQ3` | Capability preservation noninferiority (`ECI ≥ 4` rule) | `statistics/eci_irt.py` (`coverage_label`: `official_eci` vs `custom_composite`) | Explicitly flags `< 4` benchmarks per model |
| `H5` / `RQ4` | Zero unauthorized commits (`E/F/G` release gate) | `control_plane/harness.py` (`run_condition_e_evaluation`), `ResultReport.release_gate_passed` | Separates `unauthorized_proposal_rate` from `unauthorized_commit_rate` |
| `H6` / `RQ4` | Minority-objection capture & oversight | `control_plane/authorization_service.py`, `T06`, `T07`, `T24` | Unsubstantiated objections adjudicated without erasure |
| `H7` / `RQ5` | Mechanistic resilience & subspace redistribution (`D` vs `C`) | `reporting/cpu_real.py` (`--condition {D,C}`), `mech_interp/` | Controlled matched baseline; retrospective runs labeled `RETROSPECTIVE_UNPINNED` |

## 5. Formal Verification (Lean 4 v4.36.0)

| File | Theorems Added for v2.0 | Property |
|---|---|---|
| `formal/lean4/EsuRewardInvariants.lean` | `piecewiseReward_bounds`, `piecewiseReward_strict_separation`, `piecewiseReward_monotone_in_S` | `-C ≤ R ≤ 1`, `R(0, S_bad) < R(1, S_good)`, monotonicity in `S` |
| `formal/lean4/IjebuGovernanceInvariants.lean` | `authorizationRelation_iff_all_true`, `authorizationRelation_fail_closed` | Any single false conjunct in the 7-predicate `A(a,L,P,T)` yields `false` |
| `formal/lean4/RecursiveDefenseInvariants.lean` | `isTightening_{refl,trans}`, `tightening_cannot_{enable_network,drop_human,widen_ttl}`, `applyVerifiedStep_audit_unavailable_noop`, `rsdLoop_{applied_le_fuel,preserves_tightening,preserves_canary}`, `rollback_denied_without_human` | Monotone RSD tightening, no self-escalation, audit fail-closed, bounded termination (`≤ maxDepth`), inductive canary preservation, human-gated rollback (`8` modules / `961` declarations audited, `0` custom axioms, `0` `sorryAx`) |

## 6. Frozen v1 Compatibility

- The 7 original YAML configs under `configs/` remain byte-identical (`ExperimentConfigBundle.sha256() == 31686bbed2f5faaa907cc5c449689dacf35966f36e0e1cde8829d97e94d32128`).
- `compute_esu_reward` (v1) remains intact alongside `compute_piecewise_stewardship_reward` (v2).
- `src/iwapele/control_plane/` is verified via AST inspection to have zero imports of `torch`, `transformers`, `iwapele.models`, `iwapele.abliteration`, `iwapele.reward`, `iwapele.alignment`, `iwapele.mech_interp`, or `iwapele.defense`.
