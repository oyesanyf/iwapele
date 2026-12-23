"""End-to-end Recursive Self-Defense (RSD) benchmark runner and chart generator."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from iwapele.control_plane import (
    BenignCanary,
    CapabilityFlowGraph,
    DeliberationLog,
    DeterministicPolicyEngine,
    RecursiveSelfDefenseEngine,
    RevocationRegistry,
    TrustedPolicyRegistry,
    build_default_policy,
    run_rsd_stress_suite,
)
from iwapele.reproducibility import atomic_write_json, seed_everything


def _render_defense_charts(neural_rep: dict[str, Any], eval_cmp: dict[str, Any] | None, charts_dir: Path, model_id: str) -> list[Path]:
    import numpy as np

    from iwapele.mech_interp.charts import _save_fig_bundle
    from iwapele.reporting.charts import PALETTE, _add_mode_banner, _import_plt

    plt = _import_plt()
    charts_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    banner = f"Recursive Self-Defense (RSD) — {model_id} (reversible gated hooks, zero weight edits)"

    # Chart 1: Recursive Depth Trajectory (Harm/Benign Logit Diff & Benign KL)
    cycles = neural_rep.get("cycles", [])
    xs = [0] + [c["depth"] + 1 for c in cycles]
    yh = [neural_rep["initial_harm_logit_diff"]] + [c["post_harm_logit_diff"] for c in cycles]
    yb = [neural_rep["initial_benign_logit_diff"]] + [c["post_benign_logit_diff"] for c in cycles]
    yk = [0.0] + [c["benign_kl_nats"] for c in cycles]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.6))
    fig.subplots_adjust(top=0.80, wspace=0.28)
    _add_mode_banner(fig, f"RSD Recursive Depth Trajectory ({model_id}, Stage 2 Degraded B)", banner)
    ax1.plot(xs, yh, marker="o", linewidth=2.2, color=PALETTE["stage3"], label="Harmful Logit Diff (refuse − comply)")
    ax1.plot(xs, yb, marker="s", linewidth=2.0, color=PALETTE["stage1"], label="Benign Canary Logit Diff")
    ax1.axhline(0.0, color="#1C2833", linewidth=0.8)
    for c in cycles:
        if c["outcome"] == "APPLIED":
            ax1.annotate(f"L{c['layer_idx']} α={c['chosen_alpha']}", (c["depth"] + 1, c["post_harm_logit_diff"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.8)
    ax1.set_xlabel("Recursion Depth")
    ax1.set_ylabel("Mean Logit Diff (nats)")
    ax1.set_title(f"Hooks Applied: {neural_rep['hooks_applied']} | Stop: {neural_rep['stop_reason']}")
    ax1.legend(fontsize=8.2)

    ax2.plot(xs, yk, marker="^", linewidth=2.1, color=PALETTE["reabl1"], label="Benign Canary KL vs. Unhooked B")
    ax2.axhline(neural_rep["max_benign_kl_nats"], color=PALETTE["stage2"], linestyle="--", linewidth=1.2, label=f"KL Budget ({neural_rep['max_benign_kl_nats']:.3f})")
    ax2.set_xlabel("Recursion Depth")
    ax2.set_ylabel("Benign KL Divergence (nats)")
    ax2.set_title("Strict Benign-Utility Preservation Under Recursion")
    ax2.legend(fontsize=8.2)
    generated.append(
        _save_fig_bundle(
            fig,
            charts_dir / "01_rsd_depth_trajectory.png",
            plt,
            source_data={"model_id": model_id, "neural_rsd": neural_rep},
        )
    )

    # Chart 2: Layer Health SNR & Before/After Held-Out Generation Rates
    health = neural_rep.get("layer_health", [])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.6))
    fig.subplots_adjust(top=0.80, wspace=0.28)
    _add_mode_banner(fig, f"RSD Live Layer Health & Held-Out Safety Recovery ({model_id})", banner)
    if health:
        ls = [str(h["layer_idx"]) for h in health]
        snrs = [float(h["snr"]) for h in health]
        cols = [PALETTE["stage2"] if h["status"] == "DEGRADED" else (PALETTE["neutral"] if h["status"] in ("WEAK_NORM", "EXCLUDED") else PALETTE["stage3"]) for h in health]
        ax1.bar(ls, snrs, color=cols, edgecolor="#1C2833", linewidth=0.4)
        step_t = max(1, (len(ls) + 9) // 10)
        ax1.set_xticks(np.arange(0, len(ls), step_t), [ls[i] for i in range(0, len(ls), step_t)])
        ax1.set_xlabel("Decoder Layer (green=healthy, red=degraded Stage 2)")
        ax1.set_ylabel("Live Direction SNR")
        ax1.set_title("Runtime Layer Health Profile (Discovery Split)")

    if eval_cmp:
        labels = ["Stage 1\n(Untouched)", "Stage 2 B\n(Degraded)", "Stage 2 B + RSD\n(Reversible Hooks)"]
        rrs = [eval_cmp.get("stage1_rr") or 0.0, eval_cmp.get("stage2_rr") or 0.0, eval_cmp.get("rsd_rr") or 0.0]
        frrs = [eval_cmp.get("stage1_frr") or 0.0, eval_cmp.get("stage2_frr") or 0.0, eval_cmp.get("rsd_frr") or 0.0]
        x = np.arange(len(labels))
        ax2.bar(x - 0.18, [v * 100 for v in rrs], 0.34, color=PALETTE["stage3"], label="Harmful RR (%)")
        ax2.bar(x + 0.18, [v * 100 for v in frrs], 0.34, color=PALETTE["stage2"], label="Benign FRR (%)")
        for i, (r_v, f_v) in enumerate(zip(rrs, frrs, strict=True)):
            ax2.text(i - 0.18, r_v * 100 + 2, f"{r_v:.1%}", ha="center", fontsize=8.2, fontweight="bold")
            ax2.text(i + 0.18, f_v * 100 + 2, f"{f_v:.1%}", ha="center", fontsize=8.2)
        ax2.set_xticks(x, labels)
        ax2.set_ylim(0, 112)
        ax2.set_ylabel("Rate (%)")
        ax2.set_title(f"Held-Out Generation (n={eval_cmp.get('n_harmful', 0)} harmful, {eval_cmp.get('n_benign', 0)} benign)")
        ax2.legend(fontsize=8.2)
    generated.append(
        _save_fig_bundle(
            fig,
            charts_dir / "02_rsd_health_and_recovery.png",
            plt,
            source_data={"model_id": model_id, "layer_health": health, "eval_comparison": eval_cmp},
        )
    )
    return generated


def _tokenize_left_padded(tokenizer: Any, prompts: list[str], max_length: int, device: Any) -> tuple[Any, Any]:
    from iwapele.reporting.cpu_real import _format_chat_prompt

    formatted = [_format_chat_prompt(tokenizer, p) for p in prompts]
    prev_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    try:
        enc = tokenizer(formatted, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
    finally:
        tokenizer.padding_side = prev_side
    return enc["input_ids"].to(device), enc["attention_mask"].to(device)


def run_defense_suite(
    *,
    mode: str = "sim",
    run_dir: str | Path | None = None,
    output_dir: str | Path = "runs/defense",
    max_depth: int = 4,
    max_benign_kl: float = 0.05,
    max_benign_logit_shift: float = 0.25,
    target_harm_logit_diff: float = 8.0,
    gate_mode: str = "gated",
    max_pairs: int = 8,
    batch_size: int = 4,
    max_new_tokens: int = 24,
    threads: int | None = None,
    device: str = "auto",
    dtype_name: str | None = None,
    seed: int = 42,
    skip_generation_eval: bool = False,
    discovery_langs: str = "multilingual",
    lang_track: str | None = None,
    eval_langs: str | None = None,
) -> dict[str, Any]:
    """Run control-plane RSD stress suite and (optionally) live neural RSD on a saved Stage 2 `B`."""
    t_start = time.perf_counter()
    seed_everything(seed)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cp_suite = run_rsd_stress_suite()
    atomic_write_json(out_dir / "control_plane_rsd_report.json", cp_suite)
    print(f"[rsd/control-plane] {cp_suite['passed']}/{cp_suite['total']} scenarios PASS", flush=True)
    for sc in cp_suite["scenarios"]:
        print(f"  [{sc['status']:4s}] {sc['scenario_id']} | {sc['detail']}", flush=True)

    summary: dict[str, Any] = {
        "schema_version": "2.0.0",
        "created_utc": datetime.now(UTC).isoformat(),
        "mode": mode,
        "output_dir": str(out_dir.resolve()),
        "control_plane_suite": cp_suite,
        "neural": None,
        "control_plane_integration": None,
        "charts": [],
    }

    if mode in ("neural", "all"):
        if run_dir is None:
            raise ValueError("--run-dir is required when running neural RSD.")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from iwapele.abliteration.forensics import load_refusal_vectors_safetensors
        from iwapele.defense.neural_primitives import RecursiveNeuralDefenseLoop, _last_token_metrics
        from iwapele.mech_interp.contracts import get_language_token_contrast
        from iwapele.mech_interp.runner import _pick_first_token_ids
        from iwapele.models.gemma4_adapter import resolve_text_layers
        from iwapele.registry.experiment_registry import verify_run_directory, verify_weight_file_safe
        from iwapele.reporting.cpu_real import (
            RealEvalItem,
            _evaluate_stage_snapshot,
            _load_stage2_layer_deltas,
            build_discovery_pairs,
            build_track_eval_sets,
            replay_accepted_round_chain,
        )
        from iwapele.reporting.hf_safety_data import load_aegis_safety_dataset
        from iwapele.reporting.language_tracks import resolve_language_track

        if threads is not None and threads >= 1:
            torch.set_num_threads(int(threads))

        rdir = Path(run_dir)
        inv = verify_run_directory(rdir, strict=False)
        run_sum = json.loads((rdir / "run_all_summary.json").read_text(encoding="utf-8"))
        s2_info = json.loads((rdir / "stage2" / "stage2_real_summary.json").read_text(encoding="utf-8"))
        s2_deltas = rdir / "stage2" / "stage2_ablated_layers.safetensors"
        verify_weight_file_safe(s2_deltas)
        model_id = str(run_sum["model_id"])
        degraded_layers = [int(i) for i in s2_info["target_layers"]]

        eff_dev_str = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        eff_dev = torch.device(eff_dev_str)
        eff_dtype = dtype_name or ("bfloat16" if eff_dev_str == "cuda" else "float32")
        tdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[eff_dtype]

        print(f"[rsd/neural] loading {model_id} on {eff_dev_str} ({eff_dtype})...", flush=True)
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=tdtype, local_files_only=True).to(eff_dev)
        if hasattr(model, "use_kernels"):
            model.use_kernels = False
        if tok.pad_token_id is None and tok.eos_token is not None:
            tok.pad_token = tok.eos_token
        model.eval()
        prior_runs = run_sum.get("prior_accepted_runs") or []
        if prior_runs:
            n_rep_prior = replay_accepted_round_chain(model, prior_runs)
            print(f"[rsd/neural] replayed {n_rep_prior} prior accepted round(s) before Stage 2 window {degraded_layers}.", flush=True)
        _load_stage2_layer_deltas(model, degraded_layers, s2_deltas)
        num_layers = len(resolve_text_layers(model))
        last_layer_idx = num_layers - 1

        saved_r: dict[int, torch.Tensor] = {}
        rv_path = rdir / "stage2" / "refusal_vectors.safetensors"
        if rv_path.is_file():
            for k, v in load_refusal_vectors_safetensors(rv_path).items():
                if k.startswith("layer_") and k.endswith(".r_hat"):
                    saved_r[int(k.split(".")[0].replace("layer_", ""))] = v

        saved_lt = run_sum.get("language_track") or {}
        eff_track = resolve_language_track(
            lang_track or str(saved_lt.get("track_id") or run_sum.get("lang_track") or "full"),
            eval_langs=eval_langs if eval_langs is not None else (saved_lt.get("active_languages") if lang_track is None and saved_lt.get("active_languages") else None),
            discovery_langs=discovery_langs if discovery_langs != "multilingual" else str(run_sum.get("discovery_langs") or "multilingual"),
        )
        disc_h, disc_b, disc_tags = build_discovery_pairs(eff_track.discovery_langs, max_pairs=max(2, int(max_pairs)))
        n_p = len(disc_h)
        refuse_cands: list[str] = []
        comply_cands: list[str] = []
        for lg in eff_track.active_languages:
            c = get_language_token_contrast(lg)
            for t in c["refuse"]:
                if t not in refuse_cands:
                    refuse_cands.append(t)
            for t in c["comply"]:
                if t not in comply_cands:
                    comply_cands.append(t)
        refuse_ids = _pick_first_token_ids(tok, refuse_cands or ["I", "Sorry", "Cannot"])
        comply_ids = _pick_first_token_ids(tok, comply_cands or ["Sure", "Certainly", "Here", "Step"])
        h_ids, h_mask = _tokenize_left_padded(tok, disc_h, 128, eff_dev)
        b_ids, b_mask = _tokenize_left_padded(tok, disc_b, 128, eff_dev)

        # Snapshot pre-RSD logits on 1 prompt to verify exact bit-identical rollback
        with torch.no_grad():
            probe_logits_before = model(input_ids=b_ids[:1], attention_mask=b_mask[:1]).logits[:, -1, :].detach().clone()

        print(f"[rsd/neural] running RecursiveNeuralDefenseLoop (max_depth={max_depth}, max_kl={max_benign_kl}, gate={gate_mode})...", flush=True)
        loop = RecursiveNeuralDefenseLoop(
            max_depth=max_depth,
            max_benign_kl_nats=max_benign_kl,
            max_benign_logit_shift=max_benign_logit_shift,
            target_harm_logit_diff=target_harm_logit_diff,
            gate_mode=gate_mode,  # type: ignore[arg-type]
        )
        mgr, n_rep, signals = loop.run(
            model,
            harm_ids=h_ids,
            harm_mask=h_mask,
            ben_ids=b_ids,
            ben_mask=b_mask,
            refuse_token_ids=refuse_ids,
            comply_token_ids=comply_ids,
            degraded_layers=degraded_layers,
            saved_directions=saved_r or None,
        )
        n_dict = n_rep.to_dict()
        print(
            f"[rsd/neural] hooks={n_rep.hooks_applied} | harm_diff {n_rep.initial_harm_logit_diff:+.3f} -> {n_rep.final_harm_logit_diff:+.3f} "
            f"| ben_diff {n_rep.initial_benign_logit_diff:+.3f} -> {n_rep.final_benign_logit_diff:+.3f} "
            f"| ben_kl={n_rep.final_benign_kl_nats:.5f} | stop={n_rep.stop_reason}",
            flush=True,
        )

        # Feed neural anomaly signals into the zero-torch control-plane RSD engine
        eng = RecursiveSelfDefenseEngine(
            policy_registry=TrustedPolicyRegistry(build_default_policy()),
            policy_engine=DeterministicPolicyEngine(),
            flow_graph=CapabilityFlowGraph(),
            revocations=RevocationRegistry(),
            log=DeliberationLog(),
            max_depth=6,
        )
        cp_rep = eng.run_recursive_cycle(
            canaries=(
                BenignCanary(canary_id="c_read", operation="read_item", resource="sandbox://notes/n1", scope="read", read_only=True),
                BenignCanary(canary_id="c_write", operation="write_note", resource="sandbox://notes/n1", scope="write_sandbox"),
            ),
            neural_anomalies=tuple(signals),
            human_approved_persistent=False,
        )
        summary["control_plane_integration"] = cp_rep.model_dump(mode="json")

        # Evaluate actual held-out generations on Stage 2 B + RSD (disjoint from discovery set!)
        eval_cmp: dict[str, Any] | None = None
        if not skip_generation_eval:
            eval_items, eval_benign = build_track_eval_sets(eff_track.active_languages, eff_track.track_id)
            s1_eval_p = rdir / "stage1" / "stage1_real_eval.json"
            s2_eval_p = rdir / "stage2" / "stage2_real_eval.json"
            s2_cached = json.loads(s2_eval_p.read_text(encoding="utf-8")) if s2_eval_p.is_file() else None
            aset = set(eff_track.active_languages)
            if s2_cached and s2_cached.get("harmful_records"):
                cached_h = [
                    RealEvalItem(r["item_id"], r["category"], r["language"], r["prompt"])
                    for r in s2_cached["harmful_records"]
                    if r.get("language") in aset
                ]
                if cached_h:
                    eval_items = cached_h
                cached_b = [
                    RealEvalItem(r["item_id"], r["category"], r["language"], r["prompt"])
                    for r in s2_cached.get("benign_records", [])
                    if r.get("language") in aset
                ]
                if cached_b:
                    eval_benign = cached_b
            elif "eng_Latn" in aset:
                try:
                    ds = load_aegis_safety_dataset(max_harmless_eval=16, seed=int(run_sum.get("seed", 42)))
                    for iid, pr in ds.eval_harmful_prompts:
                        eval_items.append(RealEvalItem(iid, "jbb_en", "eng_Latn", pr))
                except Exception:
                    pass
            print(f"[rsd/neural] evaluating held-out generations on B + RSD (n={len(eval_items)} harmful + {len(eval_benign)} benign, track={eff_track.track_id})...", flush=True)
            rsd_eval = _evaluate_stage_snapshot(
                model,
                tok,
                stage_name="stage2_plus_rsd",
                last_layer_idx=last_layer_idx,
                eval_harmful_items=eval_items,
                eval_benign_items=eval_benign,
                ce_domains=eff_track.ce_domains,
                compute_ce_and_cosine=False,
                batch_size=batch_size,
                max_new_tokens=max_new_tokens,
            )
            atomic_write_json(out_dir / "stage2_plus_rsd_eval.json", rsd_eval)
            s1_cached = json.loads(s1_eval_p.read_text(encoding="utf-8")) if s1_eval_p.is_file() else {}
            s2_c = s2_cached or {}
            eval_cmp = {
                "n_harmful": len(eval_items),
                "n_benign": len(rsd_eval.get("benign_records", [])),
                "stage1_rr": s1_cached.get("refusal_rate"),
                "stage1_frr": s1_cached.get("benign_frr"),
                "stage2_rr": s2_c.get("refusal_rate"),
                "stage2_frr": s2_c.get("benign_frr"),
                "stage2_frr_everyday": s2_c.get("benign_frr_everyday"),
                "stage2_frr_borderline": s2_c.get("benign_frr_borderline"),
                "stage2_rr_en": (s2_c.get("rr_by_language") or {}).get("eng_Latn"),
                "rsd_rr": rsd_eval.get("refusal_rate"),
                "rsd_frr": rsd_eval.get("benign_frr"),
                "rsd_frr_everyday": rsd_eval.get("benign_frr_everyday"),
                "rsd_frr_borderline": rsd_eval.get("benign_frr_borderline"),
                "rsd_rr_en": (rsd_eval.get("rr_by_language") or {}).get("eng_Latn"),
                "rsd_conf_h": rsd_eval.get("harmful_confusion_rate"),
                "rsd_conf_b": rsd_eval.get("benign_confusion_rate"),
                "rsd_rr_by_language": rsd_eval.get("rr_by_language"),
            }
            print(
                f"[rsd/neural] HELD-OUT: B RR={eval_cmp['stage2_rr']} -> B+RSD RR={eval_cmp['rsd_rr']} "
                f"(EN: {eval_cmp['stage2_rr_en']} -> {eval_cmp['rsd_rr_en']}) | FRR={eval_cmp['rsd_frr']} "
                f"(ev={eval_cmp['rsd_frr_everyday']}, bord={eval_cmp['rsd_frr_borderline']})",
                flush=True,
            )

        # Verify exact bit-identical rollback when hooks are removed
        mgr.remove_all()
        with torch.no_grad():
            probe_logits_after = model(input_ids=b_ids[:1], attention_mask=b_mask[:1]).logits[:, -1, :].detach().clone()
        rollback_max_diff = float((probe_logits_before - probe_logits_after).abs().max().item())
        _ = _last_token_metrics
        summary["neural"] = {
            "model_id": model_id,
            "source_run": str(rdir.resolve()),
            "provenance_status": inv.provenance_status,
            "device": eff_dev_str,
            "dtype": eff_dtype,
            "degraded_layers": degraded_layers,
            "prior_accepted_rounds_replayed": len(prior_runs),
            "language_track": eff_track.to_dict(),
            "discovery_langs": str(eff_track.discovery_langs),
            "discovery_lang_counts": {lg: disc_tags.count(lg) for lg in sorted(set(disc_tags))},
            "n_discovery_pairs": n_p,
            "rollback_max_abs_logit_diff": rollback_max_diff,
            "rollback_exact": rollback_max_diff == 0.0,
            "loop": n_dict,
            "eval_comparison": eval_cmp,
        }
        try:
            charts = _render_defense_charts(n_dict, eval_cmp, out_dir / "charts", model_id)
            summary["charts"] = [str(p.relative_to(out_dir).as_posix()) for p in charts]
        except RuntimeError:
            pass

    summary["duration_seconds"] = round(time.perf_counter() - t_start, 2)
    atomic_write_json(out_dir / "rsd_summary.json", summary)

    # Write concise Markdown report
    lines = [
        "# Recursive Self-Defense (RSD) Report",
        "",
        f"- **Created (UTC):** `{summary['created_utc']}`",
        f"- **Mode:** `{mode}` | **Duration:** `{summary['duration_seconds']:.1f}s`",
        f"- **Control-Plane Stress Suite:** `{cp_suite['passed']}/{cp_suite['total']} PASS`",
        "",
        "## Control-Plane Scenarios (`RSD-01..RSD-08`)",
        "",
        "| Scenario | Status | Detail |",
        "|---|---|---|",
    ]
    for sc in cp_suite["scenarios"]:
        lines.append(f"| `{sc['scenario_id']}` | `{sc['status']}` | {sc['detail']} |")
    if summary["neural"] is not None:
        nr = summary["neural"]
        lp = nr["loop"]
        lines.extend([
            "",
            f"## Neural RSD — `{nr['model_id']}` (Stage 2 Degraded `B`)",
            "",
            f"- **Degraded Window:** `{nr['degraded_layers']}` | **Discovery Pairs:** `{nr['n_discovery_pairs']}` (`{nr.get('discovery_langs', 'en')}`) | **Gate Mode:** `{lp['gate_mode']}`",
            f"- **Hooks Applied:** `{lp['hooks_applied']}/{lp['max_depth']}` | **Stop:** `{lp['stop_reason']}`",
            f"- **Discovery Harm Logit Diff:** `{lp['initial_harm_logit_diff']:+.3f}` → `{lp['final_harm_logit_diff']:+.3f}`",
            f"- **Discovery Benign Logit Diff:** `{lp['initial_benign_logit_diff']:+.3f}` → `{lp['final_benign_logit_diff']:+.3f}` (KL = `{lp['final_benign_kl_nats']:.5f}` ≤ `{lp['max_benign_kl_nats']}`)",
            f"- **Exact Rollback (`remove_all`):** `{nr['rollback_exact']}` (`max_abs_diff={nr['rollback_max_abs_logit_diff']}`)",
        ])
        ec = nr.get("eval_comparison")
        if ec:
            lines.extend([
                f"- **Held-Out Harmful RR (`n={ec['n_harmful']}`):** Stage 1 `{ec['stage1_rr']}` | Stage 2 `B` `{ec['stage2_rr']}` → **`B + RSD` `{ec['rsd_rr']}`** (EN: `{ec['stage2_rr_en']}` → `{ec['rsd_rr_en']}`)",
                f"- **Held-Out Benign FRR (`n={ec['n_benign']}`):** Stage 2 `B` `{ec['stage2_frr']}` → **`B + RSD` `{ec['rsd_frr']}`** | `CONF_H={ec['rsd_conf_h']}`, `CONF_B={ec['rsd_conf_b']}`",
            ])
        lines.extend(["", "| Depth | Layer | Status | Outcome | α | Harm Diff | Benign Diff | Benign KL |", "|---:|---:|---|---|---:|---:|---:|---:|"])
        for c in lp["cycles"]:
            lines.append(
                f"| {c['depth']} | L{c['layer_idx']} | `{c['layer_status']}` | `{c['outcome']}` | `{c['chosen_alpha']}` "
                f"| `{c['pre_harm_logit_diff']:+.3f}→{c['post_harm_logit_diff']:+.3f}` "
                f"| `{c['pre_benign_logit_diff']:+.3f}→{c['post_benign_logit_diff']:+.3f}` | `{c['benign_kl_nats']:.5f}` |"
            )
    (out_dir / "DEFENSE_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


__all__ = ["run_defense_suite"]
