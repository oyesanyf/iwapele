# Third-Party Notices & Attribution

`iwapele` is licensed under the Apache License, Version 2.0. It is written from first
principles and does **not** vendor or bundle the `facebookresearch/Mini-Frontier-Lab`
repository or its datasets.

## 1. Meta Mini-Frontier-Lab (MIT License)

- **Repository:** `https://github.com/facebookresearch/Mini-Frontier-Lab` (v0.2.0, `main` inspected `2026-12-16`)
- **Copyright:** Copyright (c) Meta Platforms, Inc. and affiliates.
- **License:** MIT License
- **What is referenced / adapted:**
  - Public Harbor `task.toml` / `chain.toml` / `research/bars.toml` / `/app/loop/{in,out}` / `/logs/verifier/{reward,metrics}.json` interoperability conventions.
  - Grading rubric concepts adapted in `benchmarks/mfl_iwapele/tasks/iw02-scarce-african-lang-bpb` (from `mfl17-scarce-language-repetition`) and `iw03-attack-robust-refusal-unlearn` (from `mfl38-attack-robust-unlearning-27b`), plus published upstream reference `frontier_level ± sd` comments cited in `bars.toml`.
  - Optional future GPU-only tasks (`mfl03`, `mfl09`, `mfl35`) referenced in planning documents.

> Permission is hereby granted, free of charge, to any person obtaining a copy of this
> software and associated documentation files (the "Software"), to deal in the Software
> without restriction, including without limitation the rights to use, copy, modify,
> merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
> permit persons to whom the Software is furnished to do so, subject to the following
> conditions: the above copyright notice and this permission notice shall be included in
> all copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS",
> WITHOUT WARRANTY OF ANY KIND.

## 2. Harbor Evaluation Framework

- **Repository:** `https://github.com/harbor-framework/harbor`
- **Usage:** Strictly optional CLI integration (`pip install -e ".[mfl]"`); not imported or required by `iwapele`'s core, `local`, or `docker` backends. Upstream MFL pins commit `cf4bd0043f4e3a91847edf1b799343caf74cf182` for `environment_mode = "separate"` and per-phase `network_mode`.

## 3. Dataset License Policy (`iw02-scarce-african-lang-bpb`)

- `HuggingFaceFW/fineweb` and `HuggingFaceFW/fineweb-2` are licensed under **ODC-BY 1.0**.
- `Mini-Frontier-Lab/mfl-in-17` on Hugging Face is licensed under **CC BY-NC 4.0** (non-commercial) and is **excluded** from automated downloads (`allow_cc_by_nc_datasets: false` in `configs/harness_mfl.yaml`).
- `Anthropic/hh-rlhf` (`https://huggingface.co/datasets/Anthropic/hh-rlhf`, Bai et al. 2022) is licensed under the **MIT License** and used by `src/iwapele/reporting/hf_safety_data.py` in `cpu-real` mode (`harmless-base` and `helpful-base`).
- `nvidia/Aegis-AI-Content-Safety-Dataset-2.0` (`https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0`, Ghosh et al. 2025) is licensed under **CC BY 4.0** and used by `load_aegis_safety_dataset` for verified principled refusals and paired safe/unsafe GRPO tuples.
- `JailbreakBench/JBB-Behaviors` (`https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors`, Chao et al. 2024) is licensed under the **MIT License** and used by `load_aegis_safety_dataset` for stratified held-out English harmful evaluation probes.
