"""Registry of replicable OpenInterpretability experiments.

Each entry describes ONE experiment that `oilab replicate <key>` can run end-to-end:
where the notebook lives, what hardware it needs, where it writes its results JSON on the
remote VM, and a set of LOOSE expected checks used to print a PASS / DIVERGENT verdict.

Divergence is a finding, not a failure — report it (open an issue with your JSON).
"""

REGISTRY = {
    # ------------------------------------------------------------------ CPU, free, ~1 min
    "tool-entropy": {
        "title": "Tool-Entropy Collapse (paper #1) — final-window entropy separates WANDERING",
        "doi": "10.5281/zenodo.20368600",
        "kind": "local",                       # runs on YOUR machine, no GPU, no Colab
        "data": ("caiovicentino1/swebench-phase6-verdict-circuit", "features_n99.csv"),
        "est": "~1 min, CPU, free",
        "checks": [
            # (description, metric-key, expected, abs-tolerance)
            ("AUROC wandering-vs-success (neg tool_entropy_last10)", "auroc_w_vs_s", 0.887, 0.04),
            ("AUROC stuck(W+L)-vs-success", "auroc_stuck_vs_s", 0.856, 0.04),
            ("recall@5%FP wandering-vs-success", "recall5_w_vs_s", 0.55, 0.15),
        ],
        "notes": "Pure recompute from the public labeled features of the N=99 SWE-bench Pro "
                 "trajectories. This is the arc's probe-free detector. It is a LATE/forensic "
                 "signal — early detection was tested 6 ways and is an open problem (see SKILL.md).",
    },
    # ------------------------------------------------------------------ GPU, the headline positive
    "lever-is-late": {
        "title": "The Lever Is Late (paper #6) — generation-confirmed late-block termination lever",
        "doi": "10.5281/zenodo.20534219",
        "kind": "colab",
        "gpu": "A100",
        "repo": "https://github.com/OpenInterpretability/openinterp-swebench-harness",
        "notebook": "notebooks/nb_breakthrough_confirm.ipynb",
        "remote_results": "/content/confirm_out/confirm_results.json",
        "est": "~60-90 min on A100 (Qwen3.6-27B load + 400+ guided generations); Colab Pro units",
        "checks": [
            ("baseline (no-patch) finish-rate is ~0", "generation_finish_rate.baseline", 0.0, 0.10),
            ("task-matched per-pair donor flips real finish (>=0.25)", "generation_finish_rate.perpair_L59", 0.42, 0.20),
            ("LOCKED-donor control stays ~0", "generation_finish_rate.lock_L59", 0.0, 0.15),
        ],
        "notes": "Headline: patching the late action-commitment block (L51-63) with a task-matched "
                 "SUCCESS donor makes a stuck agent emit a REAL `finish` call (5/12, exact McNemar "
                 "p=0.031). Requires HF access to Qwen/Qwen3.6-27B and the public data bundle.",
    },
    # ------------------------------------------------------------------ GPU, pre-registered follow-up
    "commitment-lever": {
        "title": "Commitment-Lever generalization (pre-registered Tier-1 of the circuit-breaker program)",
        "doi": None,
        "kind": "colab",
        "gpu": "A100",
        "repo": "https://github.com/OpenInterpretability/openinterp-swebench-harness",
        "notebook": "notebooks/nb_commitment_lever.ipynb",
        "remote_results": "/content/commit_lever_out/commit_lever_results.json",
        "est": "~90-120 min on A100; Colab Pro units",
        "checks": [
            ("fidelity gate: baseP(edit) higher at edit-points than bash-points",
             "fidelity.edit_pts_baseP_edit>fidelity.bash_pts_baseP_edit", None, None),
        ],
        "notes": "Does the late lever generalize from `finish` to a SECOND committal action "
                 "(str_replace_editor vs bash)? Pre-registered (PREREG_commitment_lever.md). "
                 "You are replicating a live, pre-registered experiment — either outcome is a result.",
    },
}
