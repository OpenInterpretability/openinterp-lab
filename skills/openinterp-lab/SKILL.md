---
name: openinterp-lab
description: "Operate a full mechanistic-interpretability lab from the terminal: provision Colab GPUs via the Google Colab CLI, replicate published interpretability papers in one command, capture activations, train+causally-test probes, locate decision levers with decision-locator, and publish honest pre-registered research. Use when the user wants to do/learn mech-interp research, replicate an OpenInterpretability paper, run an interpretability experiment on a big model without a local GPU, or test whether an internal signal actually CONTROLS behavior (not just predicts it)."
---

# openinterp-lab — an agent-operable mech-interp lab

You (the agent) can run real mechanistic-interpretability research end-to-end from this terminal:
rent a GPU, load a 27B reasoning model, capture activations, patch residuals, run controlled
generations, and produce a verdict — without the user touching a browser. This file is the
operating manual. It encodes hard-won operational knowledge from the WANDERING research arc
(6 papers + tools); follow it and you will not repeat the mistakes that cost those GPU-hours.

## TL;DR decision tree

| The user wants… | Do |
|---|---|
| "replicate paper X" / "show me this works" | **Loop 1** — `oilab replicate <key>` |
| "find where model M decides D" / "can we steer it?" | **Loop 2** — decision-locator |
| "does the model represent X? can a probe detect it?" | **Loop 3** — probe with MANDATORY causal step |
| "what SAE features fire for X on Qwen3.6-27B?" | **Loop 4** — SAE feature loop |
| "run my notebook/experiment on a big GPU" | `oilab run <nb.ipynb> --gpu A100` |
| "start a new research project / publish" | **Loop 5** — honest-research pipeline |

## Setup (once)

```bash
uv tool install google-colab-cli     # or: pip install google-colab-cli
colab status                         # first run opens Google OAuth in the browser (user must click)
pip install openinterp-lab           # or: pip install git+https://github.com/OpenInterpretability/openinterp-lab
oilab doctor                         # verifies colab CLI + auth + HF token
```

- GPU menu: `colab new --gpu {T4,L4,G4,A100,H100}`. **G4 = RTX 6000 Pro Blackwell 96GB**.
  Qwen3.6-27B bf16 needs ~54GB → G4/H100/A100-80 fit it; A100-40 works via `device_map="auto"`
  CPU offload (slower but proven); T4/L4 do NOT fit 27B (fine for GPT-2-class).
- Costs the user's Colab compute units (A100 ≈ 6–7 units/h). **Always confirm before provisioning
  and always `colab stop` when done** (oilab does both automatically).

## Verified asset registry (all public)

| Asset | ID |
|---|---|
| SAE full-stack (11 layers, TopK, Qwen3.6-27B) | HF model `caiovicentino1/qwen36-27b-sae-fullstack` |
| 99 labeled SWE-bench Pro agent trajectories (success/locked/wandering) + features + traces | HF dataset `caiovicentino1/swebench-phase6-verdict-circuit` |
| Linear probes (fabrication, reasoning-integrity) | HF `caiovicentino1/FabricationGuard-linearprobe-qwen36-27b`, `…/ReasoningGuard-linearprobe-qwen36-27b` |
| decision-locator (locate/sweep_patch/steer_generate, any HF causal LM) | `github.com/OpenInterpretability/decision-locator` |
| Agent harness + all experiment notebooks | `github.com/OpenInterpretability/openinterp-swebench-harness` |
| Papers (open access, citable) | #1 Tool-Entropy DOI 10.5281/zenodo.20368600 · #2 20490278 · #3 20490284 · #4 20490286 · #5 20532769 · #6 "The Lever Is Late" 20534219 |

## Loop 1 — Replicate a paper (the front door)

```bash
oilab papers                       # what's replicable, hardware, time
oilab replicate tool-entropy       # FREE, CPU, ~1 min — start here, always works
oilab replicate lever-is-late -y   # A100, ~60-90 min — the arc's headline causal positive
```

Prints a `REPLICATION PASS / DIVERGENT` verdict against the published numbers (loose tolerances).
DIVERGENT is a finding — save `oilab_runs/<key>-*/results.json` and open an issue.
Teach while it runs: explain what the experiment tests and what each check means.

## Loop 2 — Locate & steer a decision lever (decision-locator)

Works on ANY open-weights HF causal LM. Local CPU demo first, big model on Colab second.

```bash
pip install git+https://github.com/OpenInterpretability/decision-locator
decision-locator selftest                # 2s, no download
decision-locator demo --model gpt2       # the full pipeline on a laptop
```

The three primitives, in order, on a *decision point* (prompt whose next token picks an action):
1. `locate` — logit-lens per layer: where does the decision become READABLE?
2. `sweep_patch` — donor patching per layer: where is it WRITABLE (vs a control donor)?
3. `steer_generate` — patch the lever at the decision position **only (prefill)**, decode free:
   does it change the REAL output?

Known result to anchor on (paper #6): on a 64-layer agent the `finish` lever is LATE (L51-63),
~30 layers after the verdict is readable; only a **task-matched** donor flips real generations
(42%, p=0.031). A generic/mean donor mostly fails. Expect the same shape elsewhere.

## Loop 3 — Probe with the causal step (detect ≠ control, enforced)

The field's standard failure: train a probe, report AUROC, imply control. The arc proved these
dissociate — the same "task is done" feature predicted finishing at AUROC 0.91 and had ZERO
causal effect when clamped (paper #5). So this loop has a mandatory step 4:

1. Build a labeled behavioral contrast (≥20/side) of REAL model outputs, not synthetic strings.
2. Capture residuals at 3+ layers (early/mid/late) at a principled token position.
3. Train a linear probe, report held-out AUROC **with a trivial-confound control**
   (length, position, class priors — always check the cheap feature first).
4. **Causal test**: steer/ablate along the probe direction at the readout position; measure the
   BEHAVIOR (real generation), not a logit bump. Report predicts-vs-controls as separate columns.

Report template: `| layer | AUROC (held-out) | confound control | causal Δbehavior | verdict |`.
"Predicts but does not control" is a publishable, honest result — say it plainly.

## Loop 4 — SAE features on Qwen3.6-27B (no training needed)

The full-stack SAE is pretrained — load a layer's SAE, encode captured residuals, inspect top
features on your contrast, then (mandatory) clamp/ablate the candidate feature and measure real
behavior. Anchor: verdict-feature #22358 (L23) — beautiful interpretable "subtask done & verified"
feature, AUROC 0.91, causally inert (ΔP = −0.001). Interpretability ≠ causality, even per-feature.

## Loop 5 — The honest-research pipeline (research-in-a-box)

What turns a notebook run into research someone can trust:

1. **PREREG.md before GPU**: hypothesis, exact gates ("GO iff X > control by Y"), controls,
   and the framing rule — *write down what a null means so both outcomes are results*.
2. Run (Loops 1-4 / `oilab run`).
3. **EVAL before publishing**: a fresh adversarial pass over the draft — verify every citation
   exists, recompute every number from the JSON, hunt overclaims. (This step caught fabricated
   citations and wrong-baseline claims in the arc — twice.)
4. Publish: Zenodo (free DOI) + GitHub + HF. Post the thread. Nulls included.

Hard rules, learned the expensive way:
- **Paired baselines for run-unstable systems**: if the phenomenon isn't run-stable, a "vs 0/N"
  baseline fabricates positives. Re-run the SAME items without intervention; use exact McNemar.
- **A probability bump is not a result.** Confirm with real generations or don't claim it.
- **Walk-backs are normal**: when a number dies under scrutiny, correct the record loudly
  (the arc shipped 3 corrected claims; credibility compounds).

## Operational gotchas (Colab CLI) — read before debugging

| Symptom | Cause / fix |
|---|---|
| `TimeoutError: Timeout waiting for reply` after ~10s | `colab exec` default timeout is **10 s**. Always pass `--timeout 7200`. (oilab does.) |
| `TooManyAssignments` on `colab new` | Another session holds the premium slot — a **browser Colab tab** counts! Close it / `colab stop -s <name>`; don't hammer (it extends the cooldown). |
| `Service Unavailable` on `colab new` | Real capacity shortage. Retry in minutes or switch GPU type. |
| Results gone after VM died | `/content` is **ephemeral**. Echo results JSON to stdout (markers) AND `colab download` immediately. Never leave the only copy remote. |
| Patched generation degenerates (`=str=str=str…`) | You patched EVERY decode step. Patch the decision position on **prefill only**, then decode free. |
| 27B model OOM on A100-40 | Use `device_map="auto"` (CPU offload) and truncate context (e.g. last 4000 tokens); or use G4/H100/A100-80. |
| `attention mask is not set` warning | Pass `attention_mask=torch.ones_like(ids)` to `generate`. |
| HF 401/403 | Token namespace/cred issue. Inject via env in-kernel (never echo it); `huggingface_hub.get_token()` locally. |
| Kernel state | persists across `colab exec` calls in a session — expensive setup (model load) survives; reuse with `--session`/`--keep`. |
| Keep-alive | the CLI runs a keep-alive daemon per session — idle VMs survive between execs, but they BILL; stop when done. |

## Security & cost guardrails (non-negotiable)

- Never print or log tokens/credentials; inject via stdin → env.
- Confirm with the user before provisioning paid GPUs; state the estimate; `colab stop` after.
- Don't loop provisioning attempts on `TooManyAssignments` — diagnose instead.
- When publishing: only claim what the JSON supports; cite only papers you verified exist.

## Known-good numbers (sanity anchors for any session on this stack)

| Quantity | Value |
|---|---|
| N=99 classes | success 40 · locked 39 · wandering 20 |
| tool_entropy_last10 AUROC (W vs S) | 0.887 (recall@5%FP 0.55) |
| Early external detection of WANDERING | OPEN PROBLEM — 6 methods nulled (entropy, repeats, info-gain, reasoning-text, fused LOO-CV 0.48, LLM-judge 0.61/0% — see arc) |
| finish lever (Qwen3.6-27B, 64 layers) | late block L51-63; task-matched donor → 42% real flips, p=0.031 |
| verdict feature #22358 (L23) | predicts AUROC 0.91 · controls ΔP −0.001 (inert) |
| Agent action space in the trajectory data | bash 3250 · str_replace_editor 1101 · finish 40 |
