# Handoff: Offline outer-loop optimizer for FPT Sovereign LLM Challenge

## Role and mission

You are the engineering agent implementing an **offline experiment framework**, not a replacement competition runner. Build a small, reproducible outer loop that searches valid `harness.json` configurations for a frozen base model, evaluates candidates using the supplied runner, analyzes execution traces, and exports one valid final harness. Preserve the official inference workflow and competition rules.

The motivating research question is: **given a failed trajectory, can evidence-driven analysis help decide whether to change prompt instructions or inference configuration?** Treat this as a hypothesis, not an established result. The design is inspired by GEPA-style reflection/Pareto selection, AlphaEvolve-style population and mutations, and Meta-Harness-style historical trace analysis. Do not claim faithful implementation or paper equivalence without verification. An optional future experiment may compare with an actual GEPA implementation; it is not a v1 prerequisite.

## Hard boundary: offline optimization vs submission

- The optimizer, Codex or any other proposer model, candidate population, logs, analysis, and extra datasets are **offline only**. No external API, secondary model, routing, or custom orchestration is used by the submitted model at evaluation time.
- The final artifact is one valid `harness.json`, one base model for all three tracks, and `REPORT.md`; `model.safetensors` is needed only if weights changed. V1 uses `weights: base` and does not train.
- Use only authorized data; never use leaked/private cases, other applicants' work, credentials, or confidential personal/employer data. Do not hard-code answers or task-specific hacks. Disclose external assistance, data, compute, and licenses in the report. External APIs, if explicitly enabled by the operator, transmit selected traces/data to their provider and may incur cost; never send sensitive or restricted material.
- Do not claim definitive organizer approval: this architecture appears compatible with the stated rules, subject to organizer interpretation. Flag ambiguities rather than bypassing controls.
- Do not modify `run.py`, `bench.py`, sandbox behavior, scoring, or model server to make candidates look better. Use `run.py practice` for the standard official-kit path. User-generated datasets require a clearly labeled local evaluation adapter that calls the unchanged official grading/protocol code where feasible; it is not an official private score.

## Verified constraints in this kit

Read the current files before implementation; they are authoritative if anything below has changed.

- `harness.json` has `base`, `weights`, and `code`, `math`, `agent` blocks. The entry path is configurable with `run.py --entry`; output directories must not already exist. `run.py check` validates an entry.
- `run.py:read_policy` validates system length <= 8,000 characters, review <= 2,000, no reserved `<|` marker, temperature 0–2, top_p > 0 and <= 1, loops according to base, samples 1–16 for code/math and exactly 1 for agent, and `reserve < 12288 // samples`; preserve exact types and all other validation rules.
- Each case has 12,288 generated tokens across samples and 40 replies per conversation; Python script time is shared across samples. Samples each get `12288 // samples`. Code selection uses the first candidate passing shown examples; math chooses the most common parsed integer; see `run.py:choose` for ties and fallback. Agent has one sample.
- `reserve` governs the final-answer transition; `turn_tokens` controls a reply, not the entire case. Inspect `Conversation.play` before inferring truncation or review behavior. Review has a token cost and does not see prior reasoning, only earlier reply/tool results as described by README.
- `bench.py` computes 35/30/35 weighted track pass rates. Agent passes only when recorded state equals the expected goal. Coding uses the official hidden tests for that practice case, not just shown examples. A result's status and reason must not be silently reinterpreted.
- `run.py practice` runs all 18 practice cases, with `--seed` changing generated practice data. The 18 cases arise from nine practice task families in two languages; additional data seeds do **not** produce new task families. The CLI does not expose a per-track/subset switch. Do not claim subset evaluation or independent held-out families without building and clearly labeling a separate adapter/dataset.
- `results.jsonl` contains per-case `number`, `track`, `lang`, `family`, `status`, `why`, `passed`, `tokens`, `turns`, `calls`, `seconds`, and `trace`. `run.json` records harness and case hashes, base and other run metadata; `summary.json` records track and language rates and aggregate score. Inspect actual trace shape before parsing; preserve raw logs. Questions, ground truth, exact finish reasons, per-review token usage and other fields must not be assumed present. Missing fields are unknown, not fabricated.
- `--seed` controls practice data generation; model sampling seeds are generated by the runner from case number, sample index and turn. Re-running an identical seed is not necessarily an independent sampling-seed experiment. Do not claim to vary model sampling seeds through a CLI option that does not exist. Same case number and data seed are useful pairing keys but do not guarantee identical random trajectories across differing prompts/configs.
- Official public run has a 60-minute global limit; weekly final has six parts, each limited to two hours. Local runtime depends on hardware, concurrency and server settings, so it is an indicator, not a verified official runtime.

## Deliverable and scope

Implement incrementally under `outer_loop/`; do not alter existing user files unless specifically necessary and explained. Prefer Python standard library and existing dependencies. Avoid adding Optuna or a mandatory model/API dependency in v1. The framework must run without an LLM proposer: support deterministic/manual candidate creation plus an optional file-based handoff interface for a human or Codex to produce structured proposals. Provider integrations, parallel distributed search, elaborate dashboards, fine-tuning, and paper-scale claims are out of scope initially.

### V1 capabilities

1. **Experiment manifest and candidate registry.** Record a unique candidate ID, immutable complete harness, canonical hash, parent(s), mutation type, hypothesis, changed fields, base revision, split, seed, timestamp, and runner/server environment. Never overwrite user artifacts. Reject duplicate IDs and identify identical harness hashes.
2. **Baseline and population.** Start from the provided starter `harness.json` unchanged. Allow explicit candidate seeds with distinct strategy hypotheses (direct, verify, Python-assisted, concise, etc.) but do not assume any is better. Model selection is an outer experimental dimension: each candidate still uses one base globally. Do not combine per-track winners from different bases.
3. **Valid genome.** Model `system` and `review` text and numeric/discrete fields (`python`, `think`, `temperature`, `top_p`, `turn_tokens`, `reserve`, `samples`, `loops`) per track. Support explicit semantic prompt blocks as offline metadata for mutation/crossover; serialize only legal JSON fields to the submitted harness. Baseline may have empty blocks. Validate via the official `run.py check`, not merely a reimplemented validator, and preserve starter defaults unless a candidate explicitly changes them.
4. **Evaluation.** Create isolated candidate entry directories, then run unchanged `python run.py practice --entry <entry> --seed <data_seed> --output <new_output_dir>` against an explicitly selected, already-running correct model server. Document that `run.py serve` must match candidate base/weights and how to restart it when base changes. Record command, exit status, environment and server identity; fail closed on mismatch when detectable. Capture stdout/stderr and all runner artifacts. A failed/partial or infrastructure-invalid run is not a completed score. Never overwrite an output directory. Sandbox runs by default; `--local-python` requires explicit opt-in and a warning that generated code runs unprotected.
5. **Analysis and reflection.** Parse documented metrics and retain raw traces. Support structured, evidence-linked failure hypotheses with candidate/case/trace references, observed facts, alternative explanations, targeted mutation, and uncalibrated confidence if supplied. Include categories such as invalid format, reasoning/calculation issue, tool misuse, suspected token exhaustion, review regression, missing/wrong agent writes, timeout and infrastructure failure. Only assign a cause when supported; otherwise mark unknown or suspected. Correctness comes from runner grading, not the proposer.
6. **Contrastive analysis.** Pair candidates on the same dataset seed, case number, family, language and case-set hash. Summarize pass/fail disagreements, token/time differences, and available trace evidence. Highlight that correlations are not causation; propose one-factor ablations. Preserve both improvements and regressions. Do not give a proposer validation/test per-case traces or answers.
7. **Candidate generation and selection.** Provide controlled local edit/add/delete/compress/reorder/crossover or global rewrite via structured proposals, and reproducible discrete/numeric configurations with a fixed RNG seed. Record the full diff and hypothesis. Implement a simple accuracy-first diversity archive with per-track/family/language slices, completion/invalid rates, token and runtime metrics; retain complementary candidates without implying they can be routed at inference. A Pareto archive or successive halving is optional only after baseline works. Guard against promoting candidates on tiny or incomparable samples; compare matched cases and explicitly label uncertainty.
8. **Final export.** Select one global base and one track configuration per track, assemble one harness, validate it with `run.py check`, and run an end-to-end final evaluation of that exact assembled artifact; independent track winners are not themselves evidence for the assembled configuration. Export reproducibility metadata and a report-ready summary including gains, losses, limitations, hashes and provenance. Do not automatically submit.

## Search, validation and test protocol

- Create a versioned split manifest with dataset provenance, stable case identities, families, language, generator/version and seed, and prohibit overlap at the intended generalization unit. Prefer holding out task families, not merely instances of the same family. The nine public families are few: practical family-level splits will be small and noisy. If additional authorized synthetic families are unavailable, call the test an instance-level internal check, not an independent generalization estimate.
- Search: proposer can inspect authorized examples and full traces. Validation: selection may use aggregate metrics only; prevent per-example traces/questions/answers from entering proposer context. Since repeated validation-based selection leaks information over time, log all access and limit rounds; aggregate-only does not eliminate overfitting. Test: locked and inaccessible to proposer/selection until a candidate and decision rule are frozen; run once for final reporting. Provide separate commands/permissions or explicit operational gates; a local single-user filesystem is not a security boundary.
- Establish a frozen baseline before search. Pair candidate comparisons on the same data and report per-track counts, weighted score, languages, family breakdown when permitted, tokens, statuses, runtime, and uncertainty/number of cases. Report actual repeated runs honestly; data seeds and sampling seeds are distinct. Avoid significance claims from small samples.
- Repeated fixed practice seeds vary data within the same families. Do not represent 30/100/300/500 question successive-halving stages as currently available. The standard CLI runs all 18; any subset runner or larger locally generated evaluation must explicitly describe its implementation, equivalence limits, and provenance. Reserve a final untouched check; private leaderboard cases remain inaccessible.
- Hard-example mining is search-only. The validation/test sets must remain representative of the declared distribution rather than being selected only for difficulty.

## Workflow and practical priorities

1. Inspect `README.md`, `RULES.md`, `run.py` (especially policy, `Conversation`, `attempt`, `choose`, `evaluate`, CLI), `bench.py`, `practice_tasks.py`, `test_public.py`, and actual results if present. Confirm environment and available GPU/model server without assuming either exists.
2. Write a brief design and commands based on actual interfaces. Define an explicit small experiment budget (candidate count, seeds, compute/time and potential API cost), configurable by the operator; do not launch an expensive sweep by default.
3. Implement baseline registration, isolated runner invocation, artifact persistence and robust failure reporting first. Add offline analysis/contrastive reporting second. Add candidate mutation and selection third. Only then consider optional successive halving or provider integration.
4. Define initial paired ablations: baseline; prompt-only; config-only; joint prompt+config; review on/off; samples=1 vs another valid value. Compare on the same available cases and preserve missing/error distinctions. Keep model fixed for these ablations; compare models in a separate explicitly controlled experiment.
5. Test without GPU/network using fixtures and mocked subprocess/server responses. Test official policy validation against valid/invalid harnesses; candidate immutability, hashes/lineage, resume/idempotency, failed/partial runs, split gates, trace parsing with missing fields, comparisons, selection, and final export. Run existing `python -m unittest test_public` when dependencies permit. Perform a real smoke run only if an appropriate server and sandbox are actually available; otherwise report exactly what was not tested.

## Suggested output layout (adapt only when justified)

```text
outer_loop/
  HANDOFF.md
  README.md
  configs/              # search and budget definitions
  optimizer/            # registry, proposal, mutation, selection
  evaluation/           # runner wrapper, metrics, trace analysis
  experiments/          # generated, isolated artifacts; do not commit private data
  datasets/             # manifests/provenance, authorized data only
  optimize.py
  tests/
```

Example run artifacts:

```text
experiments/<experiment>/
  manifest.json
  candidates/<candidate_id>/
    harness.json
    lineage.json
    runs/<split>/<data_seed>/<run_id>/
      run.json
      results.jsonl
      summary.json
      invocation.json
      stdout.log
      stderr.log
  analyses/
  final/
```

Do not force generated artifact names into the official runner output directory if they conflict with its create-new-directory semantics. Record unavailable metadata as null/unknown. Validate actual capabilities before promising exact per-call resource metrics.

## Acceptance criteria

- One documented command or sequence registers the unchanged baseline, creates at least one valid controlled candidate, checks both with the actual kit, and invokes practice on an already-running server without modifying the official runner.
- Every run is reproducible from captured harness, base revision, dataset seed/case hash, command and environment; failure or absence of a real server is explicitly visible.
- A comparison report identifies paired gains/losses by track/language and links observations to available traces without inventing causes.
- A proposer can consume search-only structured evidence and return a bounded change; no external model is needed for the deterministic workflow or final submission.
- Split restrictions, independent-family limitations, sampling-seed limitations, runtime caveats and sandbox risks are documented honestly.
- Final artifact passes `run.py check`; the precise exported harness is evaluated separately when resources are available, and report inputs include actual results, provenance and attribution. No automatic submissions or claims of improved performance without evidence.

## Final response to the operator

Summarize files added, commands to run, current limitations, tests actually run and their outcomes, and whether a real model/GPU evaluation was possible. Ask before any network access, paid API use, large compute sweep, or use of data outside the authorized project.
