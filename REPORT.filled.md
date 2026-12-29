# Technical report

**Application ID / role:** Not provided.  
**Base:** Qwen/Qwen3.5-4B, revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`; Apache-2.0 ([model card](https://huggingface.co/Qwen/Qwen3.5-4B)).  
**Best harness SHA-256:** `a69855431be93348a4ffd57b52177417abed7090ac6b54184eb4a2e20949cacd`. No custom weights.

I used an offline outer loop to register the starter harness, send bounded search-only failure evidence to Codex through a local CLIProxyAPI endpoint, validate proposals with the kit’s `run.py check`, and evaluate each valid candidate with `run.py practice`. Ten unique candidates were evaluated on seed 243; six duplicate proposals were rejected. The best candidate changed only `math.reserve`, from 1,024 to 2,048 tokens. This preserves the base model and all other harness settings.

| Practice run | Seed | Code | Math | Agent | Score /100 | Mean tokens/case | Minutes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Starter harness | 243 | 33.33% | 16.67% | 83.33% | 45.83 | 9,557 | 3.13 |
| Best outer-loop candidate | 243 | 33.33% | 33.33% | 83.33% | 50.83 | 9,832 | 3.05 |
| Reserve reverted (ablation) | — | — | — | — | Not run | — | — |

**Evidence and limitations.** The candidate gained one net pass: math rose from 1/6 to 2/6 while code and agent rates stayed unchanged. On matched cases it had 3 wins, 2 losses, and 13 ties; for example, it fixed a math-format failure on case 8 but introduced one on case 11. This is a small, search-selected result, not an independent estimate. Only seed 243 was evaluated, using the same nine task families, so between-seed noise was not measured. A planned next test is a paired seed-244 run of the best harness and the same harness with `math.reserve` reverted to 1,024; it has not been run.

**Reproduction.** Run on the Marimo-hosted Qwen endpoint with seed 243 and the official 18-case practice runner. The first sandboxed attempt stopped before inference because Docker could not build `fpt-sandbox:1`; scored runs used `--local-python`, so generated code executed unprotected in the Marimo runtime. Across the baseline and ten unique candidates (11 runs × 18 cases), invocation logs record 1,935,178 inference tokens, averaging 9,774 per case across the campaign; the table shows only baseline and best-candidate means. Summed runner wall time was 0.563 hours. Candidate and run records are retained in the Marimo clone at `outer_loop/experiments/codex-loop-seed243-local-python/`; they were not copied into this report tree, so this path is not portable. GPU-hours and API cost were not reported. No weights were trained; no training dataset was used in these runs. Codex proposals used `gpt-6-luna`, `gpt-6.2-sol`, and `gpt-6.2-astra`; selected search evidence was sent to the configured provider.

**Decision and attribution.** I kept weights fixed and chose a bounded configuration change before considering fine-tuning: the observed invalid answers were output-format failures, and this sample is too small to justify weight updates. At frontier scale, I would require independent held-out task families, multiple seeds, and preregistered ablations. A separate Codex-generated pilot now exists at `outer_loop/datasets/format_sft_v1/` (72 train / 24 validation); it was created after these runs and was not used for training or evaluation. Original contributions include the experiment controller, candidate validation, paired comparisons, and this analysis.
