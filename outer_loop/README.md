# Offline outer-loop runner and local Codex API

The optimizer leaves `run.py` unchanged. It copies the starter harness into an experiment, validates candidates with the official `run.py check`, and can run official practice cases against an already-running, operator-selected vLLM server. Runs are never overwritten. This is offline research; never use it as competition inference routing.

## Quick start

```bash
# Verify baseline registration and generate one mock candidate without model calls
./outer_loop/run_outer_loop.sh --experiment outer_loop/experiments/smoke --candidates 1 --no-evaluate

# Evaluate the same loop against a server already serving the harness base/weights
./outer_loop/run_outer_loop.sh --experiment outer_loop/experiments/trial --proposer mock --candidates 1 --seed 243 --url http://127.0.0.1:8000
```

`run.py serve` must have been started with the same base and weights as each candidate. The kit has no API to prove server identity, so the optimizer records its URL and marks identity operator-declared; restart the server when the base changes. Default evaluation runs sandboxed; `--local-python` runs generated code unprotected on the host. Do not set it unless deliberate.

## Marimo setup

In the Marimo terminal, clone the public repository and run the setup script:

```bash
git clone https://github.com/aduy2408/FPT_Applicant_Kit_v2.git
cd FPT_Applicant_Kit_v2
bash outer_loop/setup_marimo.sh
```

The script creates a separate virtual environment, installs `requirements.txt` (including vLLM), validates the starter harness, and builds the sandbox image. It stops before installing anything if the Docker CLI/daemon is unavailable. `--local-python` explicitly skips Docker and warns that generated code will run unprotected; `--check-only` only validates the harness.

Setup does not download model weights or start a server. After setup, start the matching server in one terminal and run the baseline in another:

```bash
"$HOME/.venvs/fpt-applicant-kit-v2/bin/python" run.py serve --entry .
PYTHON="$HOME/.venvs/fpt-applicant-kit-v2/bin/python" bash outer_loop/run_outer_loop.sh \
  --experiment outer_loop/experiments/marimo-baseline --candidates 0 --seed 243 \
  --url "${MODEL_URL:-http://127.0.0.1:8000}"
```

If the notebook runtime cannot provide Docker, official sandboxed practice cannot run there. Use `--local-python` only after accepting the unprotected-code risk.

## Local synthetic proxy benchmark

The repository contains a deterministic, original, no-network benchmark generator with three families per track and English/Vietnamese instances. `search`, `validation`, and `test` each hold different families; changing `--seed` creates instances within those families, not new families. Each split has six cases total, so results are a small internal proxy only.

```bash
./outer_loop/run_outer_loop.sh proxy --entry . --split search --seed 243 \
  --output outer_loop/experiments/proxy-search-243 --url http://127.0.0.1:8000
```

The adapter calls `run.evaluate` and reuses the kit's model protocol, sandbox, grading and summary code without modifying `run.py`. Outputs include a generated dataset manifest, provenance, stable family labels and a case-set hash. These scores are never official practice scores. Keep `validation` aggregate-only for selection and reserve `test` until the candidate/decision rule is frozen; a local filesystem is not a security boundary, so the command itself cannot enforce this discipline. The autonomous search controller currently retrieves official practice traces, not proxy-split traces.

## Codex autonomous proposals

The authenticated local Codex CLI is called directly in ephemeral, read-only mode. No API call occurs unless selected explicitly:

```bash
OUTER_LOOP_ALLOW_CODEX=1 ./outer_loop/run_outer_loop.sh --proposer codex --candidates 1 --no-evaluate
```

Codex receives the current harness and bounded search-only failure excerpts. Each structured proposal records observed facts, alternative explanations, an evidence-linked falsifiable hypothesis, targeted mutation, and expected trade-offs; runner grading remains the correctness authority. These inputs are transmitted to the configured provider; do not include sensitive/restricted traces. CLI availability/authentication and provider limits remain prerequisites. The run is bounded by `--candidates` (default 1), `--max-proposals` (default 5), 180 seconds per proposer call, a 500,000 observed-inference-token cap, and an 8,000-second evaluation/proposal wall budget. Each 18-case practice evaluation reserves 18 × 12,288 tokens and 3,700 seconds before launch; unavailable provider spend is recorded as unknown. `--patience N` stops after N consecutive candidates fail to beat the incumbent (0 disables it). A full evaluation first runs the baseline and then each candidate on the same practice seed. After scoring, the next proposal uses the highest-scoring complete whole harness as its parent; it does not route tracks independently. The controller does not start an expensive sweep automatically.

A Marimo cell can run the shell entry point without embedding optimizer logic:

```python
import subprocess
p = subprocess.run(
    ["bash", "outer_loop/run_outer_loop.sh", "--experiment", "outer_loop/experiments/marimo",
     "--candidates", "1", "--no-evaluate"],
    check=True, capture_output=True, text=True,
)
print(p.stdout)
```

## Codex API endpoint for Marimo

This small standard-library bridge invokes the existing Codex CLI; it is not a copy of CLIProxyAPI, and does not expose OAuth credentials. It serves OpenAI Chat Completions at `/v1/chat/completions`, only binds to loopback, requires bearer auth, allows text-only requests up to 64 KiB, and limits each CLI call to 300 seconds.

```bash
export CODEX_API_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
./outer_loop/run_outer_loop.sh api
```

Marimo on the same host can use `http://127.0.0.1:8765/v1` and the `CODEX_API_TOKEN` value as its API key. For remote Marimo/Colab, optionally expose the local port with a separately configured tunnel, e.g. `ngrok http 8765`; use the tunnel HTTPS URL and keep the bearer token private. The API itself refuses non-loopback binds. A tunnel makes the endpoint internet-reachable, so use a fresh high-entropy token, keep it out of notebooks/logs, and stop the tunnel when finished. No tunnel is started or installed by this project.

Minimal stdlib Marimo/Python client call:

```python
import json, urllib.request
req = urllib.request.Request(
    "https://YOUR-TUNNEL-URL/v1/chat/completions",
    data=json.dumps({"model": "codex-default", "messages": [{"role": "user", "content": "Summarize this result"}]}).encode(),
    headers={"Authorization": f"Bearer {CODEX_API_TOKEN}", "Content-Type": "application/json"},
)
with urllib.request.urlopen(req) as response:
    answer = json.load(response)["choices"][0]["message"]["content"]
answer
```

Replace `YOUR-TUNNEL-URL`; keep the token in a Marimo secret/environment variable. The `model` name is advisory; `CODEX_MODEL` can pin a model supported by the installed CLI. The bridge handles one request at a time and defaults to 20 requests per process (`CODEX_API_MAX_REQUESTS`); restart resets that local counter. Usage/cost fields are omitted because the CLI does not provide reliable per-call values here. Account/provider limits still apply.

The referenced [CLIProxyAPI](https://github.com/router-for-me/CLIProxyAPI) is a much larger multi-provider gateway that supports Codex OAuth and OpenAI-compatible endpoints. Use it when you need its multi-account/routing features; this bridge is smaller for one already-authenticated local CLI.

## Comparison

After two completed runs, compare their `results.jsonl` files by matched case identity:

```bash
python outer_loop/compare.py outer_loop/experiments/trial/candidates/BASELINE/runs/search-243/results.jsonl \
  outer_loop/experiments/trial/candidates/CANDIDATE/runs/search-243/results.jsonl
```

It reports paired wins/losses/ties, token/time deltas, missing cases, and trace references by track/language. Correlation is not causal evidence.

Export the highest-scoring completed whole candidate and evaluate that exact copy (requires the matching server):

```bash
./outer_loop/run_outer_loop.sh finalize outer_loop/experiments/trial --seed 243 --url http://127.0.0.1:8000
```

This creates `final/harness.json`, validates it with `run.py check`, and stores the exact final evaluation and report-ready `final/REPORT.md`. To inspect/export a specific candidate instead, add `--candidate CANDIDATE_ID`.

## Artifacts and limitations

Each experiment has `manifest.json`; each candidate keeps its immutable `harness.json`, `lineage.json`, full before/after diff, validation logs, and run logs/artifacts. `results.jsonl` retains full traces. Practice seeds vary data within the same public task families; they are not independent families or model sampling seeds. No synthetic/local-proxy dataset, locked validation/test split, or per-track/family diversity archive is provided; practice seeds remain instance changes within the public families. Candidate selection uses the official weighted aggregate score and can overfit. No claimed score improvement without measured completed runs.
