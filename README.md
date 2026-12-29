# FPT Sovereign LLM Challenge · Applicant kit

Get a model with fewer than 5 billion parameters to write correct programs, solve hard counting problems and make decisions under a policy, with a Python tool and without the internet. Half the tasks are in Vietnamese, half in English. Read RULES.md first.

## Quick start

You need Linux, Python 3.11+, an NVIDIA GPU, and Docker for the Python tool. A 4B base with the default 8 GB attention cache takes about 20 GB of GPU memory. On a 16 GB GPU, use `--cache 4G` or a smaller base.

```bash
python -m pip install -r requirements.txt
python sandbox.py build          # once: builds the offline Python sandbox
python -m unittest test_public
mkdir entry && cp harness.json entry/
python run.py check
python run.py serve              # terminal 1: starts vLLM with your base (and your weights, if any)
python run.py practice --output trial_01      # terminal 2: 18 practice cases
```

bases.json holds the exact revision of every recommended model. To practise with another open model, add it to BASES in run.py with the vLLM options it needs, and add its revision to bases.json. Ask us early to install it on the evaluation server (see RULES.md). Dory2.0 needs the vLLM build named in requirements.txt. Without Docker you can add `--local-python` for practice runs: the model's scripts then run unprotected on your machine.

A run writes run.json, summary.json and results.jsonl with every reply and tool result. Read the failed cases. `--seed 7` makes the same 9 practice tasks with other data, so you can measure more than 18 cases. Compare every change with the unchanged base and the starter harness, and report the cases you lost as well as those you gained.

## The harness

harness.json names the base, says whether to use your weights ("custom") or the published ones ("base"), and has one block per track:

| Field | Meaning |
|---|---|
| system | System prompt, up to 8,000 characters |
| python | Offer the Python tool |
| think | Let the model reason before it answers |
| loops | Loop count, only for looped models (Dory2.0: 1 to 4), otherwise 1 |
| temperature, top_p | Sampling |
| turn_tokens | Most tokens in one reply |
| reserve | Tokens kept back for the final reply. When only these are left, or a reply is cut off, the runner repeats the model's reasoning so far as notes and asks for the final reply, with reasoning off |
| samples | Independent attempts that share the budget equally (code and math). Math takes the most common integer, code the first program that passes the examples in the task |
| review | If not empty: sent once after the first final reply, and the reply to it counts. The model then sees its earlier reply and tool results, but no longer its reasoning |

The budget of 12,288 generated tokens covers everything the model writes for a case.

## Answers

- **Coding.** The final reply ends with one ```python block that defines `solve` with the given signature. If there are several blocks, the last one that defines `solve` counts. Hidden tests compare the results exactly (floats to a relative 1e-6) and include the largest sizes stated in the task. The code runs in the same sandbox as the Python tool.
- **Math.** The last line contains only the integer.
- **Agent.** `read` returns a record. `write` records one decision per key and cannot be undone. The case ends when the model replies with text and no tool call, or when its budget is used up. It passes only if every decision is recorded and right.

In all tracks, an empty reply or a tool call that cannot be read does not end the case: the runner tells the model to go on. If the context of 32,768 tokens is full, the runner removes older long tool results.

## Your own weights

Train the base in any framework, merge adapters, and save the merged model as safetensors. Then:

```bash
python run.py export --model path/to/merged_model    # writes entry/model.safetensors with the changed tensors
```

Set "weights" to "custom" in harness.json. The server loads the published base and swaps in your tensors, so names, shapes and types must match. Configuration, tokenizer and chat template always come from the base.

## Submitting

Run `python run.py check` on your final files. Then upload harness.json, REPORT.md and, if you changed the weights, model.safetensors on your personal page and press Submit. The files are checked again there. Your link works for seven days, and you can submit up to five entries. Your best score counts.
