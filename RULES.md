# FPT Sovereign LLM Challenge · Rules v2.0

## Entry

Individual exercise for AI Scientist, AI Engineer, Data Scientist and Data Engineer applicants. Choose one role. Apply only once: we compare contact details and entries to find repeated applications. A submission is one model and one harness. Your personal link works for **seven days** from your application, and you can submit **up to five entries** in that time. Your best score counts. Plan roughly 6–8 active hours. No training spend is required. An unchanged model with a documented harness experiment is welcome. A separate operations exercise is recommended for System Engineers.

## Model

- One causal language model with **fewer than 5,000,000,000 parameters**. Count every tensor in the published checkpoint, frozen or trained, with tied weights once. Compression does not lower the count. No ensembles, separate learned routers or additional models at inference.
- **Recommended models:** nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 (1 to 4 loops), Qwen/Qwen3.5-4B, Qwen/Qwen3.5-2B and Qwen/Qwen3-1.7B. The list is a suggestion, not a limit. Also installed, at an applicant's request: openbmb/MiniCPM5-2B.
- **Other open-weight models** below the cap are welcome too. We have to install them on the evaluation server before it can grade your entry, so write to fptsovereignllm@gmail.com with the name of the model early in your seven days. We add it for everyone if the server runs it without remote code.
- Use the model as published, or train it. Keep the architecture, vocabulary, tokenizer and chat template unchanged. Merge adapters before you submit.

## Submission

- Upload your files on your personal page and press Submit. Grading starts automatically, and the page shows your place in the queue and your result.
- harness.json with the fields described in README.md, and a REPORT.md of at most two pages.
- If you changed the weights: one model.safetensors with the changed tensors in FP16 or BF16, under the tensor names of the base. The export command writes this file.
- Put required licence and attribution notices into REPORT.md. The page accepts only these three files. Do not include credentials or private data.
- A submission with an invalid file is returned with the reason and does not count.
- Use material you are authorized to use and share for this evaluation. Disclose training sources, assisted work, licences, compute and any teacher models. Keep personal, patient and client records and confidential employer work out of everything you submit.

## Allowed tools

The model can use these tools during evaluation, and nothing else. **There is no internet access.**

| Tool | Tracks | What it does |
|---|---|---|
| python | all | Runs a complete Python 3.12 script and returns what it prints. Standard library, numpy and sympy. 20 seconds, 1 GB of memory and 3,000 characters of output per call, and 300 seconds for all calls of a case. Nothing is kept between calls. |
| read, write | agent | The actions of the task itself: read one record, record one decision. |

Every Python call runs in a new container without a network. Reasoning is allowed and is not graded.

## Evaluation

| Track | Cases | Weight | Pass condition |
|---|---:|---:|---|
| Coding | 12 | 35% | The function passes every hidden test, 10 seconds for all tests together |
| Math | 12 | 30% | Exact integer on the last line |
| Agent | 12 | 35% | Every decision of the case is right, and nothing else was recorded |

- These 36 cases are the same for every submission and make up the **public leaderboard**. The cases themselves stay hidden. Each track has six Vietnamese and six English cases. The language is that of the task text. Record fields and tool names are in English. All data are synthetic.
- **Budget: 12,288 generated tokens per case.** Reasoning, tool calls, samples and answers all count. Prompts and tool results do not. A case can use up to 40 replies and a context of 32,768 tokens.
- There is no time limit per case, so speed earns no points. The budget is set so that a complete run of Dory2.0-4B takes less than one hour on one DGX Spark. The runner stops after 60 minutes, and cases that are still open then earn zero. Keep this in mind if you choose a slower model.
- FPT runs every entry on its own NVIDIA DGX Spark in BF16. Base revisions, sampling seeds and private cases are the same for all applicants, and so is the server version for each base. Each case is scored once and starts fresh, without memory of other cases.
- The private tasks are of the same three kinds as the 18 practice cases, but they are different tasks and on average harder: algorithms with more steps, counting problems with larger search spaces, and agent cases with more linked decisions. They are meant to be about as hard as the harder public benchmarks for models of this size, such as SciCode, Terminal-Bench and τ³-Banking. Expect strong entries to fail many of them.

**Score out of 100** = 35 × coding pass fraction + 30 × math pass fraction + 35 × agent pass fraction. Equal scores share a rank. With 36 cases, a difference of several points between two entries can be chance. That is why the weekly final below uses more cases.

A case earns zero if its answer is malformed or fails a test, or if the budget runs out before the answer. In agent cases the decisions recorded until then count. Errors caused by the model or its scripts are part of the result. If our own system fails, the run is void and we repeat it completely with the same files. If the model server refuses single requests, the result lists these cases, and we look for the cause before we use the score.

## Weekly final and interviews

- Every Saturday at 00:00 (Vietnam time), the **10 best applicants on the public leaderboard** who have not been invited yet are tested on a **private set of 200 other cases**: 70 coding, 60 math and 70 agent cases, half of them Vietnamese. They are of the same three kinds, with the same tools, budget and pass conditions, and include some task types that the public leaderboard does not have.
- We use your best submission. You do not have to hand in anything else.
- The final is played in six parts of 33 or 34 cases. Each part has a limit of two hours.
- The **5 best on the private set are invited to an interview** by email. Equal private scores are decided by the public score. Private scores are not published.
- If you are not invited, you stay in the running: you take part again in every week in which you are among the 10 best. The same entry keeps its private score, a better submission is tested anew.

## Integrity and selection

During evaluation, only the submitted model and the tools above may solve tasks. No network calls, external solvers, access to private cases, hard-coded answers, or interference with the sandbox or the grading. Public practice is permitted, and you may generate your own training data. Do not use leaked tests or other applicants' work. We may request logs, reproduce an experiment and ask you to explain your own contributions. Substantiated misconduct can invalidate an entry.

The weekly final decides who is invited, provided that the entry follows these rules. The score is one element of the technical interview. Reviewers also consider experimental evidence, data decisions, reproducibility and the ability to explain failures. There is no automatic hiring cutoff, and a high score alone does not guarantee an offer. The public leaderboard shows nicknames, base models and scores, never real names.
