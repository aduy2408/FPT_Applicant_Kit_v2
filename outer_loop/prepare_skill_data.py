#!/usr/bin/env python3
"""Build and validate the audited skill-v2 training/evaluation corpus."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from outer_loop import skill_tasks

DATASET = "nvidia/OpenCodeInstruct"
REVISION = "8f3ba5bafe4d6e8db46082cf7ae6741bc370604d"
LICENSE = "CC BY 4.0; source and underlying-source rights require attribution review"
MAX_SCAN_ROWS = 50_000
MAX_SCAN_BYTES = 1 << 30
EXTERNAL_TARGET = 384
TRAIN_TARGETS = {"code": 1536, "math": 1536, "agent": 1024}
SEEDS = {"train": 2601, "dev": 2602, "test": 2603}


def canonical_prompt(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"[\w]+", text, flags=re.UNICODE))


def shingles(text: str, width: int = 13) -> set[tuple[str, ...]]:
    words = canonical_prompt(text).split()
    return {tuple(words[i : i + width]) for i in range(max(0, len(words) - width + 1))}


def overlaps(a: set[tuple[str, ...]], b: set[tuple[str, ...]]) -> bool:
    return bool(a and b and len(a & b) / len(a | b) >= 0.5)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _messages_text(row: dict[str, Any]) -> str:
    return "\n".join(str(m.get("content", "")) for m in row.get("messages", []) if m.get("role") == "user")


def _family(row: dict[str, Any]) -> str:
    return str(row.get("family", ""))


def _problem_id(row: dict[str, Any]) -> str:
    return str(row.get("problem_id", f"{row.get('family')}:{row.get('index')}"))


def _ensure_record(row: dict[str, Any], split: str, source: dict[str, Any]) -> dict[str, Any]:
    required = {"track", "lang", "family", "index", "messages", "tools"}
    if not required <= row.keys() or row["track"] not in TRAIN_TARGETS or row["lang"] not in ("en", "vi"):
        raise ValueError(f"invalid demonstration schema: {sorted(required - row.keys())}")
    out = dict(row)
    if type(out["index"]) is not int:
        raise ValueError("demonstration index must be an integer like format_sft_v1")
    out["problem_id"] = str(out.get("problem_id", f"{out['family']}:{out['index']}"))
    out["provenance"] = {**out.get("provenance", {}), "kind": "original", "split": split, **source}
    return out


def _external_stream() -> Iterable[dict[str, Any]]:
    """Bound a streaming dataset scan; never trust dataset-provided code."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("datasets package unavailable; external slice unavailable") from exc
    stream = load_dataset(DATASET, split="train", revision=REVISION, streaming=True, trust_remote_code=False, token=False)
    yield from stream


def _solution_allowed(source: str) -> bool:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return False
    if any(isinstance(n, (ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda, ast.With, ast.AsyncWith, ast.Try, ast.Global, ast.Nonlocal)) for n in ast.walk(tree)):
        return False
    allowed_imports = {"math", "collections", "itertools", "functools", "heapq", "bisect", "re", "numpy", "sympy"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name.split(".", 1)[0] for a in node.names] if isinstance(node, ast.Import) else [str(node.module or "").split(".", 1)[0]]
            if any(n not in allowed_imports for n in names):
                return False
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"eval", "exec", "compile", "open", "input", "__import__", "breakpoint"}:
            return False
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False
    functions = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "solve"]
    return len(functions) == 1 and bool(functions[0].args.args)


def _extract_external(row: dict[str, Any], source_index: int) -> dict[str, Any] | None:
    prompt = str(row.get("input") or "").strip()
    solution = str(row.get("output") or "").strip()
    tests = row.get("unit_tests")
    if not prompt or not solution or not isinstance(tests, list) or len(tests) < 8:
        return None
    score = row.get("average_test_score")
    try:
        if float(score) != 1.0:
            return None
    except (TypeError, ValueError):
        return None
    if row.get("tests_execution_status") and not all(str(x).casefold() in {"passed", "pass", "success", "true", "1"} for x in row["tests_execution_status"]):
        return None
    if not _solution_allowed(solution):
        return None
    # Accept only plain assertion statements; never exec a corpus-provided harness.
    assertions = []
    for test in tests:
        if not isinstance(test, str):
            return None
        try:
            node = ast.parse(test)
        except SyntaxError:
            return None
        if len(node.body) != 1 or not isinstance(node.body[0], ast.Assert):
            return None
        if any(isinstance(n, (ast.Import, ast.ImportFrom, ast.With, ast.Try, ast.Lambda)) for n in ast.walk(node)):
            return None
        assertions.append(test)
    # Dataset outputs are retained as source text and separately screened by the campaign's runtime gate.
    source_id = str(row.get("id", source_index))
    return {"prompt": prompt, "solution": solution, "assertions": assertions, "source_id": source_id}


def _audit_external(limit: int, excluded_texts: list[str], rejected: Counter[str]) -> list[dict[str, Any]]:
    accepted: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    blocked = [shingles(x) for x in excluded_texts]
    bytes_seen = 0
    try:
        rows = _external_stream()
        for index, raw in enumerate(rows):
            if index >= MAX_SCAN_ROWS or bytes_seen >= MAX_SCAN_BYTES or len(accepted) >= limit:
                break
            row_bytes = json.dumps(raw, ensure_ascii=False, default=str).encode("utf-8")
            bytes_seen += len(row_bytes)
            if bytes_seen > MAX_SCAN_BYTES:
                rejected["scan_byte_limit"] += 1
                break
            if not isinstance(raw, dict):
                rejected["not_object"] += 1
                continue
            item = _extract_external(raw, index)
            if item is None:
                rejected["schema_score_tests_or_solution"] += 1
                continue
            if item["source_id"] in seen_ids:
                rejected["duplicate_source_id"] += 1
                continue
            sh = shingles(item["prompt"])
            if any(overlaps(sh, x) for x in blocked):
                rejected["prompt_overlap"] += 1
                continue
            item["shingles"] = sh
            accepted.append(item)
            seen_ids.add(item["source_id"])
    except Exception as exc:
        rejected[f"external_unavailable:{type(exc).__name__}"] += 1
    return accepted


def _load_public_prompts() -> list[str]:
    prompts: list[str] = []
    for path in (ROOT / "practice_tasks.py", ROOT / "outer_loop/datasets/format_sft_v1/train.jsonl", ROOT / "outer_loop/datasets/format_sft_v1/validation.jsonl"):
        if not path.exists():
            continue
        if path.suffix == ".jsonl":
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    prompts.append(_messages_text(json.loads(line)))
                except (json.JSONDecodeError, TypeError):
                    continue
        else:
            prompts.append(path.read_text(encoding="utf-8"))
    return prompts


def _validate_rows(rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    seen_problems: dict[str, str] = {}
    split_families: dict[str, set[str]] = defaultdict(set)
    stats: dict[str, Any] = {}
    for split, records in rows.items():
        ids, counts, langs, families = set(), Counter(), Counter(), set()
        problem_languages: dict[str, set[str]] = defaultdict(set)
        for row in records:
            required = {"track", "lang", "family", "index", "problem_id"}
            if not required <= row.keys() or type(row.get("index")) is not int:
                raise ValueError(f"invalid row schema in {split}: missing identity fields or integer index")
            if "messages" in row:
                if not isinstance(row["messages"], list) or not row["messages"] or not isinstance(row.get("tools"), list):
                    raise ValueError(f"invalid format_sft_v1 messages/tools in {split}")
            elif not isinstance(row.get("prompt"), str):
                raise ValueError(f"invalid benchmark case prompt in {split}")
            pid = _problem_id(row)
            pair_key = (pid, row["lang"])
            if pair_key in ids:
                raise ValueError(f"duplicate problem/language pair inside {split}: {pid}/{row['lang']}")
            ids.add(pair_key)
            problem_languages[pid].add(row["lang"])
            if split in {"train", "dev_cases", "test_cases"}:
                owner = seen_problems.get(pid)
                if owner is not None and owner != split:
                    raise ValueError(f"problem overlap {pid}: {owner}/{split}")
                seen_problems[pid] = split
                family = _family(row)
                families.add(family)
                split_families[split].add(family)
            counts[row["track"]] += 1
            langs[row["lang"]] += 1
        if any(languages != {"en", "vi"} for languages in problem_languages.values()):
            raise ValueError(f"unpaired EN/VI problem rows in {split}")
        by_track_language = Counter((row["track"], row["lang"]) for row in records)
        stats[split] = {"rows": len(records), "problems": len(problem_languages), "tracks": dict(counts), "languages": dict(langs), "track_languages": {f"{track}_{lang}": by_track_language[(track, lang)] for track in TRAIN_TARGETS for lang in ("en", "vi")}, "families": sorted(families)}
    # Twin problems intentionally share source lineage; sibling IDs are distinct records but cannot cross a split.
    for a, b in (("train", "dev_cases"), ("train", "test_cases"), ("dev_cases", "test_cases")):
        if split_families[a] & split_families[b]:
            raise ValueError(f"family leakage between {a} and {b}: {sorted(split_families[a] & split_families[b])}")
    return stats


def _token_profile(rows: list[dict[str, Any]], tokenizer: Any) -> dict[str, Any]:
    from outer_loop.train_adapter import encode_conversation

    lengths, targets, replies = [], [], []
    for row in rows:
        if "messages" in row:
            encoded = encode_conversation(row, tokenizer)
            total = len(encoded["input_ids"])
            supervised = sum(token != -100 for token in encoded["labels"])
            reply_count = sum(message.get("role") == "assistant" for message in row["messages"])
        else:
            from bench import tools as tool_schemas
            ids = tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}], tools=tool_schemas(row), tokenize=True, add_generation_prompt=True)
            if isinstance(ids, dict):
                ids = ids["input_ids"]
            if ids and isinstance(ids[0], list):
                ids = ids[0]
            total, supervised, reply_count = len(ids), 0, 0
        if total > 8192 or supervised > 6144 or reply_count > 40:
            raise ValueError(f"overlength demonstration: {row.get('problem_id')} tokens={total} assistant={supervised} replies={reply_count}")
        lengths.append(total)
        targets.append(supervised)
        replies.append(reply_count)

    def quantiles(values: list[int]) -> dict[str, int]:
        ordered = sorted(values)
        if not ordered:
            return {"min": 0, "median": 0, "p90": 0, "max": 0}
        return {"min": ordered[0], "median": ordered[(len(ordered) - 1) // 2], "p90": ordered[(9 * (len(ordered) - 1)) // 10], "max": ordered[-1]}

    return {"serialized_tokens": quantiles(lengths), "assistant_tokens": quantiles(targets), "assistant_replies": quantiles(replies)}


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def prepare(output: Path, local_python: bool = False) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    from sandbox import python_tool
    python_cache = {}
    def python(code: str) -> str:
        if code not in python_cache:
            python_cache[code] = python_tool(code, local=local_python)
        return python_cache[code]
    rejected: Counter[str] = Counter()
    public = _load_public_prompts()
    external = _audit_external(EXTERNAL_TARGET, public, rejected)
    # The external rows require reviewed VI equivalents and independently authored runtime checks. If unavailable, follow the plan's all-original fallback.
    train: list[dict[str, Any]] = []
    train_cases = skill_tasks.build_cases("train", SEEDS["train"])
    for track in ("code", "math", "agent"):
        cases = [c for c in train_cases if c.get("track") == track]
        if len(cases) != TRAIN_TARGETS[track]:
            raise ValueError(f"need {TRAIN_TARGETS[track]} {track} rows, got {len(cases)}")
        for case in cases:
            train.append(_ensure_record(skill_tasks.build_demonstration(case, python=python), "train", {"generator": "outer_loop.skill_tasks", "seed": SEEDS["train"], "python_mode": "unisolated" if local_python else "sandbox"}))
    dev_cases = skill_tasks.build_cases("dev", SEEDS["dev"])
    test_cases = skill_tasks.build_cases("test", SEEDS["test"])
    if len(dev_cases) != 96 or len(test_cases) != 96:
        raise ValueError(f"expected 96 dev/test cases, got {len(dev_cases)}/{len(test_cases)}")
    dev_rows = [_ensure_record(skill_tasks.build_demonstration(c, python=python), "dev", {"generator": "outer_loop.skill_tasks", "seed": SEEDS["dev"], "python_mode": "unisolated" if local_python else "sandbox"}) for c in dev_cases]
    test_rows = [_ensure_record(skill_tasks.build_demonstration(c, python=python), "test", {"generator": "outer_loop.skill_tasks", "seed": SEEDS["test"], "python_mode": "unisolated" if local_python else "sandbox"}) for c in test_cases]
    stats = _validate_rows({"train": train, "dev_cases": dev_rows, "test_cases": test_rows})
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REV, trust_remote_code=False, token=False)
    token_profiles = {"train": _token_profile(train, tokenizer), "validation": _token_profile(dev_rows, tokenizer),
                      "dev_cases": _token_profile(dev_cases, tokenizer), "test_cases": _token_profile(test_cases, tokenizer)}
    train_counts = Counter(r["track"] for r in train)
    if dict(train_counts) != TRAIN_TARGETS:
        raise ValueError(f"training composition mismatch: {dict(train_counts)}")
    for split, records in (("train", train), ("dev_cases", dev_rows), ("test_cases", test_rows)):
        by_track_language = Counter((r["track"], r["lang"]) for r in records)
        expected_per_track = {track: target // 2 for track, target in TRAIN_TARGETS.items()} if split == "train" else {track: 16 for track in TRAIN_TARGETS}
        for track, per_language in expected_per_track.items():
            if by_track_language[(track, "en")] != per_language or by_track_language[(track, "vi")] != per_language:
                raise ValueError(f"unbalanced {split} {track} EN/VI rows: {dict(by_track_language)}")
    # Validation references are the dev demonstrations and are never an independent split.
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir()
    _write_jsonl(output / "train.jsonl", train)
    _write_jsonl(output / "validation.jsonl", dev_rows)
    _write_jsonl(output / "dev_cases.jsonl", dev_cases)
    _write_jsonl(output / "test_cases.jsonl", test_cases)
    manifest = {
        "dataset": "skill_v2",
        "base": "Qwen/Qwen3.5-4B",
        "source": {"name": DATASET, "revision": REVISION, "license": LICENSE, "scan_row_limit": MAX_SCAN_ROWS, "scan_byte_limit": MAX_SCAN_BYTES, "prefiltered_external_rows": len(external), "externally_verified_problems": 0, "external_used": False, "external_exclusion": "No separately reviewed Vietnamese translations plus independent boundary-test audit artifact were supplied; all-original bilingual slice used. Training source rows were bounded-scanned only."},
        "seeds": SEEDS,
        "training_design": {"rows": 4096, "track_counts": TRAIN_TARGETS, "language_balanced": True, "validation_is_dev_reference_demos": True},
        "split_counts": stats,
        "token_profiles": token_profiles,
        "rejected_external": dict(rejected),
        "python_execution_mode": "unisolated --local-python on Marimo" if local_python else "Docker sandbox",
        "assistant_assistance": "AI-assisted original task design, reference implementations, bilingual prompt drafting and demonstration generation; EN/VI variants share case data but lack independent human translation review.",
        "teacher_assistance": "No external teacher or paid translation service. External source-row translation not performed.",
        "external_assistant_review": "No external rows were independently audited or used. Prefiltered source metadata is not a correctness claim.",
        "files": {name: {"sha256": sha256(output / name), "rows": len(records)} for name, records in (("train.jsonl", train), ("validation.jsonl", dev_rows), ("dev_cases.jsonl", dev_cases), ("test_cases.jsonl", test_cases))},
    }
    provenance = {"sources": manifest["source"], "rejections": manifest["rejected_external"], "original_generator": "outer_loop.skill_tasks", "assistant_assistance": manifest["assistant_assistance"], "seeds": SEEDS}
    (output / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest["files"]["provenance.json"] = {"sha256": sha256(output / "provenance.json"), "rows": 0}
    with (output / "manifest.json").open("x", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return manifest


def validate(path: Path) -> dict[str, Any]:
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    source = manifest.get("source", {})
    if manifest.get("dataset") != "skill_v2" or manifest.get("base") != "Qwen/Qwen3.5-4B":
        raise ValueError("unexpected dataset or base identity")
    if source.get("name") != DATASET or source.get("revision") != REVISION or source.get("external_used") is not False or source.get("externally_verified_problems") != 0:
        raise ValueError("dataset manifest violates the pinned external-data gate")
    files = {}
    rows = {}
    for name in ("train.jsonl", "validation.jsonl", "dev_cases.jsonl", "test_cases.jsonl"):
        records = [json.loads(line) for line in (path / name).read_text(encoding="utf-8").splitlines() if line.strip()]
        files[name] = {"sha256": sha256(path / name), "rows": len(records)}
        rows[name] = records
        expected = manifest["files"][name]
        if files[name] != expected:
            raise ValueError(f"manifest mismatch for {name}: {files[name]} != {expected}")
    provenance_path = path / "provenance.json"
    if manifest["files"]["provenance.json"] != {"sha256": sha256(provenance_path), "rows": 0}:
        raise ValueError("manifest mismatch for provenance.json")
    if len(rows["train.jsonl"]) != 4096 or len(rows["validation.jsonl"]) != 96 or len(rows["dev_cases.jsonl"]) != 96 or len(rows["test_cases.jsonl"]) != 96:
        raise ValueError("target row counts do not match")
    validation_keys = {(_problem_id(row), row["lang"]) for row in rows["validation.jsonl"]}
    dev_keys = {(_problem_id(row), row["lang"]) for row in rows["dev_cases.jsonl"]}
    if validation_keys != dev_keys:
        raise ValueError("validation references do not exactly match dev cases")
    counts = Counter(row["track"] for row in rows["train.jsonl"])
    if dict(counts) != TRAIN_TARGETS:
        raise ValueError(f"train track counts mismatch: {dict(counts)}")
    stats = _validate_rows({"train": rows["train.jsonl"], "dev_cases": rows["dev_cases.jsonl"], "test_cases": rows["test_cases.jsonl"]})
    if stats != manifest.get("split_counts"):
        raise ValueError("manifest split counts do not match serialized rows")
    if any(row.get("provenance", {}).get("kind") != "original" for row in rows["train.jsonl"]):
        raise ValueError("training rows include non-original provenance")
    train_languages = Counter((row["track"], row["lang"]) for row in rows["train.jsonl"])
    for track, target in TRAIN_TARGETS.items():
        if train_languages[(track, "en")] != target // 2 or train_languages[(track, "vi")] != target // 2:
            raise ValueError(f"train language balance mismatch for {track}")
    for split in ("dev_cases.jsonl", "test_cases.jsonl"):
        language_counts = Counter((row["track"], row["lang"]) for row in rows[split])
        if any(language_counts[(track, lang)] != 16 for track in TRAIN_TARGETS for lang in ("en", "vi")):
            raise ValueError(f"{split} composition mismatch")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REV, trust_remote_code=False, token=False)
    token_profiles = {"train": _token_profile(rows["train.jsonl"], tokenizer), "validation": _token_profile(rows["validation.jsonl"], tokenizer),
                      "dev_cases": _token_profile(rows["dev_cases.jsonl"], tokenizer), "test_cases": _token_profile(rows["test_cases.jsonl"], tokenizer)}
    if token_profiles != manifest.get("token_profiles"):
        raise ValueError("manifest token-profile mismatch")
    return {"status": "ok", "manifest": manifest, "files": files}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--validate", type=Path)
    parser.add_argument("--local-python", action="store_true", help="run generated math examples unisolated in the Marimo host")
    args = parser.parse_args(argv)
    result = prepare(args.output, args.local_python) if args.output else validate(args.validate)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
