import json
import unittest

import bench
import outer_loop.prepare_skill_data as prepare
import outer_loop.skill_tasks as tasks


class SkillTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.splits = {
            split: tasks.build_cases(split, seed)
            for split, seed in (("train", 2601), ("dev", 2602), ("test", 2603))
        }

    def test_counts_language_pairs_and_family_disjoint_splits(self):
        expected = {
            "train": {"code": 1536, "math": 1536, "agent": 1024},
            "dev": {"code": 32, "math": 32, "agent": 32},
            "test": {"code": 32, "math": 32, "agent": 32},
        }
        families = {}
        for split, cases in self.splits.items():
            self.assertEqual(len(cases), sum(expected[split].values()))
            for track, count in expected[split].items():
                selected = [c for c in cases if c["track"] == track]
                self.assertEqual(len(selected), count)
                self.assertEqual(sum(c["lang"] == "en" for c in selected), count // 2)
                self.assertEqual(sum(c["lang"] == "vi" for c in selected), count // 2)
            grouped = {}
            for case in cases:
                grouped.setdefault(case["problem_id"], []).append(case)
            self.assertTrue(all({c["lang"] for c in pair} == {"en", "vi"} and len(pair) == 2 for pair in grouped.values()))
            unique_by_family = {}
            for pid, pair in grouped.items():
                en, vi = sorted(pair, key=lambda case: case["lang"])
                self.assertEqual(en["family"], vi["family"])
                self.assertEqual(en["track"], vi["track"])
                track = en["track"]
                payload_key = {"code": "tests", "math": "parameters", "agent": "records"}
                key = json.dumps(en[payload_key[track]], sort_keys=True, default=str, separators=(",", ":"))
                unique_by_family.setdefault((track, en["family"]), set()).add(key)
                if track == "math":
                    self.assertEqual(en["parameters"], vi["parameters"])
                    self.assertEqual(en["answer"], vi["answer"])
                elif track == "agent":
                    self.assertEqual(en["records"], vi["records"])
                    self.assertEqual(en["goal"], vi["goal"])
                else:
                    self.assertEqual(en["tests"], vi["tests"])
            for track, families_in_split in zip(("code", "math", "agent"), (tasks.SPLIT_FAMILIES[split])):
                instances = (64 if track == "agent" else 96) if split == "train" else 8
                for family in families_in_split:
                    self.assertEqual(len(unique_by_family[(track, family)]), instances, (split, track, family))
            families[split] = {case["family"] for case in cases}
        self.assertFalse(families["train"] & families["dev"])
        self.assertFalse(families["train"] & families["test"])
        self.assertFalse(families["dev"] & families["test"])

    def test_training_rows_follow_the_format_sft_v1_shape(self):
        from sandbox import python_tool

        samples = {}
        for case in self.splits["train"]:
            samples.setdefault(case["track"], case)
        for track, case in samples.items():
            runner = (lambda code: python_tool(code, local=True)) if track == "math" else None
            row = tasks.build_demonstration(case, python=runner)
            self.assertTrue({"track", "lang", "family", "index", "messages", "tools"} <= row.keys())
            self.assertIs(type(row["index"]), int)
            self.assertIsInstance(row["messages"], list)
            self.assertIsInstance(row["tools"], list)

    def test_original_code_solvers_match_independent_checks(self):
        seen = set()
        for cases in self.splits.values():
            for case in cases:
                if case["track"] != "code" or case["family"] in seen:
                    continue
                seen.add(case["family"])
                args = case["tests"][0][0]
                got = tasks._solve(case["family"], tuple(args))
                self.assertTrue(tasks._check_code(case["family"], tuple(args), got), case["family"])
        self.assertEqual(seen, set(tasks.CODE_FAMILIES))

    def test_math_answers_match_independent_checks_and_corruption_fails(self):
        seen = set()
        for cases in self.splits.values():
            for case in cases:
                if case["track"] != "math" or case["family"] in seen:
                    continue
                seen.add(case["family"])
                parameters = tuple(case["parameters"])
                answer = case["answer"]
                self.assertTrue(tasks._check_math(case["family"], parameters, answer), case["family"])
                self.assertFalse(tasks._check_math(case["family"], parameters, answer + 1), case["family"])
        self.assertEqual(seen, set(tasks.MATH_FAMILIES))
    def test_math_demonstrations_capture_real_tool_output(self):
        from sandbox import python_tool

        seen = set()
        for cases in self.splits.values():
            for case in cases:
                if case["track"] != "math" or case["family"] in seen:
                    continue
                seen.add(case["family"])
                row = tasks.build_demonstration(case, python=lambda code: python_tool(code, local=True))
                tool_message = next(message for message in row["messages"] if message.get("role") == "tool")
                self.assertEqual(tool_message["content"].strip(), str(case["answer"]), case["family"])
        self.assertEqual(seen, set(tasks.MATH_FAMILIES))
    def test_shown_code_implementations_pass_their_generated_cases(self):
        from sandbox import run_solution

        seen = set()
        for cases in self.splits.values():
            for case in cases:
                if case["track"] != "code" or case["family"] in seen:
                    continue
                seen.add(case["family"])
                source = tasks._CODE_SOURCE[case["family"]]
                args, expected = case["tests"][0]
                output = run_solution(source, [args], 10, local=True)
                self.assertEqual(len(output), 1, case["family"])
                self.assertTrue(bench.same(output[0], expected), case["family"])
        self.assertEqual(seen, set(tasks.CODE_FAMILIES))


    def test_agent_trace_replays_reads_and_exact_writes(self):
        seen = set()
        for cases in self.splits.values():
            for case in cases:
                if case["track"] != "agent" or case["family"] in seen:
                    continue
                seen.add(case["family"])
                row = tasks.build_demonstration(case)
                state = {}
                for index, message in enumerate(row["messages"]):
                    for call in message.get("tool_calls", []):
                        args = json.loads(call["function"]["arguments"])
                        next_message = row["messages"][index + 1]
                        self.assertEqual(next_message["role"], "tool")
                        result = bench.use(case, state, call["function"]["name"], args, None)
                        self.assertEqual(next_message["content"], result)
                self.assertEqual(state, case["goal"])
                self.assertTrue(bench.grade(case, "", state, None))
                wrong = dict(state)
                first_key = next(iter(wrong))
                wrong[first_key] = "CORRUPTED"
                self.assertFalse(bench.grade(case, "", wrong, None))
                missing = dict(state)
                missing.pop(first_key)
                self.assertFalse(bench.grade(case, "", missing, None))
                duplicate_state = {}
                key, value = next(iter(case["goal"].items()))
                self.assertEqual(bench.use(case, duplicate_state, "write", {"key": key, "value": value}, None), "recorded")
                self.assertEqual(bench.use(case, duplicate_state, "write", {"key": key, "value": value}, None), "error: already recorded, cannot be changed")
        self.assertEqual(seen, set(tasks.AGENT_FAMILIES))

    def test_data_validator_allows_twins_but_rejects_leakage_or_duplicates(self):
        def pair(pid, family, track="code"):
            return [
                {"problem_id": pid, "family": family, "track": track, "lang": lang, "index": 0, "messages": [{"role": "user", "content": "task"}, {"role": "assistant", "content": "answer"}], "tools": []}
                for lang in ("en", "vi")
            ]

        rows = {"train": pair("train-1", "train-family"), "dev_cases": pair("dev-1", "dev-family"), "test_cases": pair("test-1", "test-family")}
        self.assertEqual(prepare._validate_rows(rows)["train"]["problems"], 1)
        duplicate = {**rows, "train": rows["train"] + [dict(rows["train"][0])]}
        raw_cases = {
            split: [
                {key: value for key, value in row.items() if key not in {"messages", "tools"}} | {"prompt": "task"}
                for row in pair(f"{split}-case", f"{split}-case-family")
            ]
            for split in ("dev_cases", "test_cases")
        }
        self.assertEqual(prepare._validate_rows({"train": rows["train"], **raw_cases})["test_cases"]["problems"], 1)
        with self.assertRaises(ValueError):
            prepare._validate_rows(duplicate)
        overlap = {**rows, "dev_cases": pair("train-1", "train-family")}
        with self.assertRaises(ValueError):
            prepare._validate_rows(overlap)

    def test_overlength_conversation_is_rejected_without_truncation(self):
        from outer_loop.train_adapter import encode_conversation

        class CharTokenizer:
            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
                rendered = "".join(f"<|im_start|>{m['role']}<|im_sep|>{m.get('content', '')}<|im_end|>" for m in messages)
                return list(range(len(rendered))) if tokenize else rendered

            def __call__(self, text, **kwargs):
                return {"input_ids": list(range(len(text))), "offset_mapping": [(i, i + 1) for i in range(len(text))]}

            def convert_tokens_to_ids(self, token):
                return -1

        row = {"track": "code", "messages": [{"role": "user", "content": "x" * 8200}, {"role": "assistant", "content": "ok"}]}
        with self.assertRaisesRegex(ValueError, "8192"):
            encode_conversation(row, CharTokenizer())

    def test_evaluator_restores_input_order_after_concurrent_completion(self):
        from outer_loop.eval_skill import ordered_results

        rows = [{"number": 2, "track": "math"}, {"number": 1, "track": "code"}]
        cases = [{"track": "code"}, {"track": "math"}]
        self.assertEqual([row["track"] for row in ordered_results(rows, cases)], ["code", "math"])
        with self.assertRaisesRegex(RuntimeError, "unique numbered rows"):
            ordered_results([{"number": 1}, {"number": 1}], cases)

    def test_update_order_preserves_six_six_four_track_mix(self):
        from outer_loop.train_adapter import _ordered_rows

        rows = [{"problem_id": f"{track}-{index}", "track": track, "lang": "en"} for track, count in (("code", 12), ("math", 12), ("agent", 8)) for index in range(count)]
        first = _ordered_rows(rows, 2601)
        second = _ordered_rows(rows, 2601)
        self.assertEqual([row["problem_id"] for row in first], [row["problem_id"] for row in second])
        self.assertEqual(len({row["problem_id"] for row in first}), 32)
        for start in range(0, len(first), 16):
            mix = {track: sum(row["track"] == track for row in first[start : start + 16]) for track in ("code", "math", "agent")}
            self.assertEqual(mix, {"code": 6, "math": 6, "agent": 4})

    def test_external_solution_screen_rejects_dynamic_execution(self):
        self.assertTrue(prepare._solution_allowed("def solve(x):\n    return x + 1\n"))
        self.assertFalse(prepare._solution_allowed("def solve(x):\n    return eval(x)\n"))
        self.assertFalse(prepare._solution_allowed("import os\ndef solve(x):\n    return x\n"))


if __name__ == "__main__":
    unittest.main()
