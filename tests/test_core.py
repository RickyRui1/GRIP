import tempfile
import unittest
from pathlib import Path

from grip_lite.data import _clean_teacher_query, build_dataset, build_sft_records
from grip_lite.deepseek_teacher import DeepSeekTypeCTeacher, extract_refined_query, extract_reflect_teacher_plan, extract_teacher_plan
from grip_lite.evaluate import evaluate_process_records, evaluate_records
from grip_lite.infer import parse_answer, parse_retrieval_query
from grip_lite.reflect import _candidate_plan, derive_reflect_dataset, shape_comparison_query
from grip_lite.retrieval import BM25Retriever
from grip_lite.se_qa import build_se_qa_dataset
from grip_lite.utils import read_json, write_json, write_jsonl, read_jsonl


class GripLiteCoreTest(unittest.TestCase):
    def _config(self, root: Path):
        return {
            "seed": 7,
            "data": {
                "train_size": 8,
                "eval_size": 4,
                "output_dir": str(root / "data"),
                "fallback_to_toy": True,
            },
            "retrieval": {"top_k": 3, "max_retrievals": 2},
            "training": {"output_dir": str(root / "runs")},
            "inference": {"output_dir": str(root / "runs" / "predictions")},
            "evaluation": {"output_dir": str(root / "runs" / "eval")},
        }

    def test_build_toy_dataset_and_retrieve(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = self._config(Path(tmp))
            paths = build_dataset(config, force=True, force_toy=True)
            train = read_jsonl(paths["train_sft"])
            eval_examples = read_jsonl(paths["eval_examples"])
            corpus = read_jsonl(paths["corpus"])
            self.assertGreaterEqual(len(train), 16)
            self.assertEqual(len(eval_examples), 4)
            self.assertTrue(any("[RETRIEVE]" in row["response"] for row in train))
            self.assertTrue(any("[ANSWER]" in row["response"] and "[SOLVED]" in row["response"] for row in train))
            retrieve_2 = [row for row in train if row.get("stage") == "retrieve_2"]
            self.assertTrue(retrieve_2)
            self.assertTrue(all("was designed by" not in row["response"] for row in retrieve_2))
            self.assertTrue(all("was born in" not in row["response"] for row in retrieve_2))

            retriever = BM25Retriever(corpus)
            example = eval_examples[0]
            results = retriever.retrieve(example["question"], top_k=3)
            self.assertEqual(len(results), 3)
            retrieved_ids = {doc["id"] for doc in results}
            self.assertTrue(retrieved_ids & set(example["supporting_doc_ids"]))

    def test_control_token_parsing(self):
        output = "[INTERMEDIARY] Need more. [RETRIEVE] Marina Vale birthplace\n[ANSWER] Lisbon [SOLVED]"
        self.assertEqual(parse_retrieval_query(output, "fallback"), "Marina Vale birthplace")
        self.assertEqual(parse_answer(output), "Lisbon")
        reflected = "[REL_RELEVANT] [SUP_FULL] [INTERMEDIARY] Supporting evidence from Marina Vale gives the answer. [ANSWER] Lisbon [SOLVED]"
        self.assertEqual(parse_answer(reflected), "Lisbon")
        reflected_retrieve = "[REL_RELEVANT] [SUP_PARTIAL] [INTERMEDIARY] Evidence identifies Marina Vale. [RETRIEVE] Marina Vale birthplace"
        self.assertEqual(parse_retrieval_query(reflected_retrieve, "fallback"), "Marina Vale birthplace")
        self.assertEqual(parse_retrieval_query("plain text", "fallback"), None)

    def test_evaluate_records(self):
        corpus = [{"id": "d1", "title": "Person", "text": "Marina Vale was born in Lisbon."}]
        records = [
            {
                "id": "x",
                "question": "Where?",
                "gold_answers": ["Lisbon"],
                "prediction": "Lisbon",
                "mode": "grip",
                "retrieval_count": 1,
                "retrieved_doc_ids": ["d1"],
            }
        ]
        metrics = evaluate_records(records, corpus)
        self.assertEqual(metrics["grip"]["em"], 100.0)
        self.assertEqual(metrics["grip"]["answer_in_context_hit_at_3"], 100.0)

    def test_process_metrics(self):
        examples = [
            {
                "id": "x",
                "question": "Where was the designer born?",
                "gold_answers": ["Lisbon"],
                "supporting_doc_ids": ["d1", "d2"],
            }
        ]
        records = [
            {
                "id": "x",
                "question": "Where was the designer born?",
                "gold_answers": ["Lisbon"],
                "prediction": "Lisbon",
                "mode": "grip",
                "retrieval_count": 2,
                "retrieved_doc_ids": ["d1", "d3", "d4", "d2"],
                "trajectory": [
                    {"mode": "grip", "output": "[INTERMEDIARY] Need evidence [RETRIEVE] designer", "query": "designer", "retrieved_doc_ids": ["d1", "d3", "d4"]},
                    {"mode": "grip", "output": "[INTERMEDIARY] Need birthplace [RETRIEVE] designer birthplace", "query": "designer birthplace", "retrieved_doc_ids": ["d2"]},
                    {"mode": "grip_forced_answer", "output": "[ANSWER] Lisbon [SOLVED]"},
                ],
            }
        ]
        metrics = evaluate_process_records(records, examples)
        self.assertEqual(metrics["grip"]["control_token_valid_rate"], 100.0)
        self.assertEqual(metrics["grip"]["retrieval_trigger_rate"], 100.0)
        self.assertEqual(metrics["grip"]["forced_answer_rate"], 100.0)
        self.assertEqual(metrics["grip"]["first_hop_support_hit_at_3"], 100.0)
        self.assertEqual(metrics["grip"]["second_hop_support_hit_at_3"], 100.0)
        self.assertEqual(metrics["grip"]["query_novelty_rate"], 100.0)

    def test_reflection_process_metrics(self):
        examples = [
            {
                "id": "x",
                "question": "Where was Marina Vale born?",
                "gold_answers": ["Lisbon"],
                "supporting_doc_ids": ["d1"],
            }
        ]
        corpus = [{"id": "d1", "title": "Marina Vale", "text": "Marina Vale was born in Lisbon."}]
        records = [
            {
                "id": "x",
                "question": "Where was Marina Vale born?",
                "gold_answers": ["Lisbon"],
                "prediction": "Lisbon",
                "mode": "grip",
                "retrieval_count": 1,
                "retrieved_doc_ids": ["d1"],
                "trajectory": [
                    {
                        "mode": "grip",
                        "output": "[REL_NOISY] [SUP_NONE] [INTERMEDIARY] Need evidence [RETRIEVE] Marina Vale birthplace",
                        "query": "Marina Vale birthplace",
                        "retrieved_doc_ids": ["d1"],
                    },
                    {
                        "mode": "grip",
                        "evidence_doc_ids": ["d1"],
                        "output": "[REL_RELEVANT] [SUP_FULL] [INTERMEDIARY] Supporting evidence from Marina Vale gives the answer. [ANSWER] Lisbon [SOLVED]",
                    },
                ],
            }
        ]
        metrics = evaluate_process_records(records, examples, corpus)
        self.assertEqual(metrics["grip"]["reflection_token_valid_rate"], 100.0)
        self.assertEqual(metrics["grip"]["reflection_token_attempt_rate"], 100.0)
        self.assertEqual(metrics["grip"]["reflection_required_steps"], 1)
        self.assertEqual(metrics["grip"]["reflection_weak_oracle_agreement_rate"], 100.0)
        self.assertEqual(metrics["grip"]["reflection_action_consistency_rate"], 100.0)
        self.assertEqual(metrics["grip"]["sup_full_answer_rate"], 100.0)

    def test_reflection_process_metrics_penalize_missing_required_token(self):
        examples = [
            {
                "id": "x",
                "question": "Where was Marina Vale born?",
                "gold_answers": ["Lisbon"],
                "supporting_doc_ids": ["d1"],
            }
        ]
        corpus = [{"id": "d1", "title": "Marina Vale", "text": "Marina Vale was born in Lisbon."}]
        records = [
            {
                "id": "x",
                "question": "Where was Marina Vale born?",
                "gold_answers": ["Lisbon"],
                "prediction": "Lisbon",
                "mode": "grip",
                "retrieval_count": 1,
                "retrieved_doc_ids": ["d1"],
                "trajectory": [
                    {
                        "mode": "grip",
                        "output": "[INTERMEDIARY] Need evidence [RETRIEVE] Marina Vale birthplace",
                        "query": "Marina Vale birthplace",
                        "retrieved_doc_ids": ["d1"],
                    },
                    {
                        "mode": "grip",
                        "evidence_doc_ids": ["d1"],
                        "output": "[ANSWER] Lisbon [SOLVED]",
                    },
                ],
            }
        ]
        metrics = evaluate_process_records(records, examples, corpus)
        self.assertEqual(metrics["grip"]["reflection_token_valid_rate"], 0.0)
        self.assertEqual(metrics["grip"]["reflection_token_attempt_rate"], 0.0)
        self.assertEqual(metrics["grip"]["reflection_required_steps"], 1)

    def test_comparison_query_shaping_preserves_candidates(self):
        question = 'Who released the song "With or Without You" first, Jai McDowall or U2?'
        shaped, changed = shape_comparison_query(question, "Jai McDowall song release date")
        self.assertTrue(changed)
        self.assertIn("Jai McDowall", shaped)
        self.assertIn("U2", shaped)
        self.assertIn("With or Without You", shaped)
        compact, compact_changed = shape_comparison_query(question, question)
        self.assertTrue(compact_changed)
        self.assertEqual(compact, "With or Without You Jai McDowall U2 release date")

    def test_answer_only_dataset_has_no_retrieve_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = self._config(Path(tmp))
            config["data"]["sft_mode"] = "answer_only"
            paths = build_dataset(config, force=True, force_toy=True)
            train = read_jsonl(paths["train_sft"])
            self.assertGreater(len(train), 0)
            self.assertTrue(all("[ANSWER]" in row["response"] for row in train))
            self.assertTrue(all("[RETRIEVE]" not in row["response"] for row in train))

    def test_build_se_qa_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = build_se_qa_dataset(Path(tmp) / "se_qa", force=True)
            corpus = read_jsonl(paths["corpus"])
            eval_examples = read_jsonl(paths["eval_examples"])
            self.assertGreaterEqual(len(corpus), 10)
            self.assertGreaterEqual(len(eval_examples), 15)
            self.assertTrue(all("task_type" in row for row in eval_examples))
            self.assertTrue(all("gold_answers" in row for row in eval_examples))
            self.assertTrue({"direct", "single_hop", "multi_hop", "insufficient"} <= {row["task_type"] for row in eval_examples})

    def test_build_professional_se_qa_v2_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = build_se_qa_dataset(Path(tmp) / "se_qa_v2", force=True, version="professional_v2")
            corpus = read_jsonl(paths["corpus"])
            eval_examples = read_jsonl(paths["eval_examples"])
            self.assertGreaterEqual(len(corpus), 25)
            self.assertGreaterEqual(len(eval_examples), 50)
            required_types = {
                "bug_localization",
                "config_debugging",
                "test_failure_triage",
                "api_usage",
                "dependency_security",
                "multi_file_reasoning",
                "release_ci",
                "insufficient_evidence",
            }
            self.assertTrue(required_types <= {row["task_type"] for row in eval_examples})
            self.assertTrue(all("Scenario:" in row["question"] and "Task:" in row["question"] for row in eval_examples))
            self.assertTrue(all("artifact_types" in row and "difficulty" in row and "expected_evidence" in row for row in eval_examples))
            insufficient = [row for row in eval_examples if row["task_type"] == "insufficient_evidence"]
            self.assertTrue(insufficient)
            self.assertTrue(all(not row["supporting_doc_ids"] for row in insufficient))

    def test_hardhop_dataset_adds_bm25_evidence_records(self):
        examples = [
            {
                "id": "x",
                "question": "What city did the designer of Aurelia Station come from?",
                "answer": "Lisbon",
                "supporting_doc_ids": ["d1", "d2"],
                "split": "train",
            }
        ]
        docs = [
            {"id": "d1", "title": "Aurelia Station", "text": "Aurelia Station was designed by Marina Vale.", "split": "train"},
            {"id": "d2", "title": "Marina Vale", "text": "Marina Vale was born in Lisbon.", "split": "train"},
            {"id": "d3", "title": "Aurelia city guide", "text": "Aurelia Station city city city guide without the answer.", "split": "train"},
            {"id": "d4", "title": "Designer notes", "text": "designer station city notes without the answer.", "split": "train"},
        ]
        records = build_sft_records(examples, docs, sft_mode="grip_hardhop", hardhop_top_k=1, hardhop_max_records=2)
        hard = [row for row in records if row.get("stage") == "hard_retrieve_2"]
        self.assertEqual(len(hard), 1)
        self.assertIn("[RETRIEVE]", hard[0]["response"])
        self.assertTrue("Marina Vale" in hard[0]["response"] or "Aurelia Station" in hard[0]["response"])
        self.assertIn("[1]", hard[0]["prompt"])

    def test_paper_mini_balances_refine_and_answer_records(self):
        examples = [
            {
                "id": "sufficient",
                "question": "Where was Marina Vale born?",
                "answer": "Lisbon",
                "supporting_doc_ids": ["d2"],
                "split": "train",
            },
            {
                "id": "needs_refine",
                "question": "What city did the designer of Aurelia Station come from?",
                "answer": "Lisbon",
                "supporting_doc_ids": ["d1", "d2"],
                "split": "train",
            },
        ]
        docs = [
            {"id": "d1", "title": "Aurelia Station", "text": "Aurelia Station was designed by Marina Vale.", "split": "train"},
            {"id": "d2", "title": "Marina Vale", "text": "Marina Vale was born in Lisbon.", "split": "train"},
            {"id": "d3", "title": "Aurelia guide", "text": "Aurelia Station city guide without birthplace details.", "split": "train"},
        ]
        audit: list[dict] = []
        records = build_sft_records(
            examples,
            docs,
            sft_mode="paper_mini",
            hardhop_top_k=1,
            teacher_enabled=False,
            audit_records=audit,
        )
        stages = {row["stage"] for row in records}
        self.assertIn("retrieve_1", stages)
        self.assertIn("answer_sufficient", stages)
        self.assertIn("refine_query", stages)
        self.assertTrue({"answer_after_refine", "answer_support"} & stages)
        self.assertTrue(audit)

    def test_teacher_query_cleaning_rejects_leakage_and_long_queries(self):
        self.assertEqual(_clean_teacher_query("Refined query: Marina Vale birthplace city source", "Lisbon"), "Marina Vale birthplace city source")
        self.assertEqual(_clean_teacher_query("Refined query: Marina Vale Lisbon birthplace city", "Lisbon"), "")
        self.assertEqual(_clean_teacher_query("one two three", ""), "")
        self.assertEqual(_clean_teacher_query("one two three four five six seven eight nine ten eleven twelve thirteen", ""), "")

    def test_deepseek_teacher_mock_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "teacher_cache.jsonl"
            teacher = DeepSeekTypeCTeacher(mock=True)
            task = {
                "source_id": "x",
                "question": "What city was the designer of Aurelia Station born in?",
                "answer": "Lisbon",
                "first_doc_ids": ["d1"],
                "rule_query": "Marina Vale birthplace city",
            }
            first = teacher.generate_batch([dict(task)], cache_path=cache_path)
            second = teacher.generate_batch([dict(task)], cache_path=cache_path)
            self.assertEqual(len(first), 1)
            self.assertEqual(len(second), 1)
            self.assertEqual(len(read_jsonl(cache_path)), 1)
            self.assertEqual(extract_refined_query('{"refined_query": "Marina Vale birthplace city"}'), "Marina Vale birthplace city")
            plan = extract_teacher_plan(
                '{"intermediary":"Need Marina Vale birthplace.",'
                '"bridge_entity":"Marina Vale","missing_target":"birthplace",'
                '"refined_query":"Marina Vale birthplace city"}'
            )
            self.assertEqual(plan["bridge_entity"], "Marina Vale")
            self.assertEqual(plan["refined_query"], "Marina Vale birthplace city")

    def test_paper_mini_v2_toy_dataset_with_mock_teacher(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = self._config(Path(tmp))
            config["data"]["sft_mode"] = "paper_mini_v2"
            config["data"]["deepseek_enabled"] = True
            config["data"]["deepseek_mock"] = True
            config["data"]["teacher_max_records"] = 4
            paths = build_dataset(config, force=True, force_toy=True)
            train = read_jsonl(paths["train_sft"])
            corpus = read_jsonl(paths["corpus"])
            stages = {row["stage"] for row in train}
            self.assertIn("retrieve_1", stages)
            self.assertIn("refine_query", stages)
            self.assertTrue({"answer_after_refine", "answer_support", "answer_sufficient"} & stages)
            self.assertEqual(len({doc["id"] for doc in corpus}), len(corpus))
            self.assertTrue((Path(tmp) / "data" / "deepseek_teacher_audit.jsonl").exists())

    def test_paper_faithful_lite_toy_dataset_with_mock_teacher(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = self._config(Path(tmp))
            config["data"]["sft_mode"] = "paper_faithful_lite"
            config["data"]["deepseek_enabled"] = True
            config["data"]["deepseek_mock"] = True
            config["data"]["teacher_max_records"] = 4
            config["data"]["paper_direct_enabled"] = True
            config["data"]["paper_direct_mock"] = True
            config["data"]["paper_direct_max_records"] = 1
            paths = build_dataset(config, force=True, force_toy=True)
            train = read_jsonl(paths["train_sft"])
            stages = {row["stage"] for row in train}
            self.assertIn("type_b_retrieve", stages)
            self.assertIn("type_c_refine", stages)
            self.assertIn("type_d_answer", stages)
            self.assertTrue((Path(tmp) / "data" / "type_audit.jsonl").exists())
            self.assertTrue((Path(tmp) / "data" / "type_distribution.json").exists())
            audit = read_jsonl(Path(tmp) / "data" / "type_audit.jsonl")
            type_b_audit = [row for row in audit if row.get("assigned_type") == "B"]
            self.assertTrue(type_b_audit)
            self.assertTrue(any("backbone answer suggests" in row.get("cleaned_intermediary", "").lower() for row in type_b_audit))
            type_c = [row for row in train if row.get("stage") == "type_c_refine"]
            self.assertTrue(type_c)
            self.assertTrue(all("retrieve more focused evidence for" not in row["response"] for row in type_c))
            type_c_audit = [row for row in audit if row.get("assigned_type") == "C"]
            self.assertTrue(type_c_audit)
            self.assertTrue(all("bridge_entity_in_query" in row for row in type_c_audit))
            self.assertTrue(all("valid_structured_teacher" in row for row in type_c_audit))
            type_d = [row for row in train if row.get("stage") == "type_d_answer"]
            self.assertTrue(type_d)
            self.assertTrue(any("[1]" in row["prompt"] for row in type_d))

    def test_paper_faithful_lite_mixed_uses_same_type_constructor(self):
        examples = [
            {
                "id": "mix_needs_refine",
                "question": "What city did the designer of Aurelia Station come from?",
                "answer": "Lisbon",
                "supporting_doc_ids": ["d1", "d2"],
                "supporting_titles": ["Aurelia Station", "Marina Vale"],
                "split": "train",
            },
            {
                "id": "mix_sufficient",
                "question": "Where was Marina Vale born?",
                "answer": "Lisbon",
                "supporting_doc_ids": ["d2"],
                "supporting_titles": ["Marina Vale"],
                "split": "train",
            },
        ]
        docs = [
            {"id": "d1", "title": "Aurelia Station", "text": "Aurelia Station was designed by Marina Vale.", "split": "train"},
            {"id": "d2", "title": "Marina Vale", "text": "Marina Vale was born in Lisbon.", "split": "train"},
            {"id": "d3", "title": "Noise", "text": "Aurelia city guide without birthplace details.", "split": "train"},
        ]
        audit: list[dict] = []
        records = build_sft_records(
            examples,
            docs,
            sft_mode="paper_faithful_lite_mixed",
            hardhop_top_k=1,
            deepseek_enabled=True,
            deepseek_mock=True,
            teacher_max_records=4,
            paper_direct_enabled=True,
            paper_direct_mock=True,
            paper_direct_max_records=1,
            audit_records=audit,
        )
        stages = {row["stage"] for row in records}
        self.assertIn("type_b_retrieve", stages)
        self.assertIn("type_c_refine", stages)
        self.assertIn("type_d_answer", stages)
        self.assertTrue(any(row.get("assigned_type") == "C" for row in audit))

    def test_derive_reflect_dataset_from_paper_faithful_lite(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = self._config(Path(tmp))
            config["data"]["sft_mode"] = "paper_faithful_lite"
            config["data"]["deepseek_enabled"] = True
            config["data"]["deepseek_mock"] = True
            config["data"]["teacher_max_records"] = 4
            config["data"]["paper_direct_enabled"] = True
            config["data"]["paper_direct_mock"] = True
            config["data"]["paper_direct_max_records"] = 1
            source_paths = build_dataset(config, force=True, force_toy=True)
            reflect_dir = Path(tmp) / "reflect"
            paths = derive_reflect_dataset(Path(source_paths["train_sft"]).parent, reflect_dir, force=True)
            train = read_jsonl(paths["train_sft"])
            reflected = [row for row in train if row.get("reflection_tokens")]
            self.assertTrue(reflected)
            self.assertTrue(any("[REL_RELEVANT]" in row["response"] and "[SUP_FULL]" in row["response"] for row in reflected))
            self.assertTrue(any("[REL_NOISY]" in row["response"] or "[SUP_PARTIAL]" in row["response"] for row in reflected))
            self.assertTrue(any("[REL_RELEVANT] [SUP_FULL] [ANSWER]" in row["response"] for row in reflected if "[SUP_FULL]" in row["response"]))
            self.assertTrue(all("GRIP-Reflect Lite" in row["prompt"] for row in train if row.get("assigned_type") in {"C", "D"}))
            self.assertTrue(all(not row.get("reflection_tokens") for row in train if row.get("assigned_type") in {"A", "B"}))
            self.assertTrue(set(read_json(paths["report"])["public_stage_names"]) <= {"type_a_answer", "type_b_retrieve", "type_c_refine", "type_d_answer"})
            report = read_jsonl(reflect_dir / "reflect_audit.jsonl")
            self.assertTrue(report)

    def test_reflect_strict_full_rejects_noisy_answer_only_doc(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            source.mkdir()
            train = [
                {
                    "id": "x:type_d_answer",
                    "source_id": "x",
                    "stage": "type_d_answer",
                    "assigned_type": "D",
                    "question": "Where was Marina Vale born?",
                    "answer": "Lisbon",
                    "prompt": "You are GRIP-Lite, a question-answering model with self-triggered retrieval planning.\n\nQuestion: Where was Marina Vale born?\nEvidence:\n[1] Noise: Lisbon is a city.\n\nNext output:",
                    "response": "[ANSWER] Lisbon [SOLVED]",
                    "retrieved_doc_ids": ["noise"],
                    "gold_doc_ids": ["support"],
                }
            ]
            corpus = [
                {"id": "noise", "title": "Noise", "text": "Lisbon is a city.", "split": "train"},
                {"id": "support", "title": "Marina Vale", "text": "Marina Vale was born in Porto.", "split": "train"},
            ]
            write_jsonl(source / "train_sft.jsonl", train)
            write_jsonl(source / "eval_examples.jsonl", [])
            write_jsonl(source / "corpus.jsonl", corpus)
            write_json(source / "data_report.json", {"sft_mode": "paper_faithful_lite"})
            paths = derive_reflect_dataset(source, Path(tmp) / "reflect", force=True)
            reflected = read_jsonl(paths["train_sft"])
            self.assertTrue(reflected)
            self.assertTrue(all("[SUP_FULL]" not in row["response"] for row in reflected))
            self.assertTrue(all("[RETRIEVE]" in row["response"] for row in reflected))
            self.assertTrue(any("[REL_NOISY]" in row["response"] and "[SUP_NONE]" in row["response"] for row in reflected))

    def test_reflect_comparison_single_candidate_support_is_not_full(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            source.mkdir()
            train = [
                {
                    "id": "x:type_d_answer",
                    "source_id": "x",
                    "stage": "type_d_answer",
                    "assigned_type": "D",
                    "question": "Which writer died later, Agatha Christie or Clement Greenberg?",
                    "answer": "Clement Greenberg",
                    "prompt": "You are GRIP-Lite, a question-answering model with self-triggered retrieval planning.\n\nQuestion: Which writer died later, Agatha Christie or Clement Greenberg?\nEvidence:\n[1] Clement Greenberg: Clement Greenberg died in 1994.\n\nNext output:",
                    "response": "[ANSWER] Clement Greenberg [SOLVED]",
                    "retrieved_doc_ids": ["greenberg"],
                    "gold_doc_ids": ["greenberg", "christie"],
                }
            ]
            corpus = [
                {"id": "greenberg", "title": "Clement Greenberg", "text": "Clement Greenberg died in 1994.", "split": "train"},
                {"id": "christie", "title": "Agatha Christie", "text": "Agatha Christie died in 1976.", "split": "train"},
            ]
            write_jsonl(source / "train_sft.jsonl", train)
            write_jsonl(source / "eval_examples.jsonl", [])
            write_jsonl(source / "corpus.jsonl", corpus)
            write_json(source / "data_report.json", {"sft_mode": "paper_faithful_lite"})
            paths = derive_reflect_dataset(source, Path(tmp) / "reflect", force=True)
            reflected = read_jsonl(paths["train_sft"])
            self.assertIn("[REL_RELEVANT]", reflected[0]["response"])
            self.assertIn("[SUP_PARTIAL]", reflected[0]["response"])
            self.assertIn("[RETRIEVE]", reflected[0]["response"])
            self.assertNotIn("[SUP_FULL]", reflected[0]["response"])

    def test_reflect_type_a_preserves_direct_answer(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            source.mkdir()
            train = [
                {
                    "id": "x:type_a_answer",
                    "source_id": "x",
                    "stage": "type_a_answer",
                    "assigned_type": "A",
                    "question": "Were both Gabriela Mistral and G. K. Chesterton authors?",
                    "answer": "yes",
                    "prompt": "You are GRIP-Lite, a question-answering model with self-triggered retrieval planning.\n\nQuestion: Were both Gabriela Mistral and G. K. Chesterton authors?\nEvidence:\nNone\n\nNext output:",
                    "response": "[ANSWER] yes [SOLVED]",
                }
            ]
            write_jsonl(source / "train_sft.jsonl", train)
            write_jsonl(source / "eval_examples.jsonl", [])
            write_jsonl(source / "corpus.jsonl", [{"id": "d", "title": "Unused", "text": "Unused.", "split": "train"}])
            write_json(source / "data_report.json", {"sft_mode": "paper_faithful_lite"})
            paths = derive_reflect_dataset(source, Path(tmp) / "reflect", force=True)
            reflected = read_jsonl(paths["train_sft"])
            self.assertEqual(reflected[0]["response"], "[ANSWER] yes [SOLVED]")
            self.assertFalse(reflected[0].get("reflection_tokens"))
            self.assertNotIn("[RETRIEVE]", reflected[0]["response"])

    def test_reflect_type_b_query_removes_wrong_direct_answer_and_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            source.mkdir()
            train = [
                {
                    "id": "x:type_b_retrieve",
                    "source_id": "x",
                    "stage": "type_b_retrieve",
                    "assigned_type": "B",
                    "question": "Which airport is located in Maine, Sacramento International Airport or Knox County Regional Airport?",
                    "answer": "Knox County Regional Airport",
                    "prompt": "You are GRIP-Lite, a question-answering model with self-triggered retrieval planning.\n\nQuestion: Which airport is located in Maine, Sacramento International Airport or Knox County Regional Airport?\nEvidence:\nNone\n\nNext output:",
                    "response": "[INTERMEDIARY] The backbone answer suggests Sacramento International Airport, but the question still needs evidence verification. [RETRIEVE] Knox County Regional Airport airport located Maine Sacramento International Airport Knox County Regional Airport",
                    "backbone_direct_answer": "Sacramento International Airport",
                }
            ]
            write_jsonl(source / "train_sft.jsonl", train)
            write_jsonl(source / "eval_examples.jsonl", [])
            write_jsonl(source / "corpus.jsonl", [{"id": "d", "title": "Unused", "text": "Unused.", "split": "train"}])
            write_json(source / "data_report.json", {"sft_mode": "paper_faithful_lite"})
            paths = derive_reflect_dataset(source, Path(tmp) / "reflect", force=True)
            reflected = read_jsonl(paths["train_sft"])
            query = parse_retrieval_query(reflected[0]["response"], reflected[0]["question"])
            self.assertNotIn("Sacramento International Airport", query)
            self.assertEqual(query, "Knox County Regional Airport located Maine")

    def test_reflect_candidate_plan_allows_relevant_none(self):
        docs = [{"id": "noise", "title": "Aurelia Station", "text": "Aurelia Station is a railway station."}]
        plan = _candidate_plan(
            {
                "status": "ok",
                "relevance_label": "relevant",
                "support_label": "none",
                "intermediary": "The evidence is about Aurelia Station but does not identify the designer.",
                "refined_query": "Aurelia Station designer",
            },
            "Lisbon",
            "What city was the designer of Aurelia Station born in?",
            docs,
            {"support"},
            "relevant",
            "none",
            "Current evidence is on-topic but lacks the answer-supporting fact.",
            "Aurelia Station designer",
        )
        self.assertEqual(plan["relevance"], "relevant")
        self.assertEqual(plan["support"], "none")
        self.assertEqual(plan["tokens"], ["[REL_RELEVANT]", "[SUP_NONE]"])

    def test_reflect_relevant_none_type_c_is_upsampled(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            source.mkdir()
            train = [
                {
                    "id": "x:type_c_refine",
                    "source_id": "x",
                    "stage": "type_c_refine",
                    "assigned_type": "C",
                    "question": "What city was the designer of Aurelia Station born in?",
                    "answer": "Lisbon",
                    "prompt": "You are GRIP-Lite, a question-answering model with self-triggered retrieval planning.\n\nQuestion: What city was the designer of Aurelia Station born in?\nEvidence:\n[1] Aurelia Station: Aurelia Station is a railway station.\n\nNext output:",
                    "response": "[INTERMEDIARY] Need designer birthplace. [RETRIEVE] Aurelia Station designer birthplace",
                    "retrieved_doc_ids": ["station"],
                    "gold_doc_ids": ["designer"],
                    "refined_query": "Aurelia Station designer birthplace",
                }
            ]
            corpus = [
                {"id": "station", "title": "Aurelia Station", "text": "Aurelia Station is a railway station.", "split": "train"},
                {"id": "designer", "title": "Marina Vale", "text": "Marina Vale was born in Lisbon.", "split": "train"},
            ]
            write_jsonl(source / "train_sft.jsonl", train)
            write_jsonl(source / "eval_examples.jsonl", [])
            write_jsonl(source / "corpus.jsonl", corpus)
            write_json(source / "data_report.json", {"sft_mode": "paper_faithful_lite"})
            paths = derive_reflect_dataset(source, Path(tmp) / "reflect", force=True)
            reflected = read_jsonl(paths["train_sft"])
            type_c_rows = [row for row in reflected if row.get("stage") == "type_c_refine"]
            self.assertEqual(len(type_c_rows), 2)
            self.assertTrue(all(row.get("reflection_label") == "relevant_none" for row in type_c_rows))
            self.assertTrue(any(row.get("upsampled") for row in type_c_rows))

    def test_reflect_ablation_hygiene_has_no_tokens_no_upsample_no_teacher(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            source.mkdir()
            train = [
                {
                    "id": "x:type_c_refine",
                    "source_id": "x",
                    "stage": "type_c_refine",
                    "assigned_type": "C",
                    "question": "What city was the designer of Aurelia Station born in?",
                    "answer": "Lisbon",
                    "prompt": "You are GRIP-Lite, a question-answering model with self-triggered retrieval planning.\n\nQuestion: What city was the designer of Aurelia Station born in?\nEvidence:\n[1] Aurelia Station: Aurelia Station is a railway station.\n\nNext output:",
                    "response": "[INTERMEDIARY] Need designer birthplace. [RETRIEVE] Aurelia Station designer birthplace",
                    "retrieved_doc_ids": ["station"],
                    "gold_doc_ids": ["designer"],
                    "refined_query": "Aurelia Station designer birthplace",
                }
            ]
            corpus = [
                {"id": "station", "title": "Aurelia Station", "text": "Aurelia Station is a railway station.", "split": "train"},
                {"id": "designer", "title": "Marina Vale", "text": "Marina Vale was born in Lisbon.", "split": "train"},
            ]
            write_jsonl(source / "train_sft.jsonl", train)
            write_jsonl(source / "eval_examples.jsonl", [])
            write_jsonl(source / "corpus.jsonl", corpus)
            write_json(source / "data_report.json", {"sft_mode": "paper_faithful_lite"})
            paths = derive_reflect_dataset(source, Path(tmp) / "reflect", force=True, ablation_mode="hygiene_only", teacher_enabled=True, teacher_mock=True)
            reflected = read_jsonl(paths["train_sft"])
            report = read_json(paths["report"])
            self.assertEqual(len([row for row in reflected if row.get("stage") == "type_c_refine"]), 1)
            self.assertFalse(any(row.get("reflection_tokens") for row in reflected))
            self.assertFalse(any("[REL_" in row["response"] or "[SUP_" in row["response"] for row in reflected))
            self.assertEqual(report["upsampled_refine_records"], 0)
            self.assertEqual(report["c1_teacher_called"], 0)
            self.assertFalse(report["use_reflection_tokens"])
            self.assertFalse(report["use_teacher"])

    def test_reflect_ablation_teacher_no_reflect_calls_teacher_without_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            source.mkdir()
            train = [
                {
                    "id": "x:type_c_refine",
                    "source_id": "x",
                    "stage": "type_c_refine",
                    "assigned_type": "C",
                    "question": "What city was the designer of Aurelia Station born in?",
                    "answer": "Lisbon",
                    "prompt": "You are GRIP-Lite, a question-answering model with self-triggered retrieval planning.\n\nQuestion: What city was the designer of Aurelia Station born in?\nEvidence:\n[1] Aurelia Station: Aurelia Station was designed by Marina Vale.\n\nNext output:",
                    "response": "[INTERMEDIARY] Need Marina Vale birthplace. [RETRIEVE] designer birthplace",
                    "retrieved_doc_ids": ["bridge"],
                    "gold_doc_ids": ["bridge", "answer"],
                    "refined_query": "designer birthplace",
                }
            ]
            corpus = [
                {"id": "bridge", "title": "Aurelia Station", "text": "Aurelia Station was designed by Marina Vale.", "split": "train"},
                {"id": "answer", "title": "Marina Vale", "text": "Marina Vale was born in Lisbon.", "split": "train"},
            ]
            write_jsonl(source / "train_sft.jsonl", train)
            write_jsonl(source / "eval_examples.jsonl", [])
            write_jsonl(source / "corpus.jsonl", corpus)
            write_json(source / "data_report.json", {"sft_mode": "paper_faithful_lite"})
            paths = derive_reflect_dataset(source, Path(tmp) / "reflect", force=True, ablation_mode="teacher_no_reflect", teacher_enabled=True, teacher_mock=True, teacher_max_records=4)
            reflected = read_jsonl(paths["train_sft"])
            report = read_json(paths["report"])
            self.assertTrue(report["use_teacher"])
            self.assertEqual(report["c1_teacher_called"], 1)
            self.assertFalse(report["use_reflection_tokens"])
            self.assertFalse(any(row.get("reflection_tokens") for row in reflected))
            self.assertTrue(all("[REL_" not in row["response"] and "[SUP_" not in row["response"] for row in reflected))

    def test_reflect_ablation_reflect_no_teacher_has_tokens_without_teacher_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            source.mkdir()
            train = [
                {
                    "id": "x:type_c_refine",
                    "source_id": "x",
                    "stage": "type_c_refine",
                    "assigned_type": "C",
                    "question": "What city was the designer of Aurelia Station born in?",
                    "answer": "Lisbon",
                    "prompt": "You are GRIP-Lite, a question-answering model with self-triggered retrieval planning.\n\nQuestion: What city was the designer of Aurelia Station born in?\nEvidence:\n[1] Aurelia Station: Aurelia Station is a railway station.\n\nNext output:",
                    "response": "[INTERMEDIARY] Need designer birthplace. [RETRIEVE] Aurelia Station designer birthplace",
                    "retrieved_doc_ids": ["station"],
                    "gold_doc_ids": ["designer"],
                    "refined_query": "Aurelia Station designer birthplace",
                }
            ]
            corpus = [
                {"id": "station", "title": "Aurelia Station", "text": "Aurelia Station is a railway station.", "split": "train"},
                {"id": "designer", "title": "Marina Vale", "text": "Marina Vale was born in Lisbon.", "split": "train"},
            ]
            write_jsonl(source / "train_sft.jsonl", train)
            write_jsonl(source / "eval_examples.jsonl", [])
            write_jsonl(source / "corpus.jsonl", corpus)
            write_json(source / "data_report.json", {"sft_mode": "paper_faithful_lite"})
            paths = derive_reflect_dataset(source, Path(tmp) / "reflect", force=True, ablation_mode="reflect_no_teacher", teacher_enabled=True, teacher_mock=True)
            reflected = read_jsonl(paths["train_sft"])
            report = read_json(paths["report"])
            self.assertTrue(any(row.get("reflection_tokens") for row in reflected))
            self.assertTrue(any("[REL_" in row["response"] and "[SUP_" in row["response"] for row in reflected))
            self.assertFalse(report["use_teacher"])
            self.assertEqual(report["c1_teacher_called"], 0)

    def test_reflect_c_v8_teacher_prompt_only_plans_query(self):
        teacher = DeepSeekTypeCTeacher(mock=True)
        prompt = teacher._prompt(
            {
                "reflect_c_v8": True,
                "question": "What city was the designer of Aurelia Station born in?",
                "current_docs": [{"title": "Aurelia Station", "text": "Aurelia Station was designed by Marina Vale."}],
                "rule_query": "Marina Vale birthplace",
            }
        )
        self.assertIn("Do not answer the question", prompt)
        self.assertIn("intermediary", prompt)
        self.assertIn("search_query", prompt)
        self.assertNotIn("answer_span", prompt)
        self.assertNotIn("should_stop", prompt)
        self.assertNotIn("relevance_label", prompt)

    def test_reflect_type_c_prefers_audit_bridge_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            source.mkdir()
            train = [
                {
                    "id": "x:type_c_refine",
                    "source_id": "x",
                    "stage": "type_c_refine",
                    "assigned_type": "C",
                    "question": "What city was the designer of Aurelia Station born in?",
                    "answer": "Lisbon",
                    "prompt": "You are GRIP-Lite, a question-answering model with self-triggered retrieval planning.\n\nQuestion: What city was the designer of Aurelia Station born in?\nEvidence:\n[1] Aurelia Station: Aurelia Station was designed by Marina Vale.\n\nNext output:",
                    "response": "[INTERMEDIARY] Need Marina Vale birthplace. [RETRIEVE] designer birthplace",
                    "retrieved_doc_ids": ["bridge"],
                    "gold_doc_ids": ["bridge", "answer"],
                    "refined_query": "designer birthplace",
                }
            ]
            corpus = [
                {"id": "bridge", "title": "Aurelia Station", "text": "Aurelia Station was designed by Marina Vale.", "split": "train"},
                {"id": "answer", "title": "Marina Vale", "text": "Marina Vale was born in Lisbon.", "split": "train"},
            ]
            audit = [
                {
                    "source_id": "x",
                    "assigned_type": "C",
                    "bridge_valid": True,
                    "bridge_entity": "Marina Vale",
                    "missing_target": "birthplace",
                    "selected_query": "Marina Vale birthplace city",
                }
            ]
            write_jsonl(source / "train_sft.jsonl", train)
            write_jsonl(source / "eval_examples.jsonl", [])
            write_jsonl(source / "corpus.jsonl", corpus)
            write_jsonl(source / "type_audit.jsonl", audit)
            write_json(source / "data_report.json", {"sft_mode": "paper_faithful_lite"})
            paths = derive_reflect_dataset(source, Path(tmp) / "reflect", force=True)
            reflected = read_jsonl(paths["train_sft"])
            type_c_rows = [row for row in reflected if row.get("stage") == "type_c_refine"]
            self.assertTrue(type_c_rows)
            first = type_c_rows[0]["response"]
            self.assertIn("[REL_RELEVANT]", first)
            self.assertIn("[SUP_PARTIAL]", first)
            self.assertIn("Evidence identifies Marina Vale, but still needs birthplace.", first)
            self.assertIn("[RETRIEVE] Marina Vale birthplace city", first)
            self.assertFalse(any(row.get("stage") == "type_d_answer_after_c1" for row in reflected))

    def test_reflect_keeps_second_refine_folded_out_of_public_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            source.mkdir()
            train = [
                {
                    "id": "x:type_c_refine",
                    "source_id": "x",
                    "stage": "type_c_refine",
                    "assigned_type": "C",
                    "question": "What city was the designer of Aurelia Station born in?",
                    "answer": "Lisbon",
                    "prompt": "You are GRIP-Lite, a question-answering model with self-triggered retrieval planning.\n\nQuestion: What city was the designer of Aurelia Station born in?\nEvidence:\n[1] Aurelia Station: Aurelia Station was designed by Marina Vale.\n\nNext output:",
                    "response": "[INTERMEDIARY] Need Marina Vale birthplace. [RETRIEVE] unrelated archive",
                    "retrieved_doc_ids": ["bridge"],
                    "gold_doc_ids": ["bridge", "answer"],
                    "refined_query": "unrelated archive",
                }
            ]
            corpus = [
                {"id": "bridge", "title": "Aurelia Station", "text": "Aurelia Station was designed by Marina Vale.", "split": "train"},
                {"id": "noise1", "title": "Unrelated archive", "text": "Unrelated archive archive archive without birthplace.", "split": "train"},
                {"id": "noise2", "title": "Archive notes", "text": "Archive notes about stations and designers without the city.", "split": "train"},
                {"id": "noise3", "title": "Birthplace archive", "text": "Birthplace archive index without Marina details.", "split": "train"},
                {"id": "answer", "title": "Hidden Bio", "text": "Marina Vale was born in Lisbon.", "split": "train"},
            ]
            audit = [
                {
                    "source_id": "x",
                    "assigned_type": "C",
                    "bridge_valid": True,
                    "bridge_entity": "Marina Vale",
                    "missing_target": "birthplace",
                    "selected_query": "unrelated archive",
                }
            ]
            write_jsonl(source / "train_sft.jsonl", train)
            write_jsonl(source / "eval_examples.jsonl", [])
            write_jsonl(source / "corpus.jsonl", corpus)
            write_jsonl(source / "type_audit.jsonl", audit)
            write_json(source / "data_report.json", {"sft_mode": "paper_faithful_lite"})
            paths = derive_reflect_dataset(source, Path(tmp) / "reflect", force=True, teacher_enabled=False)
            reflected = read_jsonl(paths["train_sft"])
            self.assertFalse(any(row.get("stage") == "type_c2_refine" for row in reflected))
            self.assertFalse(any(row.get("stage") == "type_d_answer_after_c2" for row in reflected))
            self.assertTrue(any(row.get("stage") == "type_c_refine" for row in reflected))

    def test_reflect_teacher_leakage_falls_back_to_rule_query(self):
        docs = [{"id": "bridge", "title": "Aurelia Station", "text": "Aurelia Station was designed by Marina Vale."}]
        plan = _candidate_plan(
            {
                "status": "ok",
                "relevance_label": "relevant",
                "support_label": "partial",
                "intermediary": "The answer is Lisbon.",
                "refined_query": "Lisbon birthplace Marina Vale",
            },
            "Lisbon",
            "What city was the designer of Aurelia Station born in?",
            docs,
            {"bridge", "answer"},
            "relevant",
            "partial",
            "Evidence identifies Marina Vale, but still needs birthplace.",
            "Marina Vale birthplace city",
        )
        self.assertEqual(plan["query"], "Marina Vale birthplace city")
        self.assertEqual(plan["intermediary"], "Evidence identifies Marina Vale, but still needs birthplace.")
        self.assertTrue(plan["teacher_query_leaked"])

    def test_reflect_teacher_field_level_fallback_keeps_clean_intermediary(self):
        docs = [{"id": "bridge", "title": "Aurelia Station", "text": "Aurelia Station was designed by Marina Vale."}]
        plan = _candidate_plan(
            {
                "status": "ok",
                "relevance_label": "relevant",
                "support_label": "partial",
                "intermediary": "Evidence identifies Marina Vale as the designer, but still needs her birthplace.",
                "search_query": "Lisbon Marina Vale birthplace",
            },
            "Lisbon",
            "What city was the designer of Aurelia Station born in?",
            docs,
            {"bridge", "answer"},
            "relevant",
            "partial",
            "Fallback intermediary.",
            "Marina Vale birthplace city",
        )
        self.assertEqual(plan["query"], "Marina Vale birthplace city")
        self.assertIn("Marina Vale as the designer", plan["intermediary"])
        self.assertTrue(plan["teacher_query_leaked"])
        self.assertTrue(plan["teacher_used"])

    def test_reflect_answer_span_must_be_support_grounded(self):
        docs = [
            {"id": "support", "title": "Marina Vale", "text": "Marina Vale was born in Lisbon."},
            {"id": "noise", "title": "Noise", "text": "Porto appears in a distractor."},
        ]
        plan = _candidate_plan(
            {
                "status": "ok",
                "relevance_label": "relevant",
                "support_label": "full",
                "should_stop": "true",
                "intermediary": "The support evidence states Marina Vale was born in Lisbon.",
                "answer_span": "Lisbon",
            },
            "Lisbon",
            "Where was Marina Vale born?",
            docs,
            {"support"},
            "relevant",
            "full",
            "Fallback intermediary.",
            "Marina Vale birthplace",
        )
        self.assertTrue(plan["answer_span_supported"])
        self.assertEqual(plan["support"], "full")

        bad = _candidate_plan(
            {
                "status": "ok",
                "relevance_label": "relevant",
                "support_label": "full",
                "should_stop": "true",
                "intermediary": "The support evidence states Marina Vale was born in Lisbon.",
                "answer_span": "Porto",
            },
            "Lisbon",
            "Where was Marina Vale born?",
            docs,
            {"support"},
            "relevant",
            "full",
            "Fallback intermediary.",
            "Marina Vale birthplace",
        )
        self.assertFalse(bad["answer_span_supported"])

    def test_reflect_type_c_full_evidence_stops_instead_of_refining(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            source.mkdir()
            train = [
                {
                    "id": "x:type_c_refine",
                    "source_id": "x",
                    "stage": "type_c_refine",
                    "assigned_type": "C",
                    "question": "Victor Varnada directed Twisted Fortune, which starred which brother of Eddie Murphy?",
                    "answer": "Charlie Murphy",
                    "prompt": "You are GRIP-Lite, a question-answering model with self-triggered retrieval planning.\n\nQuestion: Victor Varnada directed Twisted Fortune, which starred which brother of Eddie Murphy?\nEvidence:\n[1] Twisted Fortune: Charlie Murphy played the crook.\n[2] Charlie Murphy: He was the older brother of Eddie Murphy.\n\nNext output:",
                    "response": "[INTERMEDIARY] Need Eddie Murphy brother. [RETRIEVE] Eddie Murphy brothers",
                    "retrieved_doc_ids": ["twisted", "charlie"],
                    "gold_doc_ids": ["twisted", "charlie"],
                    "refined_query": "Eddie Murphy brothers",
                }
            ]
            corpus = [
                {"id": "twisted", "title": "Twisted Fortune", "text": "Twisted Fortune starred Charlie Murphy as a crook.", "split": "train"},
                {"id": "charlie", "title": "Charlie Murphy", "text": "Charlie Murphy was the older brother of Eddie Murphy.", "split": "train"},
            ]
            write_jsonl(source / "train_sft.jsonl", train)
            write_jsonl(source / "eval_examples.jsonl", [])
            write_jsonl(source / "corpus.jsonl", corpus)
            write_json(source / "data_report.json", {"sft_mode": "paper_faithful_lite"})
            paths = derive_reflect_dataset(source, Path(tmp) / "reflect", force=True)
            reflected = read_jsonl(paths["train_sft"])
            self.assertTrue(any(row.get("stage") == "type_d_answer" for row in reflected))
            self.assertFalse(any(row.get("stage") == "type_c_refine" for row in reflected))
            self.assertTrue(any("[ANSWER] Charlie Murphy [SOLVED]" in row["response"] for row in reflected))

    def test_reflect_blackadder_rule_query_preserves_bridge_entity(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            source.mkdir()
            train = [
                {
                    "id": "x:type_c_refine",
                    "source_id": "x",
                    "stage": "type_c_refine",
                    "assigned_type": "C",
                    "question": "In what year was the narrator of \"Blackadder's Christmas Carol\" born?",
                    "answer": "1959",
                    "prompt": "You are GRIP-Lite, a question-answering model with self-triggered retrieval planning.\n\nQuestion: In what year was the narrator of \"Blackadder's Christmas Carol\" born?\nEvidence:\n[1] Blackadder's Christmas Carol: It is narrated by Hugh Laurie.\n\nNext output:",
                    "response": "[INTERMEDIARY] Need birth year. [RETRIEVE] Blackadder Christmas Carol birth year",
                    "retrieved_doc_ids": ["blackadder"],
                    "gold_doc_ids": ["blackadder", "hugh"],
                    "refined_query": "Blackadder Christmas Carol birth year",
                }
            ]
            corpus = [
                {"id": "blackadder", "title": "Blackadder's Christmas Carol", "text": "Blackadder's Christmas Carol is narrated by Hugh Laurie.", "split": "train"},
                {"id": "hugh", "title": "Hugh Laurie", "text": "Hugh Laurie was born in 1959.", "split": "train"},
            ]
            write_jsonl(source / "train_sft.jsonl", train)
            write_jsonl(source / "eval_examples.jsonl", [])
            write_jsonl(source / "corpus.jsonl", corpus)
            write_json(source / "data_report.json", {"sft_mode": "paper_faithful_lite"})
            paths = derive_reflect_dataset(source, Path(tmp) / "reflect", force=True, teacher_enabled=False)
            row = next(row for row in read_jsonl(paths["train_sft"]) if row.get("stage") == "type_c_refine")
            query = parse_retrieval_query(row["response"], row["question"])
            self.assertIn("Hugh Laurie", query)
            self.assertIn("birth year", query)

    def test_reflect_v8_teacher_budget_calls_type_c_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            source.mkdir()
            train = []
            corpus = [{"id": "noise", "title": "Noise", "text": "Unrelated evidence.", "split": "train"}]
            for idx in range(2):
                train.append(
                    {
                        "id": f"x{idx}:type_c_refine",
                        "source_id": f"x{idx}",
                        "stage": "type_c_refine",
                        "assigned_type": "C",
                        "question": f"What city was person {idx} born in?",
                        "answer": "Lisbon",
                        "prompt": "You are GRIP-Lite, a question-answering model with self-triggered retrieval planning.\n\nQuestion: What city was person born in?\nEvidence:\n[1] Noise: Unrelated evidence.\n\nNext output:",
                        "response": "[INTERMEDIARY] Need evidence. [RETRIEVE] person birthplace",
                        "retrieved_doc_ids": ["noise"],
                        "gold_doc_ids": [f"support{idx}"],
                        "refined_query": "person birthplace",
                    }
                )
                corpus.append({"id": f"support{idx}", "title": f"Person {idx}", "text": "Person was born in Lisbon.", "split": "train"})
            write_jsonl(source / "train_sft.jsonl", train)
            write_jsonl(source / "eval_examples.jsonl", [])
            write_jsonl(source / "corpus.jsonl", corpus)
            write_json(source / "data_report.json", {"sft_mode": "paper_faithful_lite"})
            paths = derive_reflect_dataset(
                source,
                Path(tmp) / "reflect",
                force=True,
                teacher_enabled=True,
                teacher_mock=True,
                teacher_max_records=2,
                teacher_c2_reserve=1,
            )
            report = read_jsonl(Path(paths["train_sft"]).parent / "reflect_audit.jsonl")
            data_report = read_json(paths["report"])
            self.assertEqual(data_report["c1_teacher_called"], 2)
            self.assertEqual(data_report["c1_teacher_missed_by_cap"], 0)
            self.assertEqual(data_report["c2_teacher_called"], 0)
            self.assertEqual(data_report["type_c2_records"], 0)
            self.assertTrue(report)


if __name__ == "__main__":
    unittest.main()
