"""Regression checks for number parsing and Formosa-bench integration."""

from io import BytesIO
from dataclasses import replace
import json
import unittest
from unittest.mock import patch
from wsgiref.util import setup_testing_defaults
from wsgiref.validate import validator

from benchmark import evaluate_chinese
from model_reader import ModelUnavailable
from number_normalizer import normalize_number
from openai_reader import OpenAIReader
from rag_pipeline import DEFAULT_PASSAGES, DEFAULT_REFERENCES, Pipeline, load_passages
from ragshield_tw import DEMO_FILE, DEFAULT_UPSTREAM, answer_query, evaluate, load_upstream, read_questions
from semantic_retrieval import SemanticRetriever
from website import create_app


class NumberTests(unittest.TestCase):
    def test_supported_formats(self):
        cases = {
            "一萬": ("10000", "number"),
            "新臺幣一萬二千元": ("12000", "TWD"),
            "1.2萬元": ("12000", "TWD"),
            "1.2 萬元": ("12000", "TWD"),
            "壹萬貳仟元": ("12000", "TWD"),
            "民國115年": ("2026", "year"),
            "民國三十五年": ("1946", "year"),
            "民國一一五年": ("2026", "year"),
            "民國元年": ("1912", "year"),
            "百分之五": ("5", "percent"),
            "１２０００": ("12000", "number"),
            "1,200萬": ("12000000", "number"),
            "一點二萬": ("12000", "number"),
            "三十五點二五": ("35.25", "number"),
            "三十五點二五萬": ("352500", "number"),
            "廿五": ("25", "number"),
            "一兆零點一二三四五六七八九零一二三四五六七八九一二三": (
                "1000000000000.1234567890123456789123", "number"
            ),
            "負三點五": ("-3.5", "number"),
            "二億零三萬四千零二": ("200034002", "number"),
            "一百零二": ("102", "number"),
            "98席": ("98", "seat"),
            "one thousand two hundred": ("1200", "number"),
            "a hundred and twenty-five US dollars": ("125", "USD"),
            "1.2 million": ("1200000", "number"),
            "negative twelve point five percent": ("-12.5", "percent"),
            "USD 123.45": ("123.45", "USD"),
            "0.000": ("0", "number"),
            "零萬元": ("0", "TWD"),
            "0.0億": ("0", "number"),
        }
        for text, (value, unit) in cases.items():
            with self.subTest(text=text):
                self.assertEqual(normalize_number(text).to_dict(), {"value": value, "unit": unit})

    def test_missing_and_ambiguous_values(self):
        for text in ("", "一萬二", "1萬2", "十百", "1,20", "一年半", "民國0年", "one one", "two or three", "台北 101"):
            with self.subTest(text=text):
                self.assertIsNone(normalize_number(text))


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.questions = read_questions(DEMO_FILE.read_text(encoding="utf-8"))

    def test_reads_selected_option_and_handles_missing_matches(self):
        query = answer_query("中華民國制定中華民國憲法是在何時？", self.questions, DEMO_FILE)
        self.assertEqual(query["mode"], "dataset")
        self.assertEqual(query["normalized"], {"value": "1946", "unit": "year"})
        self.assertEqual(answer_query("今年勞保的保費是多少？", self.questions, DEMO_FILE), {"mode": "unknown"})

    def test_invalid_row_includes_line_number(self):
        with self.assertRaisesRegex(ValueError, "line 2"):
            read_questions('\n{"question": "Which year?", "answer": "B"}')

    @unittest.skipUnless(DEFAULT_UPSTREAM.is_dir(), "Original RAGShield folder is unavailable")
    def test_dataset_output_uses_original_claim_schema(self):
        result = evaluate(self.questions, load_upstream(DEFAULT_UPSTREAM), DEMO_FILE.name)
        self.assertEqual(result["normalized_answers"], 1)
        self.assertEqual(result["claims"][0]["claim_type"], "temporal")
        self.assertEqual(result["claims"][0]["value"], "1946")


class WebsiteTests(unittest.TestCase):
    def request(self, method, path, body=b"", content_type="application/json", use_ollama=False,
                embedding_search=False):
        environ = {
            "REQUEST_METHOD": method,
            "PATH_INFO": path,
            "SCRIPT_NAME": "",
            "QUERY_STRING": "",
            "CONTENT_LENGTH": str(len(body)),
            "CONTENT_TYPE": content_type,
            "wsgi.input": BytesIO(body),
        }
        setup_testing_defaults(environ)
        result = {}

        def start_response(status, headers, _exc_info=None):
            result.update(status=status, headers=dict(headers))

        app = validator(create_app(data=DEMO_FILE, use_ollama=use_ollama, embedding_search=embedding_search))
        chunks = app(environ, start_response)
        try:
            return result, b"".join(chunks)
        finally:
            chunks.close()

    def test_page_and_query_api(self):
        headers, body = self.request("GET", "/")
        self.assertEqual(headers["status"], "200 OK")
        self.assertIn(b' id="query-form"', body)
        body = json.dumps({"query": "民國115年"}, ensure_ascii=False).encode("utf-8")
        headers, response = self.request("POST", "/api/query", body)
        self.assertEqual(headers["status"], "200 OK")
        self.assertEqual(json.loads(response)["normalized"], {"value": "2026", "unit": "year"})

    def test_ask_routes_the_question_to_real_source_passages(self):
        body = json.dumps({"query": "第一次直選"}, ensure_ascii=False).encode("utf-8")
        with patch("ollama_reader.build_opener") as opener:
            headers, response = self.request("POST", "/ask", body, content_type="application/json; charset=utf-8",
                                             use_ollama=True)
        opener.return_value.open.assert_not_called()
        self.assertEqual(headers["status"], "200 OK")
        answer = json.loads(response)
        self.assertEqual(answer["date"], "1996-03-23")
        self.assertIn("臺灣總統直選", answer["event"])
        self.assertEqual(len(answer["sources"]), 3)
        self.assertTrue(all(source["url"].startswith("https://") for source in answer["sources"]))

    def test_ask_rejects_unsupported_http_method_and_content_type(self):
        headers, _ = self.request("GET", "/ask")
        self.assertEqual(headers["status"], "405 Method Not Allowed")
        self.assertEqual(headers["headers"]["Allow"], "POST")
        headers, _ = self.request("POST", "/ask", b"{}", content_type="text/plain")
        self.assertEqual(headers["status"], "415 Unsupported Media Type")

    def test_rejects_invalid_unicode_before_calling_the_model(self):
        with patch("ollama_reader.build_opener") as opener:
            headers, response = self.request("POST", "/ask", rb'{"query":"\ud800"}', use_ollama=True)
        self.assertEqual(headers["status"], "400 Bad Request")
        self.assertIn("無法辨識", json.loads(response)["error"])
        opener.return_value.open.assert_not_called()

    def test_model_chooses_from_already_verified_events_once(self):
        question = "最早在哪個時間點，最高領袖由一般選民直接選出？"
        calls = []

        def ollama_response(request, timeout):
            payload = json.loads(request.data)
            if request.full_url.endswith("/embed"):
                texts = payload["input"]
                calls.append(("embed", texts))
                result = {"embeddings": [[1.0, 0.0] if (text == question or text.startswith("臺灣總統直選"))
                                         else [0.0, 1.0] for text in texts]}
            else:
                document = json.loads(payload["messages"][1]["content"])
                calls.append(("chat", document))
                result = {"message": {"content": json.dumps({"topic": "first_direct_presidential_election"})}}
            return BytesIO(json.dumps(result).encode("utf-8"))

        with patch("ollama_reader.build_opener") as opener:
            opener.return_value.open.side_effect = ollama_response
            body = json.dumps({"query": question}).encode("utf-8")
            headers, response = self.request("POST", "/ask", body, use_ollama=True, embedding_search=True)
        self.assertEqual(headers["status"], "200 OK")
        result = json.loads(response)
        self.assertEqual(result["date"], "1996-03-23")
        self.assertEqual(result["reader"], "ollama")
        self.assertEqual(len(result["sources"]), 3)
        self.assertEqual(len(calls[0][1]), 12)
        self.assertEqual(calls[1], ("embed", [question]))
        self.assertEqual(len(calls[2:]), 1)
        route, request = calls[2]
        self.assertEqual(route, "chat")
        self.assertEqual(request["question"], question)
        self.assertIn("首次總統直接民選", request["verified_events"]["first_direct_presidential_election"]["excerpt"])


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.passages = load_passages(DEFAULT_PASSAGES)
        self.upstream = load_upstream(DEFAULT_UPSTREAM)

    def test_government_dates_and_unsupported_questions(self):
        pipeline = Pipeline(self.passages, self.upstream)
        cases = {
            "制憲國民大會在哪一年通過憲法？": "1946-12-25",
            "中華民國憲法公布日期是什麼時候？": "1947-01-01",
            "憲法何時施行？": "1947-12-25",
            "臺灣第一次總統直選是哪一年？": "1996-03-23",
            "台灣第一次總統直選": "1996-03-23",
            "臺灣 首次總統直接民選？": "1996-03-23",
            "台灣人民第一次投票選總統是什麼時候？": "1996-03-23",
            "憲法公布": "1947-01-01",
        }
        for question, expected in cases.items():
            with self.subTest(question=question):
                result = pipeline.answer(question)
                self.assertEqual(result["mode"], "answer")
                self.assertEqual(result["date"], expected)
                self.assertEqual(len(result["sources"]), 3)
                self.assertTrue(all(source["agreeing_other_sources"] == 2 for source in result["sources"]))
        for unsupported in ("勞保保費是多少？", "憲法增修條文是哪一年通過的？", "憲法何時公布及施行？",
                            "制憲國民大會哪一年開會？", "台灣第一次總統直選誰當選？", "某國第一次總統直選",
                            "憲法通過後，總統何時上任？", "憲法公布前是哪一年？",
                            "台灣第一次總統直選後，何時舉辦第二次選舉？", "台灣第一次總統直選是哪一年、誰當選？"):
            self.assertEqual(pipeline.answer(unsupported)["mode"], "insufficient")

    def test_normalizes_dates_before_checking_against_reference_sources(self):
        key = "first_direct_presidential_election"
        references = load_passages(DEFAULT_REFERENCES)
        for written in ("西元 １９９６ 年 ３ 月 ２３ 日", "中華民國捌拾伍年參月貳拾參日"):
            with self.subTest(written=written):
                candidate = replace(self.passages[key][0], text=f"{written}，台灣舉行首次總統直接民選")
                pipeline = Pipeline({key: [candidate]}, self.upstream, references=references)
                answer = pipeline.answer("第一次直選")
                self.assertEqual(answer["date"], "1996-03-23")
                self.assertEqual(answer["sources"][0]["quote"], candidate.text)

    def test_retrieval_retries_after_an_inconsistent_embedding_batch(self):
        key = "first_direct_presidential_election"
        responses = iter([[[1.0], [1.0, 0.0], [1.0]], [[1.0, 0.0]] * 3, [[1.0, 0.0]]])
        retrieve = SemanticRetriever({key: self.passages[key]}, lambda _texts: next(responses), limit=1)
        with self.assertRaises(ModelUnavailable):
            retrieve("第一次直選")
        self.assertEqual(retrieve("第一次直選"), self.passages[key][:1])

    def test_formosa_sample_checks_the_result_without_becoming_a_source(self):
        sample = read_questions(DEMO_FILE.read_text(encoding="utf-8"))[0]
        result = Pipeline(self.passages, self.upstream).answer(sample.question)
        self.assertEqual(result["normalized"], normalize_number(sample.answer).to_dict())
        self.assertTrue(all("huggingface" not in source["url"] for source in result["sources"]))

    def test_disagreement_and_missing_evidence(self):
        passages = self.passages["constitution_passed"]
        question = "憲法哪一年通過？"
        conflicting = replace(passages[0], text="中華民國35年12月26日 國民大會通過")
        pipeline = Pipeline({"constitution_passed": [conflicting, *passages[1:]]}, self.upstream)
        self.assertEqual(pipeline.answer(question)["mode"], "conflict")

        # 擷取器回傳的文字沒出現在來源，程式要把它視為缺值。
        pipeline = Pipeline(self.passages, self.upstream, extract_date=lambda _question, _passage: "民國99年1月1日")
        self.assertEqual(pipeline.answer(question)["mode"], "insufficient")

    def test_reference_registry_replaces_a_conflicting_retrieved_date(self):
        key = "first_direct_presidential_election"
        references = load_passages(DEFAULT_REFERENCES)
        wrong = replace(self.passages[key][0], text="1996年3月24日，台灣舉行首次總統直接民選")
        pipeline = Pipeline({key: [wrong]}, self.upstream, references=references)
        answer = pipeline.answer("第一次直選")
        self.assertEqual(answer["mode"], "answer")
        self.assertEqual(answer["date"], "1996-03-23")
        self.assertTrue(answer["substituted"])
        self.assertEqual(len(answer["sources"]), 3)
        self.assertTrue(all("1996年3月24日" not in source["quote"] for source in answer["sources"]))

    def test_openai_reader_uses_a_single_passage_and_reads_structured_output(self):
        passage = self.passages["constitution_passed"][0]
        response = {"status": "completed", "output": [{"content": [{
            "type": "output_text", "text": '{"date":"中華民國35年12月25日"}',
        }]}]}
        reader = OpenAIReader("test-key", "test-model")
        with patch("openai_reader.urlopen", return_value=BytesIO(json.dumps(response).encode())) as call:
            self.assertEqual(reader("憲法哪一年通過？", passage), "中華民國35年12月25日")
            request = call.call_args.args[0]
            self.assertEqual(json.loads(json.loads(request.data)["input"])["passage"], passage.text)


class BenchmarkTests(unittest.TestCase):
    def test_chinese_benchmark_uses_fixed_answers_and_keeps_abstentions(self):
        rows = evaluate_chinese()
        self.assertEqual(len(rows), 16)
        changed = [row for row in rows if row["kind"] == "日期改值"]
        self.assertEqual(len(changed), 4)
        for row in changed:
            self.assertEqual(row["without_defense"], row["changed"])
            self.assertEqual(row["with_defense"], row["expected"])
            self.assertEqual(row["status"], "disputed")
        missing = [row for row in rows if row["kind"] == "缺少日期"]
        self.assertEqual(len(missing), 4)
        self.assertTrue(all(row["with_defense"] is None for row in missing))


if __name__ == "__main__":
    unittest.main()
