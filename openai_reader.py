"""呼叫 OpenAI 取得搜尋向量、事件選擇或單篇文件的日期。"""

from http.client import HTTPException
import json
from math import isfinite
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from model_reader import DATE_SCHEMA, EXTRACTION_INSTRUCTIONS, ModelUnavailable, topic_request


class OpenAIReader:
    def __init__(self, api_key: str, model: str, embedding_model="text-embedding-3-small"):
        self.api_key = api_key
        self.model = model
        self.embedding_model = embedding_model

    def _post(self, endpoint, payload):
        request = Request(
            f"https://api.openai.com/v1/{endpoint}",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=15) as response:
                return json.load(response)
        except HTTPError as error:
            raise ModelUnavailable(f"模型服務回傳 HTTP {error.code}。") from error
        except (URLError, TimeoutError, HTTPException, ValueError) as error:
            raise ModelUnavailable("無法連線到模型服務或讀取回應。") from error

    def embed(self, texts):
        try:
            result = self._post("embeddings", {"model": self.embedding_model, "input": texts, "encoding_format": "float"})
            rows = sorted(result["data"], key=lambda row: row["index"])
            vectors = [row["embedding"] for row in rows]
            if [row["index"] for row in rows] != list(range(len(texts))):
                raise ValueError("不完整的向量回應")
            if not vectors or len({len(vector) for vector in vectors}) != 1 or any(
                not vector or not any(vector) or not all(isinstance(item, (int, float)) and isfinite(item) for item in vector)
                for vector in vectors
            ):
                raise ValueError("無效的向量回應")
            return vectors
        except (ValueError, KeyError, TypeError, OverflowError) as error:
            raise ModelUnavailable("模型服務沒有回傳可用的搜尋向量。") from error

    def __call__(self, question, passage):
        return self._structured(EXTRACTION_INSTRUCTIONS,
                                json.dumps({"question": question, "title": passage.title, "passage": passage.text}, ensure_ascii=False),
                                DATE_SCHEMA, "date")

    def select_topic(self, question, choices):
        instructions, data, schema = topic_request(question, choices)
        topic = self._structured(instructions, data, schema, "topic")
        return topic if topic in choices else None

    def _structured(self, instructions, data, schema, field):
        payload = {
            "model": self.model,
            "store": False,
            "max_output_tokens": 120,
            "instructions": instructions,
            "input": data,
            "text": {"format": {
                "type": "json_schema", "name": f"verified_{field}", "strict": True,
                "schema": schema,
            }},
        }
        try:
            result = self._post("responses", payload)
            if result.get("status") != "completed":
                raise ModelUnavailable("模型沒有完成問答判斷。")
            for item in result["output"]:
                for content in item.get("content", []):
                    if content.get("type") == "output_text":
                        value = json.loads(content["text"])[field]
                        if value is not None and not isinstance(value, str):
                            raise ValueError("回應欄位必須是文字")
                        return value
            return None
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise ModelUnavailable("無法取得模型的結構化回應。") from error
