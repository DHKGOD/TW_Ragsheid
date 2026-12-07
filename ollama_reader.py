"""呼叫桌機上的 Ollama。問題和文件片段都留在本機。"""

from http.client import HTTPException
import json
import os
from pathlib import Path
from shutil import which
from socket import create_connection
import subprocess
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from model_reader import ModelUnavailable, topic_request


def start_local_ollama():
    # Ollama 已經在跑時沿用同一個服務。雙擊啟動檔時才會呼叫這個函式。
    def is_running():
        try:
            with create_connection(("127.0.0.1", 11434), timeout=0.2):
                return True
        except OSError:
            return False

    if is_running():
        return

    executable = which("ollama")
    if executable is None and os.name == "nt":
        installed = Path.home() / "AppData/Local/Programs/Ollama/ollama.exe"
        if installed.is_file():
            executable = str(installed)
    if executable is None:
        print("找不到 Ollama。需要 AI 判讀的問題會請你先啟動 Ollama。", flush=True)
        return

    print("正在啟動本機 Ollama…", flush=True)
    try:
        service = subprocess.Popen(
            [executable, "serve"],
            env={**os.environ, "OLLAMA_HOST": "127.0.0.1:11434"},
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    except OSError:
        print("無法自動啟動 Ollama。", flush=True)
        return

    # 等待模型服務準備好。超過約五秒就先開網站。
    for _ in range(20):
        if is_running():
            return
        if service.poll() is not None:
            break
        sleep(0.25)
    print("Ollama 還沒就緒。若遇到 AI 連線錯誤，請稍後再試。", flush=True)


class OllamaReader:
    def __init__(self, model="qwen2.5:1.5b", embedding_model="qwen3-embedding:0.6b"):
        self.model = model
        self.embedding_model = embedding_model
        self.opener = build_opener(ProxyHandler({}))

    def _post(self, route, payload):
        request = Request(
            f"http://127.0.0.1:11434/api/{route}", data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with self.opener.open(request, timeout=30 if route == "chat" else 35) as response:
                return json.load(response)
        except HTTPError as error:
            if error.code == 404:
                raise ModelUnavailable(f"Ollama 找不到 {payload['model']}。請先執行 ollama pull {payload['model']}。") from error
            action = "判斷問題主題" if route == "chat" else "計算語意向量"
            raise ModelUnavailable(f"Ollama 在{action}時回傳 HTTP {error.code}。") from error
        except TimeoutError as error:
            raise ModelUnavailable("本機 Ollama 處理逾時，請稍後再試。") from error
        except (URLError, HTTPException, ValueError) as error:
            raise ModelUnavailable("無法取得本機 Ollama 的回應。請確認 Ollama 已安裝並啟動。") from error

    def embed(self, texts):
        try:
            return self._post("embed", {"model": self.embedding_model, "input": texts})["embeddings"]
        except (TypeError, KeyError) as error:
            raise ModelUnavailable("Ollama 沒有回傳搜尋向量。") from error

    def select_topic(self, question, choices):
        # 語言模型只收到 RAGShield 已核對的片段，並選出相關事件。
        instructions, data, schema = topic_request(question, choices)
        payload = {
            "model": self.model, "stream": False, "format": schema,
            "options": {"temperature": 0, "num_predict": 48},
            "messages": [
                {"role": "system", "content": instructions},
                {"role": "user", "content": data},
            ],
        }
        try:
            topic = json.loads(self._post("chat", payload)["message"]["content"])["topic"]
            return topic if isinstance(topic, str) and topic in choices else None
        except (ValueError, KeyError, TypeError) as error:
            raise ModelUnavailable("Ollama 沒有回傳有效的事件欄位。") from error
