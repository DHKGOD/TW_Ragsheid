"""TW_Ragsheid 的 WSGI 應用程式和命令列入口。"""

import argparse
from http import HTTPStatus
import json
import os
from pathlib import Path
from shutil import which
from socketserver import ThreadingMixIn
from subprocess import Popen
from wsgiref.simple_server import WSGIServer, make_server

from model_reader import ModelUnavailable
from ollama_reader import OllamaReader, start_local_ollama
from openai_reader import OpenAIReader
from rag_pipeline import DEFAULT_PASSAGES, DEFAULT_REFERENCES, Pipeline, load_passages
from ragshield_tw import (
    DEFAULT_UPSTREAM, DEMO_FILE, ROOT, answer_query, default_dataset, load_upstream, read_questions,
)
from semantic_retrieval import SemanticRetriever


MAX_REQUEST_BODY = 4096
VERSION = "1.2.1"
GET_ROUTES = {"/", "/api/status", "/api/dataset"}
POST_ROUTES = {"/ask", "/api/query"}


def response(start_response, status, body, content_type, headers=()):
    start_response(f"{status.value} {status.phrase}", [
        ("Content-Type", content_type),
        ("Content-Length", str(len(body))),
        ("X-Content-Type-Options", "nosniff"),
        ("Cache-Control", "no-store"),
        *headers,
    ])
    return [body]


def json_response(start_response, status, result, headers=()):
    body = json.dumps(result, ensure_ascii=False).encode("utf-8")
    return response(start_response, status, body, "application/json; charset=utf-8", headers)


def read_query(environ):
    length = int(environ.get("CONTENT_LENGTH") or "0")
    if not 0 < length <= MAX_REQUEST_BODY:
        raise ValueError("請輸入一個簡短的問題或數字。")
    body = json.loads(environ["wsgi.input"].read(length))
    query = body.get("query") if isinstance(body, dict) else None
    if not isinstance(query, str) or not 0 < len(query.strip()) <= 400:
        raise ValueError("請輸入 400 字以內的問題或數字。")
    query = query.strip()
    # JSON 跳脫字元可能解出不成對的 Unicode 字元，先拒絕以免模型請求編碼失敗。
    try:
        query.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ValueError("問題含有無法辨識的字元。") from error
    return query


class Website:
    def __init__(self, pipeline, dataset, questions, page):
        self.pipeline = pipeline
        self.dataset = dataset
        self.questions = questions
        self.page = page

    def __call__(self, environ, start_response):
        # WSGI 把 HTTP 伺服器和問答分開，同一個應用程式可在桌機或部署環境使用。
        path = environ.get("PATH_INFO", "")
        method = environ["REQUEST_METHOD"]
        if path in GET_ROUTES:
            if method == "GET":
                return self.get(path, start_response)
            allowed_method = "GET"
        elif path in POST_ROUTES:
            if method == "POST":
                return self.post(path, environ, start_response)
            allowed_method = "POST"
        else:
            return json_response(start_response, HTTPStatus.NOT_FOUND, {"error": "找不到頁面。"})
        return json_response(start_response, HTTPStatus.METHOD_NOT_ALLOWED,
                             {"error": "此網址不支援這個請求方法。"}, [("Allow", allowed_method)])

    def get(self, path, start_response):
        if path == "/":
            return response(start_response, HTTPStatus.OK, self.page, "text/html; charset=utf-8")
        if path == "/api/status":
            return json_response(start_response, HTTPStatus.OK, {
                "version": VERSION,
                "examples": self.pipeline.examples(),
                "reader": self.pipeline.reader_name,
                "passages": sum(len(rows) for rows in self.pipeline.passages.values()),
            })
        return json_response(start_response, HTTPStatus.OK, {
            "questions": len(self.questions),
            "example": self.questions[0].question,
            "sample": self.dataset.resolve() == DEMO_FILE,
        })

    def post(self, path, environ, start_response):
        content_type = environ.get("CONTENT_TYPE", "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            return json_response(start_response, HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "請使用 JSON 格式。"})
        try:
            query = read_query(environ)
        except (UnicodeError, ValueError) as error:
            return json_response(start_response, HTTPStatus.BAD_REQUEST, {"error": str(error)})

        # 網站從 /ask 搜尋政府原文。題庫查詢保留在 /api/query 供測試使用。
        try:
            result = self.pipeline.answer(query) if path == "/ask" else answer_query(query, self.questions, self.dataset)
        except ModelUnavailable as error:
            return json_response(start_response, HTTPStatus.BAD_GATEWAY, {"error": str(error)})
        return json_response(start_response, HTTPStatus.OK, result)


def create_app(data=None, passages=DEFAULT_PASSAGES, upstream_dir=DEFAULT_UPSTREAM, use_openai=False, use_ollama=False,
               references=DEFAULT_REFERENCES, embedding_search=False):
    dataset = data or default_dataset()
    questions = read_questions(dataset.read_text(encoding="utf-8-sig"))
    page = (ROOT / "index.html").read_bytes()
    corpus = load_passages(passages)
    reference_corpus = load_passages(references)
    upstream = load_upstream(upstream_dir)
    reader, reader_name = None, "local"
    if use_ollama:
        reader = OllamaReader(
            model=os.environ.get("TW_RAGSHIELD_OLLAMA_MODEL", "qwen2.5:1.5b"),
            embedding_model=os.environ.get("TW_RAGSHIELD_OLLAMA_EMBEDDING", "qwen3-embedding:0.6b"),
        )
        reader_name = "ollama"
    elif use_openai:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("--use-openai 需要設定 OPENAI_API_KEY。")
        reader = OpenAIReader(api_key, os.environ.get("TW_RAGSHIELD_MODEL", "gpt-4.1-mini"))
        reader_name = "openai"
    retrieval = SemanticRetriever(corpus, reader.embed) if embedding_search and reader else None
    pipeline = Pipeline(corpus, upstream, reader_name=reader_name, retrieve=retrieval,
                        references=reference_corpus, select_topic=reader.select_topic if reader else None)
    return Website(pipeline, dataset, questions, page)


class DesktopServer(ThreadingMixIn, WSGIServer):
    daemon_threads = True


def open_chrome(url):
    # Chrome 可以裝在系統或使用者目錄，兩種位置都找一次。
    roots = [os.environ.get(name) for name in ("ProgramW6432", "ProgramFiles", "ProgramFiles(x86)")]
    roots.append(Path.home() / "AppData/Local")
    candidates = [Path(root) / "Google/Chrome/Application/chrome.exe" for root in roots if root]
    chrome = which("chrome") or next((path for path in candidates if path.is_file()), None)
    if chrome:
        try:
            Popen([chrome, url])
            return
        except OSError:
            pass
    print(f"Chrome 無法自動開啟，請在 Chrome 開啟 {url}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=f"TW_Ragsheid {VERSION}")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=os.environ.get("PORT", "8765"))
    parser.add_argument("--server", choices=("desktop", "waitress"), default="desktop")
    parser.add_argument("--launch", action="store_true", help="桌面模式自動啟動 Ollama 並開啟 Chrome")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--passages", type=Path, default=DEFAULT_PASSAGES)
    parser.add_argument("--references", type=Path, default=DEFAULT_REFERENCES, help="查核使用的參考資料")
    parser.add_argument("--upstream-dir", type=Path, default=DEFAULT_UPSTREAM)
    engines = parser.add_mutually_exclusive_group()
    engines.add_argument("--use-ollama", dest="engine", action="store_const", const="ollama", help="本機 Ollama（預設）")
    engines.add_argument("--offline", dest="engine", action="store_const", const="local", help="沒有模型時使用離線規則")
    engines.add_argument("--use-openai", dest="engine", action="store_const", const="openai", help="使用 OpenAI 模型")
    parser.add_argument("--embedding-search", action="store_true", help="未知問法先以語意向量選出候選片段")
    parser.set_defaults(engine="ollama")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("--port 請輸入 0 到 65535 之間的整數。")
    if args.server == "desktop" and args.host != "127.0.0.1":
        parser.error("桌機模式使用 127.0.0.1。對外部署時請使用 --server waitress。")
    try:
        app = create_app(args.data, args.passages, args.upstream_dir,
                         use_openai=args.engine == "openai", use_ollama=args.engine == "ollama",
                         references=args.references, embedding_search=args.embedding_search)
        if args.server == "waitress":
            try:
                from waitress import serve
            except ModuleNotFoundError as error:
                if error.name != "waitress":
                    raise
                parser.exit(1, "請先執行 python -m pip install -r requirements.txt。\n")
            serve(app, host=args.host, port=args.port, max_request_body_size=MAX_REQUEST_BODY)
        else:
            with make_server(args.host, args.port, app, server_class=DesktopServer) as server:
                url = f"http://{args.host}:{server.server_port}"
                print(f"TW_Ragsheid {VERSION}: {url} ({args.engine})", flush=True)
                if args.launch:
                    # 先確認網站能用這個連接埠，再啟動模型並開 Chrome。
                    if args.engine == "ollama":
                        start_local_ollama()
                    open_chrome(url)
                server.serve_forever()
    except KeyboardInterrupt:
        return
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
