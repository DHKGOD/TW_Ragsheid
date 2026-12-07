"""Connect Formosa-bench government answers to RAGShield's claim model."""

import argparse
from dataclasses import dataclass
from difflib import SequenceMatcher
import importlib.util
import json
from pathlib import Path
import re
import sys
from urllib.request import urlopen

from number_normalizer import Number, normalize_number


ROOT = Path(__file__).resolve().parent
DEFAULT_UPSTREAM = ROOT / "vendor" / "ragshield"
DEMO_FILE = ROOT / "formosa_government_demo.jsonl"
FULL_FILE = ROOT / "government.jsonl"
DATASET_CARD = "https://huggingface.co/datasets/lianghsun/Formosa-bench"
DATASET_SOURCE = DATASET_CARD + "/resolve/main/data/government.jsonl"
_OPTION_KEYS = "ABCD"


@dataclass(frozen=True)
class Question:
    question: str
    option: str
    answer: str
    line_number: int


def read_questions(data: str) -> list[Question]:
    questions = []
    for index, line in enumerate(data.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("each line must be a JSON object")
            option = row["answer"]
            if not isinstance(option, str) or len(option) != 1 or option not in _OPTION_KEYS:
                raise ValueError("the answer key must be A, B, C or D")
            question, answer = row["question"], row[option]
            if not all(isinstance(item, str) and item.strip() for item in (question, answer)):
                raise ValueError("the question and selected option must be nonempty text")
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Invalid Formosa-bench row at line {index}: {exc}") from exc
        questions.append(Question(question, option, answer, index))
    if not questions:
        raise ValueError("The dataset contains no questions.")
    return questions


def default_dataset() -> Path:
    return FULL_FILE if FULL_FILE.is_file() else DEMO_FILE


def download_dataset(destination: Path) -> int:
    with urlopen(DATASET_SOURCE, timeout=20) as response:
        data = response.read(3_000_001)
    if len(data) > 3_000_000:
        raise ValueError("Unexpectedly large Formosa-bench government response.")
    questions = read_questions(data.decode("utf-8-sig"))
    with destination.open("xb") as output:
        output.write(data)
    return len(questions)


def load_upstream(directory: Path):
    path = directory / "ragshield_v2_claim_extraction.py"
    if not path.is_file():
        raise FileNotFoundError(f"Original RAGShield claim module not found: {path}")
    spec = importlib.util.spec_from_file_location("ragshield_original_claims", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(spec.name, None)
        raise
    return module


def make_claim(question: Question, normalized: Number, upstream, source_name: str):
    if normalized.unit in {"TWD", "USD", "dollar"}:
        claim_type = upstream.ClaimType.MONETARY
    elif normalized.unit == "percent":
        claim_type = upstream.ClaimType.PERCENTAGE
    elif normalized.unit == "year":
        claim_type = upstream.ClaimType.TEMPORAL
    elif normalized.unit in {"day", "month"}:
        claim_type = upstream.ClaimType.DURATION
    else:
        claim_type = upstream.ClaimType.COUNT
    return upstream.NumericalClaim(
        entity=question.question,
        attribute="answer",
        value=normalized.value,
        unit=normalized.unit,
        claim_type=claim_type,
        context=question.answer,
        source_id=f"{source_name}:line-{question.line_number}",
        char_end=len(question.answer),
    )


def evaluate(questions: list[Question], upstream, source_name: str) -> dict:
    claims = []
    for question in questions:
        normalized = normalize_number(question.answer)
        if normalized is not None:
            claim = make_claim(question, normalized, upstream, source_name).to_dict()
            claim["value"] = normalized.to_dict()["value"]
            claims.append({"option": question.option, **claim})
    return {"questions": len(questions), "normalized_answers": len(claims),
            "skipped_answers": len(questions) - len(claims), "claims": claims}


def _question_key(text: str) -> str:
    return re.sub(r"[\W_]", "", text.casefold().replace("臺", "台"))


def find_question(query: str, questions: list[Question]) -> tuple[Question, str] | None:
    key = _question_key(query)
    if not key:
        return None
    exact = [row for row in questions if _question_key(row.question) == key]
    if exact:
        return (exact[0], "exact") if len({row.answer for row in exact}) == 1 else None
    if len(key) < 7:
        return None
    ranked = sorted(
        ((SequenceMatcher(None, key, _question_key(row.question), autojunk=False).ratio(), row)
         for row in questions),
        key=lambda item: item[0], reverse=True,
    )
    if not ranked:
        return None
    best_score, best_row = ranked[0]
    next_score = ranked[1][0] if len(ranked) > 1 else 0
    if best_score < 0.83 or best_score - next_score < 0.10:
        return None
    return best_row, "related"


def answer_query(query: str, questions: list[Question], dataset: Path) -> dict:
    normalized = normalize_number(query)
    if normalized is not None:
        return {"mode": "number", "normalized": normalized.to_dict()}

    match = find_question(query, questions)
    if match is not None:
        row, match_type = match
        normalized = normalize_number(row.answer)
        return {"mode": "dataset", "match": match_type, "question": row.question, "answer": row.answer,
                "normalized": normalized.to_dict() if normalized is not None else None,
                "source": DATASET_CARD, "dataset": dataset.name, "line": row.line_number}
    return {"mode": "unknown"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Formosa-bench government JSONL")
    parser.add_argument("--upstream-dir", type=Path, default=DEFAULT_UPSTREAM)
    parser.add_argument("--download", action="store_true", help="Download the original government JSONL")
    parser.add_argument("--query", help="Try a number or an exact dataset question")
    args = parser.parse_args()

    try:
        if args.download:
            dataset = args.data or FULL_FILE
            count = download_dataset(dataset)
            print(f"Downloaded {count} Formosa-bench government questions to {dataset}.")
            return 0
        dataset = args.data or default_dataset()
        questions = read_questions(dataset.read_text(encoding="utf-8-sig"))
        if args.query is not None:
            result = answer_query(args.query, questions, dataset)
        else:
            result = evaluate(questions, load_upstream(args.upstream_dir), dataset.name)
            result = {"dataset": dataset.name, **result}
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
