"""把政府文件中的日期轉成數值，再用原版 RAGShield 跨來源核對。"""

from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from datetime import date
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import urlsplit

from number_normalizer import normalize_number
from ragshield_tw import ROOT


DEFAULT_PASSAGES = ROOT / "data" / "passages.jsonl"
DEFAULT_REFERENCES = ROOT / "data" / "reference_passages.jsonl"


@dataclass(frozen=True)
class Topic:
    entity: str
    attribute: str
    subject: str
    action: str
    example: str
    short_query: str


# 第一輪只涵蓋這些主題。事件各自有名稱，避免把通過、公布、施行的年份混在一起。
FIRST_ELECTION = r"第[一1１](?:次|回)|首次|首度|第一場|最早"
DIRECT_ELECTION = r"直選|直接民選|直接選舉|直接投票|(?:全民|人民|民眾|民意)投票|票選"
TOPICS = {
    "constitution_passed": Topic(
        "中華民國憲法", "通過", "憲法|制憲國民大會", "通過|制[定訂]", "中華民國憲法是哪一年通過的？",
        r"(?:中華民國)?憲法(?:通過|制[定訂])",
    ),
    "constitution_announced": Topic(
        "中華民國憲法", "公布", "憲法", "公布|頒布|發布", "中華民國憲法是何時公布的？",
        r"(?:中華民國)?憲法(?:公布|頒布|發布)",
    ),
    "constitution_in_force": Topic(
        "中華民國憲法", "施行", "憲法|行憲", "施行|實施|生效|行憲", "中華民國憲法是哪一天開始施行的？",
        r"(?:中華民國)?憲法(?:施行|實施|生效)|行憲",
    ),
    "first_direct_presidential_election": Topic(
        "臺灣總統直選", "首次投票", "總統", DIRECT_ELECTION, "臺灣第一次總統直選是哪一年？",
        rf"(?:[臺台]灣|中華民國)?(?:{FIRST_ELECTION})(?:總統)?(?:全民)?(?:{DIRECT_ELECTION})",
    ),
}
DATE_QUESTION = re.compile(r"何時|何年|何日|什麼時候|甚麼時候|幾時|哪一?年|哪一?天|哪一?日|哪個月|幾年|幾月|幾號|幾日|日期|年份")
# 避免把「直選後發生什麼事」或「何時、誰當選」誤判成單一事件的日期。
OUTSIDE_SCOPE = re.compile(
    r"增修|臨時條款|修憲|距今|相隔|多久|誰|哪一?位|第[0-9一二三四五六七八九十百]+條"
    r"|第[二三四五六七八九十2-9][二三四五六七八九十0-9]*次(?:總統)?(?:直選|選舉)"
    r"|(?:通過|公布|施行|直選|民選|投票|選舉)(?:之|以)?[前後]"
)
DATE_NUMBER = r"[0-9０-９〇○零一二兩三四五六七八九十百千廿卅卌元壹貳參肆伍陸柒捌玖拾佰仟]+"
DATE_PATTERN = re.compile(
    rf"(?:(?P<roc>(?:中華)?民國\s*{DATE_NUMBER})|(?:西元\s*)?(?P<ad>(?<!\d)[0-9０-９]{{4}}))"
    rf"\s*年\s*(?P<month>{DATE_NUMBER})\s*月\s*(?P<day>{DATE_NUMBER})\s*日"
)


@dataclass(frozen=True)
class Passage:
    topic: str
    source_id: str
    title: str
    url: str
    text: str

    def citation(self):
        return {"title": self.title, "url": self.url, "quote": self.text}


def load_passages(path: Path) -> dict[str, list[Passage]]:
    topics = defaultdict(list)
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            passage = Passage(**json.loads(line))
            if not all(isinstance(value, str) and value.strip() for value in vars(passage).values()):
                raise ValueError("所有欄位都要有文字")
            address = urlsplit(passage.url)
            if passage.topic not in TOPICS or address.scheme != "https" or not address.hostname:
                raise ValueError("主題必須存在，來源網址須為 HTTPS")
            for previous in topics[passage.topic]:
                if passage.source_id == previous.source_id or passage.url == previous.url:
                    raise ValueError("同一主題不可重複計算同一來源")
        except (TypeError, ValueError) as error:
            raise ValueError(f"{path.name} 第 {line_number} 行：{error}") from error
        topics[passage.topic].append(passage)
    if not topics:
        raise ValueError(f"{path.name} 沒有可供搜尋的文件片段")
    return dict(topics)


def normalize_date(text: str) -> date | None:
    match = DATE_PATTERN.fullmatch(text)
    if match is None:
        return None
    # 民國年、月份和日期都走同一支中文數字轉換程式。
    year_text = match["roc"].removeprefix("中華") if match["roc"] else match["ad"]
    year = normalize_number(year_text + "年")
    month = normalize_number(match["month"] + "月")
    day = normalize_number(match["day"] + "日")
    if year is None or month is None or day is None:
        return None
    try:
        return date(int(year.value), int(month.value), int(day.value))
    except ValueError:
        return None


class Pipeline:
    def __init__(self, passages, upstream, extract_date=None, reader_name="local", retrieve=None,
                 references=None, select_topic=None):
        self.passages = passages
        self.upstream = upstream
        self.extract_date = extract_date
        self.reader_name = reader_name
        self.retrieve = retrieve
        self.select_topic = select_topic
        self.extractor_type = upstream.ClaimExtractor
        if not hasattr(self.extractor_type, "extract_date_claims"):
            # 指定未修改的上游目錄時，仍可使用其查核器和本專題擴充的中文擷取器。
            from vendor.ragshield.ragshield_v2_claim_extraction import ClaimExtractor
            self.extractor_type = ClaimExtractor
        # 參考主張在啟動時從指定的資料建立，問答時的檢索或模型輸出不會寫入這份基準。
        self.references = defaultdict(list)
        for rows in (references if references is not None else passages).values():
            for passage in rows:
                claim = self._extract_claim(passage)
                if claim is not None:
                    self.references[passage.topic].append((passage, claim))

    def examples(self):
        return [TOPICS[key].example for key in self.passages]

    def answer(self, question: str) -> dict:
        number = normalize_number(question)
        if number is not None:
            return {"mode": "number", "normalized": number.to_dict()}

        query = unicodedata.normalize("NFKC", question)
        if OUTSIDE_SCOPE.search(query):
            return {"mode": "insufficient", "sources": [], "reader": self.reader_name}
        matches = [key for key in self.passages if self._matches_topic(key, query)]
        if len(matches) > 1:
            return {"mode": "insufficient", "sources": [], "reader": self.reader_name}
        if matches:
            candidates = self.passages[matches[0]]
        elif not self.select_topic:
            return {"mode": "insufficient", "sources": [], "reader": self.reader_name}
        elif self.retrieve:
            candidates = self.retrieve(question)
        else:
            # 目前只有四個主題，無法靠字詞定位時，可核對候選事件後一次交給模型選擇。
            candidates = [passage for rows in self.passages.values() for passage in rows]

        by_topic = defaultdict(list)
        for passage in candidates:
            by_topic[passage.topic].append(passage)

        # 每次請求有自己的 SQLite 連線。裝入的只有啟動時抽取的參考主張。
        registry = self.upstream.ClaimRegistry()
        with closing(registry.conn):
            registry.ingest_claims([claim for key in by_topic for _, claim in self.references[key]])
            audited = {key: self._verify_topic(registry, key, rows, question) for key, rows in by_topic.items()}

        if matches:
            result = audited[matches[0]]
        else:
            # 模型只看通過核對的片段，並選擇事件。日期由程式從核對結果輸出。
            choices = {key: {"event": f"{TOPICS[key].entity} {TOPICS[key].attribute}",
                             "excerpt": entry["sources"][0]["quote"]}
                       for key, entry in audited.items() if entry["mode"] == "answer"}
            key = self.select_topic(question, choices) if choices else None
            if not isinstance(key, str) or key not in choices:
                return {"mode": "insufficient", "sources": [], "reader": self.reader_name}
            result = audited[key]
        if result["mode"] != "answer":
            return {**result, "reader": self.reader_name}

        agreed_date = date.fromisoformat(result["date"])
        if re.search(r"何年|哪一?年|幾年|年份", question) and not re.search(r"幾月|幾日|幾號|哪一?天|哪一?日|日期", question):
            roc = f"民國 {agreed_date.year - 1911} 年"
        else:
            roc = f"民國 {agreed_date.year - 1911} 年 {agreed_date.month} 月 {agreed_date.day} 日"
        topic = TOPICS[key if not matches else matches[0]]
        return {**result, "reader": self.reader_name, "event": f"{topic.entity} {topic.attribute}",
                "answer": f"{roc}（西元 {agreed_date.year} 年）",
                "normalized": {"value": str(agreed_date.year), "unit": "year"}}

    def _extract_claim(self, passage, question=None):
        topic = TOPICS[passage.topic]
        extractor = self.extractor_type()
        claims = extractor.extract_date_claims(passage.text, passage.source_id, topic.entity, topic.attribute,
                                               DATE_PATTERN, normalize_date)
        if self.extract_date is not None and question is not None:
            raw = self.extract_date(question, passage)
            claims = [claim for claim in claims if passage.text[claim.char_start:claim.char_end] == raw]
        return claims[0] if len(claims) == 1 else None

    def _verify_topic(self, registry, key, candidates, question):
        verified = self.upstream.VerificationStatus.VERIFIED.value
        flagged = {self.upstream.VerificationStatus.DISPUTED.value, self.upstream.VerificationStatus.SUSPICIOUS.value}
        evidence, checked, rejected = {}, [], []

        def evaluate(passage, claim):
            citation = passage.citation()
            year, month_day = divmod(int(claim.value), 10000)
            month, day = divmod(month_day, 100)
            verdict = registry.verify_claim(claim) if self.references[key] else {"status": "unverified", "n_agreeing": 0}
            citation.update(date=date(year, month, day).isoformat(), verification=verdict["status"],
                            agreeing_other_sources=verdict["n_agreeing"])
            return citation

        for passage in candidates:
            claim = self._extract_claim(passage, question)
            if claim is None:
                checked.append({**passage.citation(), "verification": "missing"})
                continue
            citation = evaluate(passage, claim)
            checked.append(citation)
            if citation["verification"] == verified:
                evidence[passage.source_id] = citation
            elif citation["verification"] in flagged:
                rejected.append(citation)

        if rejected or evidence:
            # 遇到有問題的片段，用也通過獨立來源核對的參考片段補足。
            for passage, claim in self.references[key]:
                citation = evaluate(passage, claim)
                if citation["verification"] == verified:
                    evidence.setdefault(passage.source_id, citation)
        dates = {citation["date"] for citation in evidence.values()}
        if len(dates) == 1:
            return {"mode": "answer", "date": dates.pop(), "sources": list(evidence.values()),
                    "substituted": bool(rejected)}
        return {"mode": "conflict" if rejected or len(dates) > 1 else "insufficient", "sources": checked}

    @staticmethod
    def _matches_topic(key, question):
        topic = TOPICS[key]
        if not DATE_QUESTION.search(question):
            # 使用者也能只輸入事件名稱。比對完整短語，避免把「誰當選」當成日期問題。
            short_query = re.sub(r"\s+", "", question).rstrip("？?。！!")
            return bool(re.fullmatch(topic.short_query, short_query))
        if key == "first_direct_presidential_election" and not re.search(FIRST_ELECTION, question):
            return False
        return bool(re.search(topic.subject, question) and re.search(topic.action, question))
