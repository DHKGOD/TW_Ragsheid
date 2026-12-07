"""用問題與文件的向量距離挑出值得閱讀的政府文件片段。"""

from math import fsum, hypot, isfinite
from threading import Lock

from rag_pipeline import TOPICS
from model_reader import ModelUnavailable


def unit_vector(vector):
    length = hypot(*vector)
    if not length or not isfinite(length):
        raise ValueError("語意搜尋收到無效的向量。")
    return [value / length for value in vector]


class SemanticRetriever:
    def __init__(self, passages, embed, limit=6):
        self.passages = [passage for rows in passages.values() for passage in rows]
        self.embed = embed
        self.limit = limit
        self.vectors = None
        self.lock = Lock()

    def __call__(self, question):
        # 文件向量只在第一次查詢時計算，之後只需要轉換新問題。
        try:
            with self.lock:
                if self.vectors is None:
                    documents = [f"{TOPICS[row.topic].entity} {TOPICS[row.topic].attribute}\n{row.title}\n{row.text}"
                                 for row in self.passages]
                    vectors = [unit_vector(vector) for vector in self.embed(documents)]
                    if len(vectors) != len(self.passages) or len({len(vector) for vector in vectors}) != 1:
                        raise ValueError("文件的向量數量或維度不一致。")
                    # 確認整批資料都能使用再存入快取，讓暫時失敗的請求可以重試。
                    self.vectors = vectors
                vectors = self.vectors
            query_vector, = self.embed([question])
            query_vector = unit_vector(query_vector)
            # 向量都正規化後，內積就是餘弦相似度。這裡比對整個文件庫。
            scores = [fsum(a * b for a, b in zip(query_vector, vector, strict=True)) for vector in vectors]
        except (TypeError, ValueError, OverflowError) as error:
            raise ModelUnavailable("無法比較問題和文件的搜尋向量。") from error
        positions = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
        return [self.passages[index] for index in positions[:self.limit]]
