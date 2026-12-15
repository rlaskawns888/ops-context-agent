"""질문 임베딩 파일 캐시. 키 = sha256(질문 + "\\n" + 임베딩 배포명), 키 1개 = JSON 파일 1개.

저장 위치는 호출 측이 정한다 (평가 실행은 레포 루트 .cache/query_embeddings/, gitignore).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


def cache_key(question: str, deployment: str) -> str:
    return hashlib.sha256(f"{question}\n{deployment}".encode()).hexdigest()


class FileEmbeddingCache:
    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)

    def _path(self, key: str) -> Path:
        return self.directory / f"{key}.json"

    def get(self, key: str) -> list[float] | None:
        path = self._path(key)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))["embedding"]

    def put(self, key: str, vector: list[float], *, question: str, deployment: str) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self._path(key)
        tmp = path.with_suffix(".tmp")
        payload = {"question": question, "deployment": deployment, "embedding": vector}
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
