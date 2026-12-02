"""ingest 파이프라인 설정. 경로는 레포 루트(실행 위치) 기준 상대경로가 기본이다."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class IngestSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="INGEST_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_ignore_empty=True,
    )

    raw_dir: Path = Path("data/raw")  # 적재 입력 (원천 데이터만)
    out_dir: Path = Path("data/ingest_out")  # 단계별 산출물
    world_path: Path = Path("data/world/world.yaml")  # 세계관 (추출 프롬프트 마스터 목록)
    extract_concurrency: int = Field(default=4, ge=1)  # extract 단계 동시 LLM 호출 수
    # mask_log의 value_hmac 키 (env_prefix 없이 PII_HASH_KEY). mask 단계에서 필수
    pii_hash_key: SecretStr | None = Field(default=None, validation_alias="PII_HASH_KEY")

    def require_pii_hash_key(self) -> bytes:
        if self.pii_hash_key is None or not self.pii_hash_key.get_secret_value():
            raise ValueError("PII_HASH_KEY가 설정되지 않았습니다 (.env에 추가)")
        return self.pii_hash_key.get_secret_value().encode("utf-8")


@lru_cache
def get_ingest_settings() -> IngestSettings:
    return IngestSettings()
