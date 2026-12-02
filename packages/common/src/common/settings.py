"""서비스 공통 설정 로더.

값은 환경변수 → `.env` 순서로 읽는다. 시크릿은 코드에 기본값으로 두지 않는다.
각 기능이 필요로 하는 값의 필수 여부는 그 기능을 구현할 때 검증한다.
"""

from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # env_ignore_empty: `.env.example`을 복사해 비워 둔 키(`KEY=`)는 기본값을 쓴다.
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", env_ignore_empty=True
    )

    app_env: str = "local"

    # PostgreSQL
    database_url: SecretStr | None = None

    # Azure OpenAI
    azure_openai_endpoint: str | None = None
    azure_openai_api_key: SecretStr | None = None
    azure_openai_api_version: str | None = None
    azure_openai_chat_deployment: str | None = None
    azure_openai_embedding_deployment: str | None = None

    # LLM 호출 정책 (common.llm)
    llm_max_retries: int = Field(default=3, ge=0)  # 최초 호출 제외 재시도 횟수
    llm_retry_base_delay_seconds: float = Field(default=1.0, ge=0)  # 지수 백오프 시작값
    llm_embed_batch_size: int = Field(default=64, ge=1)

    # 채팅 모델 단가, USD / 1M 토큰 (비우면 비용 None)
    llm_price_input_usd_per_1m: float | None = None
    llm_price_cached_input_usd_per_1m: float | None = None
    llm_price_output_usd_per_1m: float | None = None
    # 임베딩 모델(AZURE_OPENAI_EMBEDDING_DEPLOYMENT) 단가, USD / 1M 입력 토큰 (비우면 비용 None)
    embed_price_usd_per_1m: float | None = None

    # Neo4j
    neo4j_uri: str | None = None
    neo4j_user: str | None = None
    neo4j_password: SecretStr | None = None
    neo4j_trusted_ca: str | None = None  # 루트 CA 파일 경로 (선택)

    # Langfuse
    langfuse_host: str | None = None
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
