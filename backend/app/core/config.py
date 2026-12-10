"""Safe defaults: boot and test without secrets, network or a downloaded model."""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSIONS = 384
MAX_INPUT_CHARACTERS = 1500
MAX_ATOMIC_CLAIMS = 5
MAX_REFERENCE_HOPS = 2
MAX_REFORMULATIONS = 1
CONFIG_ROOT = Path(__file__).resolve().parents[3]
if not (CONFIG_ROOT / "data").is_dir():
    CONFIG_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=CONFIG_ROOT / ".env", extra="ignore", frozen=True)

    database_url: SecretStr = SecretStr(
        "postgresql+psycopg://claimveritas:local-demo-only@127.0.0.1:5432/claimveritas"
    )
    live_llm_enabled: bool = False
    local_review_enabled: bool = False
    local_progress_directory: str = ""
    hosted_public_investigations: bool = False
    hosted_workspace_origin: str = Field(
        default="", pattern=r"^(?:https://[A-Za-z0-9][A-Za-z0-9.-]*[A-Za-z0-9])?$"
    )
    app_inference_mode: Literal["mock", "openai", "groq"] = "mock"
    openai_session_id: str = ""
    llm_provider: str = "openai"
    llm_model: str = "gpt-6.1-sol"
    llm_api_key: SecretStr = SecretStr("")
    openai_api_key: SecretStr = SecretStr("")
    groq_api_key: SecretStr = SecretStr("")
    gemini_api_key: SecretStr = SecretStr("")
    gemini_free_tier_confirmed: bool = False
    openrouter_api_key: SecretStr = SecretStr("")
    local_owner_key: SecretStr = SecretStr("")
    groq_free_tier_confirmed: bool = False
    groq_api_base: Literal["https://api.groq.com/openai/v1"] = "https://api.groq.com/openai/v1"
    llm_max_input_tokens: int = Field(default=4096, ge=1, le=30000)
    llm_max_output_tokens: int = Field(default=1024, ge=1, le=8192)
    llm_timeout_seconds: float = Field(default=30, gt=0, le=30, allow_inf_nan=False)
    llm_max_retries: Literal[0] = 0
    llm_max_calls: int = Field(default=0, ge=0, le=26)
    llm_max_total_tokens: int = Field(default=0, ge=0)
    llm_max_tokens_per_call: int = Field(default=4096, ge=1, le=32768)

    def provider_key(self) -> SecretStr:
        if self.llm_provider == "groq":
            return self.groq_api_key
        return self.openai_api_key if self.openai_api_key.get_secret_value() else self.llm_api_key
