from __future__ import annotations

import os
import secrets
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    openai_api_key: str
    openai_model: str
    opendart_api_key: str
    data_go_kr_api_key: str
    hitl_mode: str
    telegram_bot_token: str
    telegram_chat_id: str
    person_hmac_salt: str
    postgres_dsn: str
    neo4j_uri: str
    neo4j_user: str
    neo4j_password: str
    data_dir: Path


def ensure_person_hmac_salt(env_path: Path | None = None, persist: bool = True) -> str:
    """Return PERSON_HMAC_SALT, auto-generating once and appending only if missing."""
    env_file = env_path or (PROJECT_ROOT / ".env")
    if env_file.exists():
        load_dotenv(env_file, override=False)
    existing = os.getenv("PERSON_HMAC_SALT", "").strip()
    if existing:
        return existing

    generated = secrets.token_hex(32)
    os.environ["PERSON_HMAC_SALT"] = generated

    # 기존 .env의 다른 키는 절대 덮어쓰지 않고 비어 있는 PERSON_HMAC_SALT만 채움
    if persist and env_file.exists():
        text = env_file.read_text(encoding="utf-8")
        lines = text.splitlines()
        replaced = False
        for i, line in enumerate(lines):
            if line.strip().startswith("PERSON_HMAC_SALT="):
                if not line.split("=", 1)[1].strip():
                    lines[i] = f"PERSON_HMAC_SALT={generated}"
                    replaced = True
                else:
                    return line.split("=", 1)[1].strip()
        if not replaced:
            lines.append(f"PERSON_HMAC_SALT={generated}")
        env_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return generated


def load_settings(env_path: Path | None = None, persist_salt: bool = False) -> Settings:
    env_file = env_path or (PROJECT_ROOT / ".env")
    if env_file.exists():
        load_dotenv(env_file, override=False)

    pg_host = os.getenv("POSTGRES_HOST", "localhost")
    pg_port = os.getenv("POSTGRES_PORT", "5432")
    pg_db = os.getenv("POSTGRES_DB", "dart_ontology")
    pg_user = os.getenv("POSTGRES_USER", "dart_user")
    pg_pass = os.getenv("POSTGRES_PASSWORD", "dart_pass")

    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip(),
        opendart_api_key=os.getenv("OPENDART_API_KEY", "").strip(),
        data_go_kr_api_key=os.getenv("DATA_GO_KR_API_KEY", "").strip(),
        hitl_mode=os.getenv("HITL_MODE", "cli").strip().lower(),
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
        telegram_chat_id=os.getenv("TELEGRAM_CHAT_ID", "").strip(),
        person_hmac_salt=ensure_person_hmac_salt(env_file, persist=persist_salt),
        postgres_dsn=f"postgresql://{pg_user}:{pg_pass}@{pg_host}:{pg_port}/{pg_db}",
        neo4j_uri=os.getenv("NEO4J_URI", "bolt://localhost:7687").strip(),
        neo4j_user=os.getenv("NEO4J_USER", "neo4j").strip(),
        neo4j_password=os.getenv("NEO4J_PASSWORD", "dart_neo4j_pass").strip(),
        data_dir=PROJECT_ROOT / "data",
    )
