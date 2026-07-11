"""Load .env credentials and config.yaml settings."""
from __future__ import annotations

import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")

API_KEY_ID = os.getenv("KALSHI_API_KEY_ID", "")
PRIVATE_KEY_PATH = PROJECT_ROOT / os.getenv(
    "KALSHI_PRIVATE_KEY_PATH", "secrets/kalshi_private_key.pem"
)

BASE_URLS = {
    "prod": "https://api.elections.kalshi.com/trade-api/v2",
    "demo": "https://demo-api.kalshi.co/trade-api/v2",
}

DATA_DIR = PROJECT_ROOT / "data"


def load_config(path: Path | None = None) -> dict:
    with open(path or PROJECT_ROOT / "config.yaml") as f:
        return yaml.safe_load(f)
