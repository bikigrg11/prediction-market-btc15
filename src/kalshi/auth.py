"""Kalshi API request signing (RSA-PSS / SHA-256).

Each authenticated request carries three headers:
  KALSHI-ACCESS-KEY        — the API key id
  KALSHI-ACCESS-TIMESTAMP  — unix time in milliseconds
  KALSHI-ACCESS-SIGNATURE  — base64(RSA-PSS(sign(timestamp + METHOD + path)))

The signed path is the full request path (including /trade-api/v2) with the
query string stripped.
"""
import base64
import time
from pathlib import Path

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding


class KalshiSigner:
    def __init__(self, api_key_id: str, private_key_path: Path):
        self.api_key_id = api_key_id
        if not private_key_path.exists():
            raise FileNotFoundError(
                f"Private key not found at {private_key_path}. "
                "Download it from kalshi.com -> Account -> API Keys and place it there "
                "(see secrets/README.md)."
            )
        with open(private_key_path, "rb") as f:
            self._key = serialization.load_pem_private_key(f.read(), password=None)

    def headers(self, method: str, path: str) -> dict:
        path = path.split("?")[0]
        ts = str(int(time.time() * 1000))
        message = f"{ts}{method.upper()}{path}".encode()
        signature = self._key.sign(
            message,
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=padding.PSS.DIGEST_LENGTH,
            ),
            hashes.SHA256(),
        )
        return {
            "KALSHI-ACCESS-KEY": self.api_key_id,
            "KALSHI-ACCESS-TIMESTAMP": ts,
            "KALSHI-ACCESS-SIGNATURE": base64.b64encode(signature).decode(),
        }
