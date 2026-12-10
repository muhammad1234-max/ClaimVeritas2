"""Offline GPT-OSS ordinary token counts, distinct from server-reported usage.

GPT-OSS Harmony uses o200k_base ordinary BPE ranks/pattern. Special-token-like user
strings are ordinary data. Server chat/schema framing is estimated, not observed.
No network/cache fallback is permitted by this loader.
"""

import base64
import hashlib
import io
import json
from importlib.metadata import version

from app.core.budget import BudgetDenied

VOCAB_SHA256 = "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d"
STAGE_INPUT_CAPS = {"Decomposition": 1024, "Selection": 5632, "Assessment": 2048}
# o200k_base pattern from OpenAI tiktoken (MIT), used unchanged by GPT-OSS Harmony.
PATTERN = "|".join(
    [
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
        r"\p{N}{1,3}",
        r" ?[^\s\p{L}\p{N}]+[\r\n/]*",
        r"\s*[\r\n]+",
        r"\s+(?!\S)",
        r"\s+",
    ]
)


class ContextBudgetExceeded(BudgetDenied):
    """Required unchanged context cannot fit; route to review, never trim it."""


def validate_vocabulary(cache_file):
    """Check the pinned vocabulary before admitting work without building an encoder."""
    if version("tiktoken") != "0.14.0":
        raise BudgetDenied("Pinned GPT-OSS tokenizer version required")
    try:
        with cache_file.open("rb") as handle:
            raw = handle.read(8000001)
        if len(raw) > 8000000 or hashlib.sha256(raw).hexdigest() != VOCAB_SHA256:
            raise ValueError()
    except (OSError, ValueError):
        raise BudgetDenied("Pinned local GPT-OSS vocabulary unavailable") from None
    return raw


class GroqTokenCounter:
    def __init__(self, cache_file):
        import tiktoken

        raw = validate_vocabulary(cache_file)
        try:
            ranks = {
                base64.b64decode(token, validate=True): int(rank)
                for token, rank in (line.split() for line in io.BytesIO(raw))
            }
        except ValueError:
            raise BudgetDenied("Pinned local GPT-OSS vocabulary unavailable") from None
        self.encoder = tiktoken.Encoding(
            name="claimveritas_o200k_ordinary",
            pat_str=PATTERN,
            mergeable_ranks=ranks,
            special_tokens={},
        )
        self.sha256 = VOCAB_SHA256

    def measure(self, body):
        wire = json.dumps(body, ensure_ascii=True, allow_nan=False).encode()
        counted = len(self.encoder.encode_ordinary(wire.decode()))
        return {
            "wire_bytes": len(wire),
            "byte_framing_allocation_units": len(wire) + 512,
            "serialized_ordinary_tokens": counted,
            "estimated_input_tokens": counted + 512,
            "framing_allowance": 512,
            "tokenizer_sha256": self.sha256,
        }
