"""Pinned local CPU encoder, lossless source spans and bounded token chunks."""

import hashlib
import json
import math
import urllib.request
from importlib.metadata import version
from pathlib import Path

from app.core.config import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL

CHUNKER_VERSION = "token-offset-v1"
AGGREGATION = "normalized-token-weighted-mean-v1"


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def profile_id(pin: dict) -> str:
    return digest(canonical(pin).encode())


def load_pin(path: Path) -> dict:
    pin = json.loads(path.read_text(encoding="utf-8"))
    if (
        pin["model_id"] != EMBEDDING_MODEL
        or pin["dimensions"] != EMBEDDING_DIMENSIONS
        or pin["max_chunk_tokens"] != 480
        or pin["chunker_version"] != CHUNKER_VERSION
        or pin["aggregation"] != AGGREGATION
        or pin["provider"] != "CPUExecutionProvider"
    ):
        raise ValueError("Unsupported embedding model/profile policy.")
    return pin


def cache_path(cache: Path, pin: dict) -> Path:
    revision = pin["revision"]
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("Expected immutable model revision.")
    return cache / revision


def validate_cache(cache: Path, pin: dict) -> Path:
    folder = cache_path(cache, pin)
    for name, record in pin["files"].items():
        if Path(name).name != name:
            raise ValueError("Invalid model file name.")
        path = folder / name
        if not path.is_file():
            raise FileNotFoundError("Pinned embedding cache missing; run prepare-model explicitly.")
        with path.open("rb") as handle:
            if path.stat().st_size != record["bytes"] or (
                hashlib.file_digest(handle, "sha256").hexdigest() != record["sha256"]
            ):
                raise ValueError(f"Embedding cache checksum mismatch: {name}")
    return folder


def prepare_cache(cache: Path, pin: dict) -> dict:
    """Only this explicit operation may download model files; corrupt files fail closed."""
    folder = cache_path(cache, pin)
    folder.mkdir(parents=True, exist_ok=True)
    if pin["repository"] != "Qdrant/bge-small-en-v1.5-onnx-Q":
        raise ValueError("Unexpected model repository.")
    for name, record in pin["files"].items():
        if Path(name).name != name:
            raise ValueError("Invalid model file name.")
        target = folder / name
        if not target.exists():
            url = f"https://huggingface.co/{pin['repository']}/resolve/{pin['revision']}/{name}"
            with urllib.request.urlopen(url, timeout=60) as response:
                raw = response.read(record["bytes"] + 1)
            if len(raw) != record["bytes"] or digest(raw) != record["sha256"]:
                raise ValueError(f"Downloaded embedding file failed validation: {name}")
            temporary = target.with_suffix(target.suffix + ".download")
            temporary.write_bytes(raw)
            temporary.replace(target)
    validate_cache(cache, pin)
    return {
        "revision": pin["revision"],
        "files": len(pin["files"]),
        "bytes": sum(f["bytes"] for f in pin["files"].values()),
    }


def normalized(vector) -> list[float]:
    values = [float(v) for v in vector]
    if len(values) != EMBEDDING_DIMENSIONS or not all(math.isfinite(v) for v in values):
        raise ValueError("Expected 384 finite embedding dimensions.")
    norm = math.sqrt(math.fsum(v * v for v in values))
    if norm <= 1e-12:
        raise ValueError("Zero embedding is invalid for cosine comparison.")
    return [v / norm for v in values]


def vector_literal(vector) -> str:
    values = [float(v) for v in vector]
    if len(values) != EMBEDDING_DIMENSIONS or not all(math.isfinite(v) for v in values):
        raise ValueError("Expected 384 finite embedding dimensions.")
    if math.fsum(v * v for v in values) <= 1e-12:
        raise ValueError("Zero vector is invalid.")
    return "[" + ",".join(format(v, ".10g") for v in values) + "]"


def weighted_mean(chunks: list[dict]) -> list[float]:
    return normalized(
        [
            math.fsum(c["embedding"][i] * c["token_count"] for c in chunks)
            for i in range(EMBEDDING_DIMENSIONS)
        ]
    )


def chunk_spans(raw_text: str, tokenizer, limit: int = 480) -> list[dict]:
    """Partition original text contiguously; no normalization or discarded tail text."""
    if not 1 <= limit <= 480:
        raise ValueError("Chunk token limit must be between 1 and 480.")
    if not raw_text.strip():
        raise ValueError("Cannot embed empty/whitespace-only section.")
    spans = []
    start = 0
    while start < len(raw_text):
        encoding = tokenizer.encode(raw_text[start:], add_special_tokens=False)
        if not encoding.ids:
            raise ValueError("Cannot embed empty/whitespace-only section.")
        end = (
            len(raw_text) if len(encoding.ids) <= limit else start + encoding.offsets[limit - 1][1]
        )
        # Prefer a complete word boundary when the token boundary bisects a word.
        if end < len(raw_text):
            boundary = max(
                raw_text.rfind(c, max(start, end - 100), end) for c in (" ", "\n", "\xa0")
            )
            if boundary > start:
                end = boundary + 1
        if end <= start:
            raise ValueError("Tokenizer did not advance the source span.")
        count = len(tokenizer.encode(raw_text[start:end], add_special_tokens=False).ids)
        if not 0 < count <= limit:
            raise ValueError("Tokenizer chunk exceeds the configured input limit.")
        spans.append(
            {
                "ordinal": len(spans),
                "start": start,
                "end": end,
                "token_count": count,
                "raw_sha256": digest(raw_text[start:end].encode()),
            }
        )
        start = end
    return spans


class FastEmbedCPU:
    def __init__(self, cache: Path, pin: dict) -> None:
        folder = validate_cache(cache, pin)  # No library fallback/download if absent/corrupt.
        for package, key in [
            ("fastembed", "fastembed_version"),
            ("tokenizers", "tokenizers_version"),
            ("onnxruntime", "onnxruntime_version"),
        ]:
            if version(package) != pin[key]:
                raise ValueError(f"Pinned encoder dependency mismatch: {package}")
        import onnxruntime
        from fastembed import TextEmbedding
        from tokenizers import Tokenizer

        onnxruntime.disable_telemetry_events()
        self.model = TextEmbedding(
            model_name=pin["model_id"],
            cache_dir=str(cache),
            threads=2,
            providers=["CPUExecutionProvider"],
            specific_model_path=str(folder),
            local_files_only=True,
            enable_cpu_mem_arena=False,
        )
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.pin = pin

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [normalized(v) for v in self.model.embed(texts, batch_size=16, parallel=None)]

    def query_vector(self, text: str) -> list[float]:
        if not text.strip() or len(text) > 1500:
            raise ValueError("Diagnostic query must contain 1–1500 characters.")
        if len(self.tokenizer.encode(text, add_special_tokens=False).ids) > 480:
            raise ValueError("Diagnostic query exceeds the pinned token budget.")
        return normalized(next(iter(self.model.query_embed(text))))


def prepare_embeddings(sections: list[dict], encoder, progress=None) -> dict:
    chunks = []
    text_by_hash = {}
    by_section = {}
    for section in sections:
        planned = chunk_spans(section["raw_text"], encoder.tokenizer)
        for chunk in planned:
            chunk.update(section_id=section["id"], source_sha256=section["raw_sha256"])
            text_by_hash.setdefault(
                chunk["raw_sha256"], section["raw_text"][chunk["start"] : chunk["end"]]
            )
        chunks.extend(planned)
        by_section[section["id"]] = planned
    hashes = list(text_by_hash)
    vectors = {}
    for offset in range(0, len(hashes), 16):
        batch = hashes[offset : offset + 16]
        results = encoder.embed([text_by_hash[h] for h in batch])
        if len(results) != len(batch):
            raise ValueError("Encoder returned an unexpected vector count.")
        vectors.update(zip(batch, results, strict=True))
        if progress:
            progress(min(offset + 16, len(hashes)), len(hashes))
    for chunk in chunks:
        chunk["embedding"] = normalized(vectors[chunk["raw_sha256"]])
    aggregates = [
        {
            "section_id": s["id"],
            "source_sha256": s["raw_sha256"],
            "chunk_count": len(by_section[s["id"]]),
            "embedding": weighted_mean(by_section[s["id"]]),
        }
        for s in sections
    ]
    return {"chunks": chunks, "sections": aggregates}
