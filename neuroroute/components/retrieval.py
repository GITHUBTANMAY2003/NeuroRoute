"""NovaPay knowledge base: chunk markdown docs, index in local ChromaDB, retrieve top-k."""
from __future__ import annotations

import re
from pathlib import Path

from neuroroute import config

_clients: dict[str, object] = {}
_embedding_fn = None


def _ef():
    """One embedding function for the whole process (it holds the loaded ONNX model)."""
    global _embedding_fn
    if _embedding_fn is None:
        from chromadb.utils import embedding_functions

        _embedding_fn = embedding_functions.DefaultEmbeddingFunction()  # local all-MiniLM-L6-v2
    return _embedding_fn


def warm_up() -> float:
    """Load the embedding model and the index now (call at app startup).

    Returns the ms it took. Never raises: a failure here just means the first
    retrieve() pays the cost instead.
    """
    import time

    start = time.perf_counter()
    try:
        _ef()(["warm up"])  # forces the ONNX model to load
        try:
            if _collection(create=False).count() == 0:
                raise LookupError
        except Exception:  # noqa: BLE001 - missing or empty -> build it
            build_index(config.KB_DIR)
    except Exception:  # noqa: BLE001
        pass
    return (time.perf_counter() - start) * 1000


def _client():
    import chromadb
    from chromadb.config import Settings

    path = str(config.CHROMA_DIR)
    if path not in _clients:
        _clients[path] = chromadb.PersistentClient(
            path=path, settings=Settings(anonymized_telemetry=False))
    return _clients[path]


def _collection(create: bool):
    client = _client()
    ef = _ef()
    if create:
        return client.get_or_create_collection(
            config.KB_COLLECTION, embedding_function=ef, metadata={"hnsw:space": "cosine"})
    return client.get_collection(config.KB_COLLECTION, embedding_function=ef)


def chunk_markdown(text: str, max_chars: int | None = None) -> list[str]:
    """Paragraph-packed chunks of <= max_chars, each prefixed with the doc title."""
    max_chars = max_chars or config.RETRIEVAL_CHUNK_CHARS
    lines = text.replace("**", "").strip().splitlines()  # plain text: fewer tokens
    title = lines[0].lstrip("# ").strip() if lines and lines[0].startswith("#") else ""
    body = "\n".join(lines[1:] if title else lines)

    pieces: list[str] = []
    for para in re.split(r"\n\s*\n", body):
        para = para.strip()
        if not para:
            continue
        if len(para) <= max_chars:
            pieces.append(para)
            continue
        sentence_buf = ""
        for sentence in re.split(r"(?<=[.!?])\s+", para):
            if sentence_buf and len(sentence_buf) + len(sentence) + 1 > max_chars:
                pieces.append(sentence_buf)
                sentence_buf = sentence
            else:
                sentence_buf = f"{sentence_buf} {sentence}".strip()
        if sentence_buf:
            pieces.append(sentence_buf)

    chunks: list[str] = []
    buf = ""
    for piece in pieces:
        if buf and len(buf) + len(piece) + 2 > max_chars:
            chunks.append(buf)
            buf = piece
        else:
            buf = f"{buf}\n\n{piece}" if buf else piece
    if buf:
        chunks.append(buf)
    return [f"[{title}] {c}" if title else c for c in chunks]


def build_index(kb_dir: str | Path = "data/kb") -> None:
    """(Re)build the collection from every .md file in kb_dir; persists to chroma_db/."""
    kb_path = Path(kb_dir)
    if not kb_path.is_absolute():
        kb_path = config.ROOT / kb_path
    client = _client()
    try:
        client.delete_collection(config.KB_COLLECTION)
    except Exception:  # noqa: BLE001 - did not exist yet
        pass
    collection = _collection(create=True)

    ids, docs, metas = [], [], []
    for path in sorted(kb_path.glob("*.md")):
        for i, chunk in enumerate(chunk_markdown(path.read_text(encoding="utf-8"))):
            ids.append(f"{path.stem}#{i}")
            docs.append(chunk)
            metas.append({"source": path.name, "chunk": i})
    if docs:
        collection.add(ids=ids, documents=docs, metadatas=metas)


def retrieve_scored(query: str, k: int = 3) -> list[tuple[str, float]]:
    """Top-k (chunk, similarity) pairs, best first. Similarity = 1 - cosine distance.
    Builds the index on first use; [] on any failure."""
    try:
        try:
            collection = _collection(create=False)
            if collection.count() == 0:
                raise LookupError("empty collection")
        except Exception:  # noqa: BLE001 - missing or empty -> build it
            build_index(config.KB_DIR)
            collection = _collection(create=False)
        result = collection.query(query_texts=[query], n_results=k, include=["documents", "distances"])
        docs = result.get("documents", [[]])[0]
        dists = result.get("distances", [[]])[0]
        return [(d, round(1.0 - float(dist), 4)) for d, dist in zip(docs, dists)]
    except Exception:  # noqa: BLE001 - retrieval must never crash the pipeline
        return []


# Words that don't say what the question is about (incl. the company name, which
# every KB chunk shares and which dominates embedding similarity).
_STOP = set("""a an the is are was were be been being do does did doing have has had of to in on at for
from by with about as into over after before what which who whom whose when where why how much many long
can could should would will shall may might must i me my we our you your it its they them their this that
these there here any some all each per if or and not no yes get got give offer offers provide provides
charge charges cost costs pay pays take takes novapay nova company""".split())


def _stem(word: str) -> str:
    for suffix in ("ing", "es", "s", "ed"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def key_terms(query: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", query.lower()) if w not in _STOP and len(w) >= 3]


def term_coverage(query: str, chunks: list[str]) -> float:
    """Share of the question's key terms found in the retrieved chunks (1.0 if none).

    Measured on 12 covered vs 8 uncovered NovaPay questions (2026-12-05): covered
    0.75-1.00, uncovered 0.00-0.50, while embedding similarity overlapped
    (covered 0.40-0.84, uncovered 0.46-0.67)."""
    terms = key_terms(query)
    if not terms:
        return 1.0
    text = " ".join(chunks).lower()
    return round(sum(_stem(t) in text for t in terms) / len(terms), 3)


def retrieve(query: str, k: int = 3) -> list[str]:
    """Top-k chunks for the query; builds the index on first use; [] on any failure."""
    return [doc for doc, _ in retrieve_scored(query, k)]
