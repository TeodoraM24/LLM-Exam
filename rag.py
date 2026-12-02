"""
Minimal hand-written RAG engine (no vector database, no framework).

Pipeline:
  0. read_document()  extract plain text from .md, .txt, .pdf or .pptx files
  1. chunk_text()   split documents into overlapping, paragraph-aligned chunks
  2. embed()        turn text into vectors with a local embedding model
  3. build_index()  embed all chunks, L2-normalise, save as JSON
  4. Index.retrieve()  embed the query, rank chunks by cosine similarity

Because all vectors are normalised to length 1, cosine similarity is simply a
dot product: score = chunk_vector . query_vector  (range -1..1, higher = closer).
"""

import json
import re
from pathlib import Path

import numpy as np
import requests

import config


# --- Ollama helpers ---------------------------------------------------------

def embed(texts: list[str], prefix: str = "") -> np.ndarray:
    """Embed a list of strings; returns an (n, dim) array of unit vectors."""
    response = requests.post(
        f"{config.OLLAMA_URL}/api/embed",
        json={"model": config.EMBED_MODEL, "input": [prefix + t for t in texts]},
        timeout=600,
    )
    response.raise_for_status()
    vectors = np.array(response.json()["embeddings"], dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)


def chat(system: str, user: str, temperature: float, model: str | None = None) -> str:
    """One non-streaming chat call to the local LLM."""
    response = requests.post(
        f"{config.OLLAMA_URL}/api/chat",
        json={
            "model": model or config.GEN_MODEL,
            "stream": False,
            "options": {"temperature": temperature},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        },
        timeout=600,
    )
    response.raise_for_status()
    return response.json()["message"]["content"].strip()


def chat_with_tools(messages: list[dict], tools: list[dict], temperature: float) -> dict:
    """One chat call that lets the model request tool calls (Ollama tool calling).
    Returns the assistant message dict, which may contain 'tool_calls'."""
    response = requests.post(
        f"{config.OLLAMA_URL}/api/chat",
        json={
            "model": config.GEN_MODEL,
            "stream": False,
            "options": {"temperature": temperature},
            "messages": messages,
            "tools": tools,
        },
        timeout=600,
    )
    response.raise_for_status()
    return response.json()["message"]


# --- Chunking ---------------------------------------------------------------

def _split_long(paragraph: str, size: int) -> list[str]:
    """Split a paragraph longer than `size` at sentence ends (or, failing that,
    at the size limit). PDF text often has no blank lines, so a whole page can
    arrive as one 'paragraph'; this keeps every chunk within the size limit."""
    if len(paragraph) <= size:
        return [paragraph]
    pieces, current = [], ""
    for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
        while len(sentence) > size:                  # one very long sentence
            if current:
                pieces.append(current)
                current = ""
            pieces.append(sentence[:size])
            sentence = sentence[size:]
        if current and len(current) + len(sentence) + 1 > size:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}" if current else sentence
    if current:
        pieces.append(current)
    return pieces


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Pack whole paragraphs into chunks of at most `size` characters.
    Each chunk starts with the last `overlap` characters of the previous one,
    so a sentence cut at a boundary still appears intact in one chunk."""
    paragraphs = [piece
                  for p in text.split("\n\n") if p.strip()
                  for piece in _split_long(p.strip(), size)]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        if current and len(current) + len(paragraph) + 2 > size:
            chunks.append(current)
            current = current[-overlap:] + "\n\n" + paragraph if overlap else paragraph
        else:
            current = f"{current}\n\n{paragraph}" if current else paragraph
    if current:
        chunks.append(current)
    return chunks


# --- Reading source files ----------------------------------------------------

SUPPORTED_EXTENSIONS = (".md", ".txt", ".pdf", ".pptx")


def _read_pdf(path: Path) -> str:
    """One paragraph block per page, marked with its page number so the model
    can cite it. Line breaks inside a page are joined into running text."""
    from pypdf import PdfReader          # imported here: only needed for PDFs
    pages = []
    for number, page in enumerate(PdfReader(path).pages, start=1):
        raw = page.extract_text() or ""
        # keep blank lines as paragraph breaks, join the remaining line breaks
        paragraphs = [" ".join(line.strip() for line in block.splitlines() if line.strip())
                      for block in re.split(r"\n\s*\n", raw)]
        body = "\n\n".join(p for p in paragraphs if p)
        if body:
            pages.append(f"[Page {number}]\n\n{body}")
    return "\n\n".join(pages)


def _read_pptx(path: Path) -> str:
    """One paragraph per slide (title, bullet text, tables) plus its speaker
    notes, marked with the slide number."""
    from pptx import Presentation        # imported here: only needed for .pptx
    slides = []
    for number, slide in enumerate(Presentation(path).slides, start=1):
        lines = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                lines += [p.text.strip() for p in shape.text_frame.paragraphs if p.text.strip()]
            elif getattr(shape, "has_table", False) and shape.has_table:
                for row in shape.table.rows:
                    cells = [c.text.strip() for c in row.cells if c.text.strip()]
                    if cells:
                        lines.append(" | ".join(cells))
        if slide.has_notes_slide:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                lines.append(f"Notes: {notes}")
        if lines:
            slides.append(f"[Slide {number}] " + "\n".join(lines))
    return "\n\n".join(slides)


def read_document(path: Path) -> str:
    """Return the plain text of a supported file."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _read_pdf(path)
    if suffix == ".pptx":
        return _read_pptx(path)
    return path.read_text(encoding="utf-8")


def load_markdown_chunks(directory: str) -> list[dict]:
    """Read every supported file (.md, .txt, .pdf, .pptx) in `directory` and
    return chunk records. The name is kept so existing callers still work."""
    records = []
    paths = sorted(p for p in Path(directory).iterdir()
                   if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)
    for path in paths:
        try:
            text = read_document(path)
        except Exception as exc:          # a broken file should not stop the whole build
            print(f"  skipped {path.name}: {exc}")
            continue
        if not text.strip():
            print(f"  skipped {path.name}: no extractable text (scanned PDF?)")
            continue
        for i, chunk in enumerate(chunk_text(text, config.CHUNK_SIZE, config.CHUNK_OVERLAP)):
            records.append({"source": path.name, "chunk_id": i, "text": chunk})
    return records


# --- Index ------------------------------------------------------------------

def build_index(records: list[dict], index_path: str) -> None:
    """Embed every record's text and save records + vectors to a JSON file."""
    vectors = embed([r["text"] for r in records], prefix=config.DOC_PREFIX)
    Path(index_path).parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "embed_model": config.EMBED_MODEL,
        "records": records,
        "vectors": vectors.tolist(),
    }
    Path(index_path).write_text(json.dumps(payload), encoding="utf-8")
    print(f"Indexed {len(records)} chunks -> {index_path}")


class Index:
    def __init__(self, index_path: str):
        payload = json.loads(Path(index_path).read_text(encoding="utf-8"))
        self.records = payload["records"]
        self.vectors = np.array(payload["vectors"], dtype=np.float32)

    def retrieve(self, query: str, k: int) -> list[dict]:
        """Return the k most similar records, each with a 'score' field."""
        query_vector = embed([query], prefix=config.QUERY_PREFIX)[0]
        scores = self.vectors @ query_vector          # cosine similarity
        top = np.argsort(scores)[::-1][:k]
        return [{**self.records[i], "score": float(scores[i])} for i in top]
