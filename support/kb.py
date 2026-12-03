"""Knowledge base retrieval: split the policy documents into sections and rank them with BM25."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

KB_DIR = Path(__file__).resolve().parent.parent / "kb"
STOP = set("a an and are as at be but by can do does for from has have how i if in is it me my of on or our so "
           "that the their there this to was we what when which who why will with you your".split())


@dataclass
class Chunk:
    id: str          # e.g. "billing#late-fee"
    doc: str         # e.g. "billing"
    title: str
    text: str


def tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for w in words:
        if w in STOP:
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):   # crude plural folding: fees -> fee
            w = w[:-1]
        out.append(w)
    return out


def load_chunks(kb_dir: Path = KB_DIR) -> list[Chunk]:
    """One chunk per `## ` section of every markdown file."""
    chunks = []
    for path in sorted(kb_dir.glob("*.md")):
        for section in re.split(r"^## ", path.read_text(encoding="utf-8"), flags=re.M)[1:]:
            title, _, body = section.partition("\n")
            slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
            chunks.append(Chunk(f"{path.stem}#{slug}", path.stem, title.strip(), body.strip()))
    return chunks


class Retriever:
    """BM25 over section text, with the section title counted twice."""

    def __init__(self, chunks: list[Chunk] | None = None, k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks if chunks is not None else load_chunks()
        self.k1, self.b = k1, b
        self.docs = [Counter(tokens(f"{c.title} {c.title} {c.text}")) for c in self.chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / len(self.lengths)
        df = Counter(term for d in self.docs for term in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        scores = []
        q = tokens(query)
        for i, doc in enumerate(self.docs):
            s = 0.0
            for t in q:
                f = doc.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_len))
            scores.append(s)
        ranked = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]
        return [(self.chunks[i], round(scores[i], 3)) for i in ranked if scores[i] > 0]
