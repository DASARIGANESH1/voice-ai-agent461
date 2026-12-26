"""RAG over the mock FAQ + price list (docs/faq.md, docs/price_list.md).

Implementation notes (review-friendly):
* Documents are chunked by Markdown ``##`` headings.
* Embeddings are a tiny in-house TF-IDF embedder: the corpus is ~10 short
  chunks, so a dense TF-IDF vector store is accurate, free, offline and
  easy to explain ("words that appear in the question and the chunk raise
  its cosine score"). It plugs into LangChain's ``InMemoryVectorStore``
  and its retriever, exactly as a hosted embedding model would.
* Answers are returned **only** from retrieved text. Below a similarity
  threshold — or when the retrieved chunk itself says the fact is not
  known (exact repair cost) — the agent escalates to a human instead of
  inventing an answer.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore

ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = ROOT / "docs"

_STOP = {
    "the", "a", "an", "is", "are", "will", "be", "to", "of", "and", "or",
    "how", "much", "much", "what", "when", "can", "i", "you", "my", "me",
    "for", "on", "in", "at", "it", "this", "that", "please", "ka", "kya",
    "do", "does", "did", "your", "sell", "buy", "will", "would", "there",
}


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP and len(t) > 1]


class TfidfEmbeddings(Embeddings):
    """Deterministic TF-IDF embeddings over a fixed corpus vocabulary."""

    def __init__(self, corpus: list[str]):
        self.vocab: dict[str, int] = {}
        df: dict[str, int] = {}
        tokenised = [_tokens(d) for d in corpus]
        for toks in tokenised:
            for tok in set(toks):
                if tok not in self.vocab:
                    self.vocab[tok] = len(self.vocab)
                df[tok] = df.get(tok, 0) + 1
        n = max(len(corpus), 1)
        self.idf = {tok: math.log((n + 1) / (count + 1)) + 1.0 for tok, count in df.items()}

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * len(self.vocab)
        for tok in _tokens(text):
            idx = self.vocab.get(tok)
            if idx is not None:
                vec[idx] += self.idf.get(tok, 1.0)
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def load_chunks() -> list[Document]:
    chunks: list[Document] = []
    for filename in ("faq.md", "price_list.md"):
        path = DOCS_DIR / filename
        current_title, buf = None, []

        def flush():
            if current_title and buf:
                body = " ".join(buf).strip()
                chunks.append(
                    Document(
                        page_content=f"{current_title}: {body}",
                        metadata={
                            "source": filename,
                            "heading": current_title,
                            "unknown_exact_cost": "exact repair cost is not known" in body.lower(),
                        },
                    )
                )

        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("## "):
                flush()
                current_title, buf = line[3:].strip(), []
            elif current_title is not None and line.strip() and not line.startswith(">"):
                buf.append(line.strip())
        flush()
    return chunks


class RagAgent:
    def __init__(self, threshold: float = 0.08):
        self.threshold = threshold
        self.chunks = load_chunks()
        self.embeddings = TfidfEmbeddings([c.page_content for c in self.chunks])
        self.vectorstore = InMemoryVectorStore.from_documents(self.chunks, self.embeddings)
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 3})

    def answer(self, query: str) -> dict:
        """Return {answer, escalate, source, score} — never invents facts."""
        try:
            scored = self.vectorstore.similarity_search_with_score(query, k=3)
        except Exception:
            scored = []
        if not scored or scored[0][1] < self.threshold:
            return {
                "answer": "I don't have that information in our FAQ or price list, "
                          "so I will pass this to a human from our team.",
                "escalate": True,
                "source": None,
                "score": 0.0,
            }
        doc, score = scored[0]
        lowered_query = query.lower()
        asks_exact_cost = (
            doc.metadata.get("unknown_exact_cost")
            or ("repair" in lowered_query and ("cost" in lowered_query or "charge" in lowered_query or "how much" in lowered_query))
        )
        body = doc.page_content.split(":", 1)[-1].strip()
        if asks_exact_cost:
            return {
                "answer": "The exact repair cost is not known before inspection, because it "
                          "depends on the fault found and any spare parts needed. I can share "
                          "the inspection fee from our price list, but I will pass the exact "
                          "cost question to a human. (Source: " + doc.metadata.get("source", "") + ")",
                "escalate": True,
                "source": doc.metadata.get("source"),
                "score": float(score),
            }
        return {
            "answer": body + " (Source: " + doc.metadata.get("source", "") + ")",
            "escalate": False,
            "source": doc.metadata.get("source"),
            "score": float(score),
        }
