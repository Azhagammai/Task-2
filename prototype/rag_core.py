import argparse
import os
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Dict, Any

import numpy as np
from sentence_transformers import SentenceTransformer

from pypdf import PdfReader
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# OCR imports
try:
	import pypdfium2 as pdfium  # type: ignore
	import pytesseract  # type: ignore
	from PIL import Image  # type: ignore
	HAS_OCR = True
except Exception:
	HAS_OCR = False


DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_LLM_MODEL = "google/flan-t5-small"


@dataclass
class Chunk:
	text: str
	doc_id: str
	page_num: int
	chunk_id: str


def _extract_text_pdf(reader: PdfReader) -> List[Tuple[int, str]]:
	pages: List[Tuple[int, str]] = []
	for i, page in enumerate(reader.pages):
		text = page.extract_text() or ""
		text = re.sub(r"\s+", " ", text).strip()
		pages.append((i + 1, text))
	return pages


def _ocr_page(pdf_path: Path, page_index: int) -> str:
	if not HAS_OCR:
		return ""
	try:
		pdf = pdfium.PdfDocument(str(pdf_path))
		page = pdf.get_page(page_index)
		bitmap = page.render(scale=2.0).to_pil()
		bitmap = bitmap.convert("L")
		text = pytesseract.image_to_string(bitmap)
		text = re.sub(r"\s+", " ", text).strip()
		return text
	except Exception:
		return ""


def read_pdf_text(pdf_path: Path) -> List[Tuple[int, str]]:
	reader = PdfReader(str(pdf_path))
	pages = _extract_text_pdf(reader)
	# Fallback to OCR for pages that look empty/very short
	threshold_len = 40
	fixed: List[Tuple[int, str]] = []
	for page_num, text in pages:
		if len(text) >= threshold_len:
			fixed.append((page_num, text))
			continue
		ocr_text = _ocr_page(pdf_path, page_num - 1)
		fixed.append((page_num, ocr_text if len(ocr_text) > len(text) else text))
	return fixed


def chunk_text(text: str, max_chars: int = 800, overlap: int = 100) -> List[str]:
	if not text:
		return []
	chunks: List[str] = []
	start = 0
	while start < len(text):
		end = min(len(text), start + max_chars)
		chunk = text[start:end]
		chunks.append(chunk)
		if end == len(text):
			break
		start = max(0, end - overlap)
	return chunks


def ingest_pdfs(docs_dir: Path, max_chars: int = 800, overlap: int = 100) -> List[Chunk]:
	chunks: List[Chunk] = []
	for pdf in sorted(docs_dir.glob("**/*.pdf")):
		pages = read_pdf_text(pdf)
		for page_num, page_text in pages:
			for piece in chunk_text(page_text, max_chars=max_chars, overlap=overlap):
				if not piece:
					continue
				chunks.append(
					Chunk(
						text=piece,
						doc_id=pdf.name,
						page_num=page_num,
						chunk_id=str(uuid.uuid4()),
					)
				)
	return chunks


class Embedder:
	def __init__(self, model_name: str = DEFAULT_EMBED_MODEL):
		self.model = SentenceTransformer(model_name)

	def encode(self, texts: List[str]) -> np.ndarray:
		return np.array(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)


class NumpyIndex:
	def __init__(self, embeddings: np.ndarray, metadata: List[Chunk]):
		self.embeddings = embeddings.astype(np.float32)
		self.metadata = metadata

	def search(self, query_emb: np.ndarray, top_k: int = 5) -> List[Tuple[Chunk, float]]:
		query = query_emb.astype(np.float32).reshape(1, -1)
		scores = (self.embeddings @ query.T).ravel()
		if top_k >= len(scores):
			idxs = np.argsort(-scores)
		else:
			k = max(1, top_k)
			idxs_part = np.argpartition(-scores, k - 1)[:k]
			idxs = idxs_part[np.argsort(-scores[idxs_part])]
		results: List[Tuple[Chunk, float]] = []
		for i in idxs:
			results.append((self.metadata[int(i)], float(scores[int(i)])))
		return results


class Generator:
	def __init__(self, model_name: str = DEFAULT_LLM_MODEL):
		self.tokenizer = AutoTokenizer.from_pretrained(model_name)
		self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

	def generate(self, prompt: str, max_new_tokens: int = 256) -> str:
		inputs = self.tokenizer([prompt], return_tensors="pt")
		outputs = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
		return self.tokenizer.decode(outputs[0], skip_special_tokens=True)


def build_context(snippets: List[Tuple[Chunk, float]], max_chars: int = 2400) -> str:
	assembled = []
	current_len = 0
	for chunk, score in snippets:
		citation = f"[source: {chunk.doc_id}, p.{chunk.page_num}]"
		piece = f"{citation}\n{chunk.text}\n"
		if current_len + len(piece) > max_chars:
			break
		assembled.append(piece)
		current_len += len(piece)
	return "\n\n".join(assembled)


def answer_with_citations(query: str, retrieved: List[Tuple[Chunk, float]], generator: Generator, threshold: float = 0.2) -> Dict[str, Any]:
	relevant = [(c, s) for c, s in retrieved if s >= threshold]
	if not relevant:
		return {
			"answer": "I could not find sufficiently relevant information in the documents to answer this. Please try rephrasing or narrowing the question.",
			"citations": [],
		}
	context = build_context(relevant)
	prompt = (
		"You are a helpful assistant. Answer the user using ONLY the provided sources. "
		"Write a concise definition and the primary function in 2–3 sentences. "
		"Include citations like [source: FILENAME, p.X]. If the sources do not contain the answer, say you don't know.\n\n"
		f"Sources:\n{context}\n\nQuestion: {query}\nAnswer:"
	)
	answer = generator.generate(prompt)
	citations = [
		{
			"doc_id": c.doc_id,
			"page": c.page_num,
			"score": s,
			"snippet": c.text[:400],
		}
		for c, s in relevant
	]
	return {"answer": answer, "citations": citations}


@dataclass
class RAGIndex:
	embedder: Embedder
	store: NumpyIndex


def build_index(chunks: List[Chunk], embedder: Embedder) -> RAGIndex:
	texts = [c.text for c in chunks]
	embs = embedder.encode(texts)
	store = NumpyIndex(embeddings=embs, metadata=chunks)
	return RAGIndex(embedder=embedder, store=store)


def retrieve(index: RAGIndex, query: str, top_k: int = 5) -> List[Tuple[Chunk, float]]:
	q_emb = index.embedder.encode([query])[0]
	return index.store.search(q_emb, top_k=top_k)


# CLI helper

def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--docs_dir", type=str, default="doc")
	parser.add_argument("--query", type=str, required=True)
	parser.add_argument("--max_chars", type=int, default=800)
	parser.add_argument("--overlap", type=int, default=100)
	parser.add_argument("--top_k", type=int, default=5)
	parser.add_argument("--threshold", type=float, default=0.2)
	args = parser.parse_args()

	root = Path(os.getcwd())
	docs_dir = (root / args.docs_dir).resolve()
	if not docs_dir.exists():
		raise FileNotFoundError(f"Docs folder not found: {docs_dir}")

	print(f"Ingesting PDFs from: {docs_dir}")
	chunks = ingest_pdfs(docs_dir, max_chars=args.max_chars, overlap=args.overlap)
	print(f"Built {len(chunks)} chunks")

	embedder = Embedder()
	index = build_index(chunks, embedder)

	hits = retrieve(index, args.query, top_k=args.top_k)
	print(f"Retrieved {len(hits)} hits")

	generator = Generator()
	result = answer_with_citations(args.query, hits, generator, threshold=args.threshold)

	print("\n=== ANSWER ===\n")
	print(result["answer"]) 
	print("\n=== CITATIONS ===\n")
	for c in result["citations"]:
		print(f"- {c['doc_id']} p.{c['page']} (score={c['score']:.3f})")


if __name__ == "__main__":
	main()
