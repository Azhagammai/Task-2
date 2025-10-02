import os
from pathlib import Path
from typing import List, Tuple

import streamlit as st

from rag_core import (
	ingest_pdfs,
	Embedder,
	build_index,
	retrieve,
	Generator,
	answer_with_citations,
)


st.set_page_config(page_title="RAG QA (Docs)", page_icon="📄", layout="wide")

st.title("RAG + LLM: Technical Docs Q&A")

with st.sidebar:
	st.header("Settings")
	default_docs_dir = "doc"
	docs_dir = st.text_input("Documents folder", value=default_docs_dir, help="Relative to project root, e.g., doc or prototype/docs")
	max_chars = st.number_input("Chunk size (chars)", min_value=200, max_value=2000, value=800, step=50)
	overlap = st.number_input("Chunk overlap (chars)", min_value=0, max_value=500, value=100, step=10)
	top_k = st.number_input("Top K retrieve", min_value=1, max_value=20, value=5, step=1)
	threshold = st.slider("Relevance threshold", 0.0, 1.0, 0.2, 0.05)
	build_index_btn = st.button("Build/Refresh Index", type="primary")

if "index" not in st.session_state:
	st.session_state.index = None
	st.session_state.chunks_count = 0

root = Path(os.getcwd())
resolved_docs = (root / docs_dir).resolve()

if build_index_btn:
	with st.spinner(f"Ingesting PDFs from: {resolved_docs}"):
		try:
			chunks = ingest_pdfs(resolved_docs, max_chars=int(max_chars), overlap=int(overlap))
			embedder = Embedder()
			st.session_state.index = build_index(chunks, embedder)
			st.session_state.chunks_count = len(chunks)
			st.success(f"Index built with {len(chunks)} chunks")
		except Exception as e:
			st.error(f"Failed to build index: {e}")

query = st.text_input("Ask a question about the documents", value="", placeholder="e.g., What does a sudden draft drop indicate?")
ask = st.button("Answer")

if ask:
	if st.session_state.index is None:
		st.warning("Please build the index first from the sidebar.")
	else:
		with st.spinner("Retrieving and generating answer..."):
			try:
				hits = retrieve(st.session_state.index, query, top_k=int(top_k))
				generator = Generator()
				result = answer_with_citations(query, hits, generator, threshold=float(threshold))
				st.subheader("Answer")
				st.write(result["answer"])  

				st.subheader("Citations")
				for c in result["citations"]:
					with st.expander(f"{c['doc_id']} p.{c['page']} (score={c['score']:.3f})"):
						st.code(c["snippet"], language="text")
			except Exception as e:
				st.error(f"Failed to answer: {e}")

st.caption("Models: all-MiniLM-L6-v2 embeddings, flan-t5-small generator. Citations enforced. Graceful fallback when low relevance.")
