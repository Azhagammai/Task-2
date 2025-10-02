import argparse
from pathlib import Path
from typing import List, Tuple
import pandas as pd

from rag_core import ingest_pdfs, Embedder, build_index, retrieve


def load_labels(csv_path: Path) -> List[Tuple[str, str]]:
	rows = pd.read_csv(csv_path)
	pairs: List[Tuple[str, str]] = []
	for _, r in rows.iterrows():
		pairs.append((str(r["query"]), str(r["relevant_substring"])) )
	return pairs


def precision_recall_at_k(docs_dir: Path, labels_csv: Path, k: int = 5) -> None:
	chunks = ingest_pdfs(docs_dir)
	embedder = Embedder()
	index = build_index(chunks, embedder)
	pairs = load_labels(labels_csv)

	precisions: List[float] = []
	recalls: List[float] = []
	for query, rel_sub in pairs:
		hits = retrieve(index, query, top_k=k)
		retrieved_snippets = [c.text for c, _ in hits]
		is_relevant = [1 if rel_sub.lower() in s.lower() else 0 for s in retrieved_snippets]
		precision = sum(is_relevant) / max(1, len(is_relevant))
		recall = 1.0 if any(is_relevant) else 0.0
		precisions.append(precision)
		recalls.append(recall)

	print(f"precision@{k}: {sum(precisions)/len(precisions):.3f}")
	print(f"recall@{k}: {sum(recalls)/len(recalls):.3f}")


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--docs_dir", type=str, default="doc")
	parser.add_argument("--labels_csv", type=str, default="prototype/evaluation.csv")
	parser.add_argument("--k", type=int, default=5)
	args = parser.parse_args()

	docs_dir = Path(args.docs_dir).resolve()
	labels_csv = Path(args.labels_csv).resolve()
	precision_recall_at_k(docs_dir, labels_csv, k=args.k)


if __name__ == "__main__":
	main()
