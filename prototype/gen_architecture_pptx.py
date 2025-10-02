from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN
from pptx.dml.color import RGBColor
import argparse


def add_title(prs, title_text: str):
	slide_layout = prs.slide_layouts[0]
	slide = prs.slides.add_slide(slide_layout)
	slide.shapes.title.text = title_text
	return slide


def add_architecture_slide(prs):
	slide_layout = prs.slide_layouts[5]  # title only
	slide = prs.slides.add_slide(silde_layout := slide_layout)
	title = slide.shapes.title
	title.text = "RAG + LLM System Architecture"

	left = Inches(0.5)
	top = Inches(1.5)
	width = Inches(12.5)
	height = Inches(5.0)
	shape = slide.shapes.add_shape(1, left, top, width, height)  # rectangle
	shape.fill.solid()
	shape.fill.fore_color.rgb = RGBColor(245, 245, 245)
	shape.line.color.rgb = RGBColor(200, 200, 200)

	textbox = slide.shapes.add_textbox(left + Inches(0.3), top + Inches(0.3), width - Inches(0.6), height - Inches(0.6))
	tf = textbox.text_frame
	tf.word_wrap = True

	lines = [
		"1) Ingestion & Preprocessing: PDF parser (pypdf), text normalization",
		"2) Chunking: fixed-size windows (800 chars) with 100-char overlap",
		"3) Embeddings: sentence-transformers/all-MiniLM-L6-v2",
		"4) Vector Index: FAISS (inner-product, normalized)",
		"5) Retrieval: top-k (k=5), optional reranking",
		"6) LLM: flan-t5-small with grounded prompt",
		"7) Guardrails: thresholded no-answer, enforced citations, sensitive query filter",
	]
	p = tf.paragraphs[0]
	p.text = "Data Flow: PDFs -> Ingestion -> Chunking -> Embeddings -> FAISS -> Retrieved Context -> LLM -> Answer + Citations"
	p.font.size = Pt(16)
	p.level = 0
	for line in lines:
		p = tf.add_paragraph()
		p.text = line
		p.font.size = Pt(14)
		p.level = 1

	return slide


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--output", type=str, default="architecture_diagram.pptx")
	args = parser.parse_args()

	prs = Presentation()
	add_title(prs, "RAG + LLM System")
	add_architecture_slide(prs)
	prs.save(args.output)
	print(f"Saved {args.output}")


if __name__ == "__main__":
	main()
