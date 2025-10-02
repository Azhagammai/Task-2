# RAG + LLM Prototype (Streamlit + Hugging Face)

This is a minimal, runnable Retrieval-Augmented Generation prototype using free/open tools:
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`
- Vector store: NumPy cosine-similarity index (no FAISS)
- PDF parsing: `pypdf`; OCR fallback: `pypdfium2` + `pytesseract`
- LLM (free): `google/flan-t5-small` via `transformers` (CPU)
- UI: Streamlit

By default, it indexes PDFs from `../doc/` (the root `doc` folder in `D:\Task-2\doc`). You can also point it to `prototype/docs/` or any folder you choose.

## Folder structure

- `prototype/streamlit_app.py` — Streamlit app for interactive Q&A
- `prototype/rag_core.py` — RAG core utilities (ingestion, chunking, embedding, numpy index)
- `prototype/requirements.txt` — dependencies
- `prototype/gen_architecture_pptx.py` — script to generate `architecture_diagram.pptx`
- `prototype/docs/` — place sample PDFs here (optional). Defaults to `../doc/`.
- `notes.md` — design write-up (one level up in `D:\Task-2`)

## Prerequisites
- Python 3.11 (64‑bit recommended)
- Internet access for first-time model downloads
- For OCR (scanned PDFs): Install Tesseract OCR for Windows
  - Download installer: `https://github.com/UB-Mannheim/tesseract/wiki`
  - Add its install path (e.g., `C:\Program Files\Tesseract-OCR`) to your PATH

## Install
Open PowerShell in `D:\Task-2`:
```powershell
cd D:\Task-2
python -m venv .venv
. .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
pip install -r prototype\requirements.txt
```
If you have trouble with numpy wheels, ensure you are on 64‑bit Python (3.10–3.12):
```powershell
python -c "import struct,platform; print(platform.python_version(), struct.calcsize('P')*8)"
```
If it prints 32, install 64‑bit Python and recreate the venv.

## Run the Streamlit app
```powershell
cd D:\Task-2
. .venv\Scripts\Activate.ps1
streamlit run prototype\streamlit_app.py
```
Then open the local URL (e.g., `http://localhost:8501`). Use the sidebar to set the docs folder and build the index.

## CLI quick test (optional)
```powershell
python -m prototype.rag_core --docs_dir doc --query "What does a sudden draft drop indicate?"
```

## Architecture slide
```powershell
python prototype\gen_architecture_pptx.py --output architecture_diagram.pptx
```

## Notes
- Citations are always shown with doc name and page. When no relevant context passes the threshold, a friendly fallback is returned.
- OCR: If a page has little/empty text, the app renders the page and applies Tesseract; ensure Tesseract is installed and on PATH for OCR to work.
- You can swap models by editing `rag_core.py`.


# SnapShot
<img width="1920" height="1080" alt="Screenshot (466)" src="https://github.com/user-attachments/assets/91870a39-dbb3-42eb-ab20-bbd1c0db251c" />

```Ingesting_Doc_pdf_file(DataBase)```
<img width="1920" height="1080" alt="Screenshot (467)" src="https://github.com/user-attachments/assets/fe18ed9a-1168-49c5-9e6d-92642d0ab4a2" />

```Vector Conversion```
<img width="596" height="667" alt="image" src="https://github.com/user-attachments/assets/07872e7f-7545-4055-816a-b4c60ebe0be5" />

```IndexBuild```
<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/3ecf4cdf-22cf-4b01-800c-9ee6266a6f40" />

```Answer with relavent PDF```
<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/7d2d8af1-7582-467a-adc3-23724ec3d9df" />



