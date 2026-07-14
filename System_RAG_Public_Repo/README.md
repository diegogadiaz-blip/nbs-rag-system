# RAG v12rc for NBS Literature Extraction

A privacy-aware Retrieval-Augmented Generation (RAG) pipeline for extracting structured information from scientific PDFs about nature-based solutions (NBS).

This repository contains only:
- `System_RAG.py`
- `requirements.txt`
- `README.md`

## What This Script Does

`System_RAG.py` implements a hybrid extraction workflow:
- Embedding retrieval using `Qwen/Qwen3-Embedding-8B`
- LLM reranking and field extraction using `openai/gpt-oss-120b`
- Cosine-based validation of extracted answers
- Excel output writing with per-field validation labels

## Privacy Behavior

The script includes privacy mode for logs:
- `RAG_PRIVACY_MODE=1` (default): anonymizes logged PDF names and DOIs using stable hashes
- `--privacy` / `--no-privacy`: CLI override

Important:
- Do not commit real `.env` files, private datasets, or sensitive outputs in public repositories.

## Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```

## Environment Variables

Create a local `.env` file (not committed) with at least:

```env
WILLMA_API_KEY=your_api_key_here
WILLMA_API_BASE=https://willma.surf.nl/api/v0
WILLMA_MODEL=openai/gpt-oss-120b
WILLMA_EMBEDDER_MODEL=Qwen/Qwen3-Embedding-8B
RAG_EXCEL_PATH=Wetlands_Dataset.xlsx
RAG_PDF_ROOT=Pdfs
RAG_PRIVACY_MODE=1
```

## Basic Usage

Run one area:

```bash
python System_RAG.py --area monitoring --limit 5 --shuffle
```

Run all areas:

```bash
python System_RAG.py --area all --limit 5
```

Test with one specific PDF:

```bash
python System_RAG.py --area monitoring --test-pdf "path/to/file.pdf" --limit 1
```

Disable privacy mode explicitly:

```bash
python System_RAG.py --area monitoring --no-privacy
```

## Notes

- The script expects your target Excel workbook and PDF root path to exist.
- If no API key is provided, execution stops with a clear error.
- For reproducibility when sampling PDFs, use `--seed` and `--shuffle`.

## Suggested Public Repo Structure

```text
System_RAG_Public_Repo/
  System_RAG.py
  requirements.txt
  README.md
```

## License

Add a license file if you plan to share or reuse this code publicly.
