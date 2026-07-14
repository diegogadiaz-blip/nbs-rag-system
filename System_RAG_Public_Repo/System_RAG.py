#!/usr/bin/env python3
"""
RAGSystem v12rc — LLM Reranking + Cosine Validation
====================================================

Hybrid pipeline: uses LLM reranking (gpt-oss-120b) for chunk selection
AND cosine similarity for answer validation.

Key design principles:
  1. RETRIEVAL: Single optimised query per field → top-K chunks
     via Qwen3-Embedding-8B cosine similarity.
  2. LLM RE-RANKING: gpt-oss-120b scores each candidate passage's
     relevance to the field (1-10 scale), pick top passages.
  3. PER-FIELD EXTRACTION: gpt-oss-120b extracts a one-sentence answer.
  4. COSINE VALIDATION: Embed the extracted answer, compute cosine
     similarity against source chunks. If similarity is below threshold
     → "Not Mentioned".
  5. CLEAN OUTPUT: "Not Mentioned" instead of "NA" when info is absent.

Uses: Qwen3-Embedding-8B (embedder), gpt-oss-120b (reranking + extraction).
"""

import os
import random
import re
import hashlib
from pathlib import Path
from openpyxl.styles import Alignment
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE, MergedCell

from pypdf import PdfReader
import requests
import openpyxl
import json
import time
import math
import csv
import argparse


def load_dotenv_simple():
    candidates = [
        Path.cwd() / ".env",
        Path(__file__).resolve().parents[1] / ".env",
        Path(__file__).resolve().parent / ".env",
    ]
    for env_path in candidates:
        if not env_path.exists():
            continue
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ[k.strip()] = v.strip().strip('"').strip("'")
        print(f"[INFO] Loaded .env from: {env_path}")
        return
    print("[WARN] No .env found.")

load_dotenv_simple()


###############################################################################
# CONFIGURATION
###############################################################################

API_BASE_URL = os.getenv("WILLMA_API_BASE", "https://willma.surf.nl/api/v0")
API_KEY = os.getenv("WILLMA_API_KEY", "")

# Two models — gpt-oss-120b handles both reranking and extraction
EXTRACTION_MODEL = os.getenv("WILLMA_MODEL", "openai/gpt-oss-120b")
EMBEDDER_MODEL = os.getenv("WILLMA_EMBEDDER_MODEL", "Qwen/Qwen3-Embedding-8B")

DEFAULT_EXCEL = os.getenv("RAG_EXCEL_PATH", "Wetlands_Dataset.xlsx")
DEFAULT_PDF_ROOT = os.getenv("RAG_PDF_ROOT", "Pdfs")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if not Path(DEFAULT_EXCEL).is_absolute():
    DEFAULT_EXCEL = str((PROJECT_ROOT / DEFAULT_EXCEL).resolve())
if not Path(DEFAULT_PDF_ROOT).is_absolute():
    DEFAULT_PDF_ROOT = str((PROJECT_ROOT / DEFAULT_PDF_ROOT).resolve())

# Chunking
MIN_CHUNK_SIZE = 1200
MAX_CHUNK_SIZE = 3000
OVERSIZED_PARAGRAPH_LIMIT = 3000
SPLIT_PARAGRAPH_TARGET = 1500

# Retrieval
TOP_K_RETRIEVE = 10          # chunks from embedding similarity
RERANK_TOP_K = 5             # keep after LLM reranking
MAX_RETRIEVED_CHARS = 20000  # cap total chars sent to extraction

# Token budgets
MAX_TOKENS_METADATA = 1000
MAX_TOKENS_FIELD = 500
MAX_TOKENS_RERANK = 200      # gpt-oss-120b scoring per-passage
MAX_CONTEXT_CHARS = 50000    # for metadata extraction

# Cosine validation
COSINE_MIN_SIMILARITY = 0.50  # minimum cosine similarity to keep an answer

# CSV log defaults
DEFAULT_SCORE_LOG_CSV = os.getenv("RAG_SCORE_LOG_CSV", "rag_v12rc_field_scores.csv")
DEFAULT_SCORE_SUMMARY_CSV = os.getenv("RAG_SCORE_SUMMARY_CSV", "rag_v12rc_pdf_summary.csv")
DEFAULT_DUPLICATE_LOG_CSV = os.getenv("RAG_DUPLICATE_LOG_CSV", "rag_v12rc_duplicates_skipped.csv")
DEFAULT_AREA_STATS_CSV = os.getenv("RAG_AREA_STATS_CSV", "rag_v12rc_area_stats.csv")

NOT_MENTIONED = "Not Mentioned"
PRIVACY_MODE_DEFAULT = os.getenv("RAG_PRIVACY_MODE", "1").strip().lower() in {
    "1", "true", "yes", "on",
}


def privacy_hash(value, prefix="anon", length=12):
    """Stable short hash label for privacy-safe logs."""
    raw = str(value or "").encode("utf-8", errors="ignore")
    digest = hashlib.sha256(raw).hexdigest()[:length]
    return f"{prefix}_{digest}"


###############################################################################
# AREA / FIELD CONFIGURATION
###############################################################################

AREA_CONFIG = {
    "monitoring": {
        "sheet": "Monitoring",
        "showcase_prefix": "Monitoring",
        "fields": [
            "Monitoring Framework",
            "Monitoring Duration (Years)",
            "Monitoring Frequency",
            "HYDROLOGICAL MONITORING",
            "WATER QUALITY MONITORING",
            "CARBON & BIODIVERSITY MONITORING",
            "ECONOMIC MONITORING",
            "SOCIAL MONITORING",
            "GENERAL MONITORING INFORMATION",
            "ADDITIONAL MONITORING DATA (Interesting findings from papers)",
        ],
    },
    "evaluation": {
        "sheet": "Evaluation",
        "showcase_prefix": "Evaluation",
        "fields": [
            "Evaluation Framework Used",
            "HYDROLOGICAL PERFORMANCE EVALUATION",
            "LIFE CYCLE ASSESSMENT",
            "SOCIAL ASSESSMENT",
            "ECONOMIC ASSESSMENT",
            "ECOLOGICAL EFFECTIVENESS",
            "OVERALL EVALUATION & TRANSFERABILITY",
            "ADDITIONAL EVALUATION DATA (Interesting findings from papers)",
        ],
    },
    "barriers": {
        "sheet": "Barriers",
        "showcase_prefix": "Barriers",
        "fields": [
            "Project Phase",
            "Barrier Type/Category",
            "Barrier Description",
            "Stakeholders Affected",
            "Root Causes",
            "Solutions/Interventions Applied",
            "Effectiveness of Solutions",
            "Lessons Learned",
            "Recommendations for Future Projects",
            "Additional Notes",
        ],
    },
}

METADATA_FIELDS = [
    "Source Title", "Authors", "Year", "Source Type",
    "Country/Region", "NBS Type", "Project Name",
]


###############################################################################
# RETRIEVAL QUERIES — one strong query per field
###############################################################################
# Each query is carefully worded to maximise embedding similarity with
# relevant passages.  No multi-query complexity — one good query is enough
# when followed by LLM reranking.

FIELD_QUERIES = {
    # ── MONITORING ──────────────────────────────────────────────────────────
    "Monitoring Framework": (
        "monitoring framework protocol methodology standards indicator system "
        "performance tracking approach nature-based solution assessment"
    ),
    "Monitoring Duration (Years)": (
        "monitoring duration years time period length campaign long-term "
        "short-term start end dates observation period study timeline"
    ),
    "Monitoring Frequency": (
        "monitoring frequency sampling interval temporal resolution "
        "daily weekly monthly seasonal annual continuous real-time measurements"
    ),
    "HYDROLOGICAL MONITORING": (
        "hydrological monitoring water level discharge groundwater "
        "precipitation evapotranspiration runoff infiltration flood "
        "sensors gauges piezometers streamflow soil moisture"
    ),
    "WATER QUALITY MONITORING": (
        "water quality monitoring nitrogen phosphorus dissolved oxygen "
        "turbidity pH conductivity heavy metals BOD COD sediment "
        "nutrient removal efficiency pollutant concentration"
    ),
    "CARBON & BIODIVERSITY MONITORING": (
        "carbon sequestration biodiversity monitoring species richness "
        "vegetation cover CO2 flux soil organic carbon greenhouse gas "
        "habitat assessment bird invertebrate ecological indicator"
    ),
    "ECONOMIC MONITORING": (
        "economic monitoring costs construction maintenance cost-benefit "
        "ecosystem service valuation avoided damages financial tracking "
        "expenditure operational budget"
    ),
    "SOCIAL MONITORING": (
        "social monitoring community engagement public perception survey "
        "stakeholder satisfaction recreation health quality of life "
        "participation acceptance well-being indicators"
    ),
    "GENERAL MONITORING INFORMATION": (
        "general monitoring setup design institutions equipment data "
        "management spatial coverage baseline measurements monitoring "
        "stations network responsible organisation"
    ),
    "ADDITIONAL MONITORING DATA (Interesting findings from papers)": (
        "additional monitoring findings surprising unexpected results "
        "novel metrics secondary observations lessons learned emerging "
        "trends supplementary data noteworthy"
    ),

    # ── EVALUATION ──────────────────────────────────────────────────────────
    "Evaluation Framework Used": (
        "evaluation framework assessment methodology EKLIPSE TESSA "
        "multi-criteria analysis appraisal structured approach "
        "performance assessment success criteria indicators"
    ),
    "HYDROLOGICAL PERFORMANCE EVALUATION": (
        "hydrological performance evaluation flood risk reduction "
        "water retention peak flow attenuation drought mitigation "
        "effectiveness runoff reduction comparison grey infrastructure"
    ),
    "LIFE CYCLE ASSESSMENT": (
        "life cycle assessment LCA environmental impact system boundaries "
        "functional unit embodied energy carbon footprint material flows "
        "cradle-to-grave sustainability analysis"
    ),
    "SOCIAL ASSESSMENT": (
        "social assessment evaluation community benefit well-being "
        "equity cultural values health co-benefits recreation "
        "stakeholder perception participation impact"
    ),
    "ECONOMIC ASSESSMENT": (
        "economic assessment cost-effectiveness ROI benefit-cost ratio "
        "ecosystem service valuation willingness to pay avoided damages "
        "financial analysis total economic value investment"
    ),
    "ECOLOGICAL EFFECTIVENESS": (
        "ecological effectiveness biodiversity habitat quality ecosystem "
        "function restoration species recovery connectivity resilience "
        "invasive species ecological assessment outcomes"
    ),
    "OVERALL EVALUATION & TRANSFERABILITY": (
        "overall evaluation transferability scalability replicability "
        "upscaling success criteria lessons policy recommendations "
        "enabling conditions generalisability conclusion"
    ),
    "ADDITIONAL EVALUATION DATA (Interesting findings from papers)": (
        "additional evaluation findings unexpected surprising novel "
        "co-benefits trade-offs synergies negative impacts innovative "
        "measurement approach noteworthy"
    ),

    # ── BARRIERS ────────────────────────────────────────────────────────────
    "Project Phase": (
        "project phase barrier planning design permitting construction "
        "implementation operation maintenance monitoring stage pre-project "
        "approval timeline when obstacle"
    ),
    "Barrier Type/Category": (
        "barrier type category institutional financial technical social "
        "legal regulatory knowledge governance political cultural "
        "organisational economic administrative classification"
    ),
    "Barrier Description": (
        "barrier description obstacle challenge difficulty hindrance "
        "problem impediment constraint limitation bottleneck specific "
        "issue encountered NBS implementation"
    ),
    "Stakeholders Affected": (
        "stakeholders affected community government landowners developers "
        "NGOs water authorities farmers residents agencies organisations "
        "actors impacted groups involved"
    ),
    "Root Causes": (
        "root causes underlying reasons systemic institutional gaps "
        "knowledge deficit conflicting interests regulatory shortcomings "
        "structural problems resource limitations factors"
    ),
    "Solutions/Interventions Applied": (
        "solutions interventions strategies overcome barrier policy "
        "stakeholder engagement financial mechanisms technical adaptations "
        "mitigation governance capacity building workaround"
    ),
    "Effectiveness of Solutions": (
        "effectiveness solutions barrier fully overcome partially resolved "
        "persisted success degree remaining challenges side effects "
        "intervention outcome result impact"
    ),
    "Lessons Learned": (
        "lessons learned insights recommendations experience practical "
        "knowledge takeaways improve future differently key findings "
        "barrier addressing what worked"
    ),
    "Recommendations for Future Projects": (
        "recommendations future projects advice guidance preventive "
        "measures enabling conditions best practices project managers "
        "policymakers practitioners avoid mitigate"
    ),
    "Additional Notes": (
        "additional notes observations context secondary barriers "
        "cascading effects connections interdependencies broader "
        "implications supplementary details contextual factors"
    ),
}


###############################################################################
# EXTRACTION SYSTEM PROMPTS — per field
###############################################################################

FIELD_EXTRACTION_PROMPTS = {
    # ── MONITORING ──────────────────────────────────────────────────────────
    "Monitoring Framework": (
        "You extract monitoring framework information from scientific papers about nature-based solutions. "
        "Identify the monitoring framework, protocol, or methodology used."
    ),
    "Monitoring Duration (Years)": (
        "You extract monitoring duration information from scientific papers. "
        "Identify the total monitoring duration in years or the start and end dates."
    ),
    "Monitoring Frequency": (
        "You extract measurement frequency information from scientific papers. "
        "Identify how often monitoring observations or samples were collected."
    ),
    "HYDROLOGICAL MONITORING": (
        "You are an expert hydrologist. "
        "Identify what hydrological variables were monitored and with what methods or instruments."
    ),
    "WATER QUALITY MONITORING": (
        "You are an expert in water quality assessment. "
        "Identify what water quality parameters were monitored and the methods used."
    ),
    "CARBON & BIODIVERSITY MONITORING": (
        "You are an expert in carbon and biodiversity assessment. "
        "Identify what carbon or biodiversity indicators were monitored."
    ),
    "ECONOMIC MONITORING": (
        "You are an expert in environmental economics. "
        "Identify what economic indicators or costs were tracked during monitoring."
    ),
    "SOCIAL MONITORING": (
        "You are an expert in social impact assessment. "
        "Identify what social indicators were monitored."
    ),
    "GENERAL MONITORING INFORMATION": (
        "You summarise monitoring setups in scientific papers. "
        "Identify general monitoring design information such as institutions, equipment, or spatial coverage."
    ),
    "ADDITIONAL MONITORING DATA (Interesting findings from papers)": (
        "You identify noteworthy findings in NBS monitoring studies. "
        "Extract any additional, surprising, or notable monitoring findings."
    ),
    # ── EVALUATION ──────────────────────────────────────────────────────────
    "Evaluation Framework Used": (
        "You identify evaluation frameworks in NBS literature. "
        "Extract the name or description of the evaluation framework or methodology applied."
    ),
    "HYDROLOGICAL PERFORMANCE EVALUATION": (
        "You are an expert hydrologist evaluating NBS performance. "
        "Extract how the hydrological performance was evaluated and key results."
    ),
    "LIFE CYCLE ASSESSMENT": (
        "You are an expert in life cycle assessment methodology. "
        "Identify whether and how an LCA was conducted, including scope and key findings."
    ),
    "SOCIAL ASSESSMENT": (
        "You are an expert in social impact evaluation. "
        "Extract how social impacts were assessed and what the findings were."
    ),
    "ECONOMIC ASSESSMENT": (
        "You are an expert in economic evaluation of NBS. "
        "Extract how economic impacts were assessed and key results."
    ),
    "ECOLOGICAL EFFECTIVENESS": (
        "You are an expert ecologist evaluating NBS outcomes. "
        "Extract how ecological effectiveness was evaluated."
    ),
    "OVERALL EVALUATION & TRANSFERABILITY": (
        "You synthesise NBS evaluation outcomes. "
        "Extract the overall evaluation conclusion and transferability assessment."
    ),
    "ADDITIONAL EVALUATION DATA (Interesting findings from papers)": (
        "You identify novel evaluation findings. "
        "Extract any additional or unexpected evaluation results."
    ),
    # ── BARRIERS ────────────────────────────────────────────────────────────
    "Project Phase": (
        "You identify project phases in NBS implementation barriers. "
        "Extract which project phase the barrier occurred in."
    ),
    "Barrier Type/Category": (
        "You classify barriers to NBS implementation. "
        "Extract the type or category of barrier."
    ),
    "Barrier Description": (
        "You analyse implementation barriers for nature-based solutions. "
        "Extract a concise description of the specific barrier encountered."
    ),
    "Stakeholders Affected": (
        "You perform stakeholder analysis for NBS projects. "
        "Extract which stakeholders were affected by the barrier."
    ),
    "Root Causes": (
        "You perform root cause analysis for NBS barriers. "
        "Extract the underlying reasons or root causes of the barrier."
    ),
    "Solutions/Interventions Applied": (
        "You identify solutions to NBS implementation barriers. "
        "Extract what solutions or interventions were applied to overcome the barrier."
    ),
    "Effectiveness of Solutions": (
        "You evaluate barrier mitigation effectiveness. "
        "Extract how effective the applied solutions were."
    ),
    "Lessons Learned": (
        "You synthesise lessons from NBS projects. "
        "Extract practical lessons learned from encountering the barrier."
    ),
    "Recommendations for Future Projects": (
        "You are an NBS advisor. "
        "Extract recommendations for future projects to avoid similar barriers."
    ),
    "Additional Notes": (
        "You capture supplementary barrier information. "
        "Extract any additional observations or contextual notes about barriers."
    ),
}



###############################################################################
# PDF HANDLING
###############################################################################


class PDFProcessor:
    DOI_REGEX = re.compile(r"10\.\d{4,}/[^\s<>()\"']+")

    def __init__(self, path):
        self.path = str(path)

    def extract_text(self):
        full = ""
        try:
            reader = PdfReader(self.path)
            for page in reader.pages:
                full += (page.extract_text() or "") + "\n"
        except Exception as exc:
            print(f"[ERROR] PDF read failed: {self.path}: {exc}")
        return full

    def extract_first_n_pages_text(self, n=3):
        first = ""
        try:
            reader = PdfReader(self.path)
            for page in reader.pages[:n]:
                first += (page.extract_text() or "") + "\n"
        except Exception as exc:
            print(f"[ERROR] First-pages read failed: {self.path}: {exc}")
        return first

    def extract_doi(self, text):
        match = self.DOI_REGEX.search(text)
        return f"https://doi.org/{match.group(0)}" if match else "NA"


###############################################################################
# TEXT PROCESSING & CHUNKING
###############################################################################


def _split_sentences(text):
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    if not clean:
        return []
    parts = re.split(r"(?<=[.!?])\s+", clean)
    return [p.strip() for p in parts if p and p.strip()]


def _last_sentence(text):
    sents = _split_sentences(text)
    return sents[-1] if sents else str(text or "").strip()


def _split_oversized_paragraph(paragraph, max_len=OVERSIZED_PARAGRAPH_LIMIT,
                                target_len=SPLIT_PARAGRAPH_TARGET):
    paragraph = str(paragraph or "").strip()
    if not paragraph:
        return []
    if len(paragraph) <= max_len:
        return [paragraph]
    sentences = _split_sentences(paragraph)
    if not sentences:
        return [paragraph]
    parts, current, current_len = [], [], 0
    for sent in sentences:
        if current and current_len >= target_len:
            parts.append(" ".join(current).strip())
            current, current_len = [sent], len(sent)
            continue
        current.append(sent)
        current_len += len(sent) + (1 if current else 0)
    if current:
        parts.append(" ".join(current).strip())
    return [p for p in parts if p]


def fix_hyphenation(text):
    return re.sub(r"(\w)-\s+([\w-])", r"\1\2", text) if text else text


def _reflow_text(text):
    lines = [ln.strip() for ln in str(text or "").splitlines()]
    return " ".join([l for l in lines if l])


def _is_heading(line):
    s = str(line or "").strip()
    if not s:
        return False
    upper_frac = sum(1 for c in s if c.isupper()) / (len(s) + 1)
    return len(s) <= 120 and upper_frac > 0.5


def paragraphize_text(raw, min_para_chars=200):
    txt = fix_hyphenation(str(raw or "")).replace("\r\n", "\n")
    paras = [p.strip() for p in re.split(r"\n\s*\n+", txt) if p and p.strip()]
    if len(paras) > 1:
        return [_reflow_text(p) for p in paras]
    full = _reflow_text(txt)
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", full) if s.strip()]
    out, cur, cur_len = [], [], 0
    for sent in sents:
        if _is_heading(sent) and cur:
            out.append(" ".join(cur).strip())
            cur, cur_len = [], 0
            out.append(sent)
            continue
        cur.append(sent)
        cur_len += len(sent)
        if cur_len >= min_para_chars:
            out.append(" ".join(cur).strip())
            cur, cur_len = [], 0
    if cur:
        if out and len(" ".join(cur)) < min_para_chars:
            out[-1] = out[-1] + " " + " ".join(cur)
        else:
            out.append(" ".join(cur).strip())
    return out


def make_chunks(text, min_size=MIN_CHUNK_SIZE, max_size=MAX_CHUNK_SIZE):
    """Paragraph-aware chunking."""
    text = str(text or "").replace("\r\n", "\n")
    text = fix_hyphenation(text)
    raw_paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", text) if p and p.strip()]
    if not raw_paragraphs or len(raw_paragraphs) <= 1:
        raw_paragraphs = paragraphize_text(text, min_para_chars=200)
    if not raw_paragraphs:
        return []
    paragraphs = []
    for p in raw_paragraphs:
        paragraphs.extend(_split_oversized_paragraph(p))
    base_chunks, current_paragraphs, current_len = [], [], 0
    for paragraph in paragraphs:
        p_len = len(paragraph)
        sep = 2 if current_paragraphs else 0
        proposed = current_len + sep + p_len
        if current_paragraphs and proposed > max_size and current_len >= min_size:
            base_chunks.append("\n\n".join(current_paragraphs).strip())
            current_paragraphs, current_len = [paragraph], p_len
            continue
        current_paragraphs.append(paragraph)
        current_len = proposed
    if current_paragraphs:
        if base_chunks and current_len < min_size:
            tail = "\n\n".join(current_paragraphs).strip()
            base_chunks[-1] = f"{base_chunks[-1]}\n\n{tail}".strip()
        else:
            base_chunks.append("\n\n".join(current_paragraphs).strip())
    chunks, prev_last = [], ""
    for base_chunk in base_chunks:
        chunk = f"{prev_last}\n\n{base_chunk}".strip() if prev_last else base_chunk
        chunks.append(chunk)
        prev_last = _last_sentence(base_chunk)
    return chunks


###############################################################################
# UTILITY
###############################################################################


def cosine_similarity(vec_a, vec_b):
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return -1.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return -1.0
    return dot / (norm_a * norm_b)


def extract_showcase_from_path(pdf_path):
    p = Path(pdf_path)
    for part in reversed(p.parts):
        m = re.fullmatch(r"SC(\d+)", part.upper())
        if m:
            return f"SC{int(m.group(1))}"
    m = re.search(r"(SC\d+)", str(pdf_path), flags=re.IGNORECASE)
    return m.group(1).upper() if m else "NA"


def normalize_doi(doi):
    if not doi or not isinstance(doi, str):
        return ""
    d = doi.strip().lower()
    if not d or d == "na":
        return ""
    d = d.replace("https://doi.org/", "").replace("http://doi.org/", "")
    d = d.replace("https://dx.doi.org/", "").replace("http://dx.doi.org/", "")
    return d.strip()


def build_doi_registry(excel_path):
    registry = {}
    wb = openpyxl.load_workbook(excel_path)
    for area_name in ("monitoring", "evaluation", "barriers"):
        sheet_name = AREA_CONFIG[area_name]["sheet"]
        if sheet_name not in wb.sheetnames:
            continue
        sh = wb[sheet_name]
        doi_col = None
        for c in range(1, 250):
            v = sh.cell(1, c).value
            if v and str(v).strip() == "DOI/URL":
                doi_col = c
                break
        if doi_col is None:
            continue
        row = 4
        while True:
            row_values = [sh.cell(row, col).value for col in range(1, 80)]
            if not any(row_values):
                break
            doi_val = sh.cell(row, doi_col).value
            key = normalize_doi(str(doi_val) if doi_val is not None else "")
            if key:
                registry[key] = registry.get(key, 0) + 1
            row += 1
    wb.close()
    return registry


def clean_json_text(raw):
    text = str(raw).strip()
    text = re.sub(r"ground\s*truth", "", text, flags=re.DOTALL)
    text = text.replace("```json", "").replace("```", "").replace("JSON:", "")
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1:
        text = text[start : end + 1]
    text = re.sub(r",\s*}", "}", text)
    text = re.sub(r",\s*]", "]", text)
    return text.strip()


def _strip_think(text):
    """Remove <think>...</think> reasoning blocks (closed and unclosed)."""
    if not text:
        return ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"<think>.*", "", text, flags=re.DOTALL)
    return text.strip()


###############################################################################
# API CLIENT
###############################################################################


class APIClient:
    def __init__(self, api_base_url, api_key, extraction_model,
                 embedder_model):
        self.api_base_url = api_base_url.rstrip("/")
        self.api_key = api_key
        self.extraction_model = extraction_model
        self.embedder_model = embedder_model
        self.session = requests.Session()

    def _headers(self):
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def chat(self, system_prompt, user_prompt, max_tokens, model=None,
             json_mode=False):
        """Unified chat method.  Uses extraction_model by default."""
        endpoint = f"{self.api_base_url}/chat/completions"
        payload = {
            "model": model or self.extraction_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        for attempt in range(3):
            try:
                response = self.session.post(
                    endpoint, headers=self._headers(), json=payload, timeout=180,
                )
                if response.status_code != 200:
                    print(f"[ERROR] Chat API {response.status_code}: "
                          f"{response.text[:300]}")
                    time.sleep(1)
                    continue
                data = response.json()
                raw = data["choices"][0]["message"]["content"] or ""
                return _strip_think(raw)
            except Exception as exc:
                print(f"[ERROR] Chat API failed (attempt {attempt + 1}): {exc}")
                time.sleep(1)
        return "{}" if json_mode else NOT_MENTIONED

    def embed_texts(self, texts):
        endpoint = f"{self.api_base_url}/embeddings"
        payload = {"model": self.embedder_model, "input": texts}
        for attempt in range(3):
            try:
                response = self.session.post(
                    endpoint, headers=self._headers(), json=payload, timeout=180,
                )
                if response.status_code != 200:
                    print(f"[ERROR] Embed API {response.status_code}: "
                          f"{response.text[:300]}")
                    time.sleep(1)
                    continue
                data = response.json()
                return [item.get("embedding", []) for item in data.get("data", [])]
            except Exception as exc:
                print(f"[ERROR] Embed API failed (attempt {attempt + 1}): {exc}")
                time.sleep(1)
        return []


###############################################################################
# v12rc EXTRACTOR — LLM reranking + cosine validation
###############################################################################


class RAGv12Extractor:
    """
    Hybrid pipeline:
      1. Embed query → cosine rank chunks → top 10
      2. gpt-oss-120b reranker scores each passage → top 5
      3. gpt-oss-120b extracts a plain-text one-sentence answer
      4. Cosine validation: embed answer, compare to source chunks
    """

    def __init__(self, client, area_name, area_fields):
        self.client = client
        self.area_name = area_name
        self.area_fields = area_fields

    # ── Metadata ────────────────────────────────────────────────────────────

    def extract_metadata(self, first_pages_text):
        context = first_pages_text[:MAX_CONTEXT_CHARS]
        prompt = (
            "Extract metadata from the first pages of this scientific document.\n"
            "Return STRICT JSON only with this exact structure:\n"
            "{\n"
            '  "metadata": {\n'
            '    "Source Title": "...",\n'
            '    "Authors": "...",\n'
            '    "Year": "...",\n'
            '    "Source Type": "...",\n'
            '    "Country/Region": "...",\n'
            '    "NBS Type": "...",\n'
            '    "Project Name": "..."\n'
            "  }\n"
            "}\n\n"
            "IMPORTANT for Country/Region: This must be the country or region "
            "where the CASE STUDY or FIELD SITE is located — i.e. where the "
            "research was physically conducted or where the nature-based solution "
            "is implemented. Do NOT use the country of the authors' university "
            "or institutional affiliation. Look for place names, study area "
            "descriptions, site coordinates, or geographic references in the text.\n\n"
            'Use "NA" when missing.\n\n'
            "FIRST 3 PAGES TEXT:\n"
            f"{context}"
        )
        raw = self.client.chat(
            system_prompt=(
                "You are an information extraction assistant. "
                "When identifying Country/Region, always report the location of "
                "the case study or field site, never the authors' institutional country."
            ),
            user_prompt=prompt,
            max_tokens=MAX_TOKENS_METADATA,
            json_mode=True,
        )
        result = {f: "NA" for f in METADATA_FIELDS}
        try:
            parsed = json.loads(clean_json_text(raw))
            meta = parsed.get("metadata", {}) if isinstance(parsed, dict) else {}
            for f in METADATA_FIELDS:
                v = meta.get(f, "NA")
                result[f] = v if isinstance(v, str) and v.strip() else "NA"
        except Exception:
            pass
        return result

    # ── Step 1: Embedding retrieval ─────────────────────────────────────────

    def _retrieve(self, field, chunks, chunk_embeddings):
        """Embed single query, score all chunks, return top-K."""
        query = FIELD_QUERIES.get(field, field)
        q_emb = self.client.embed_texts([query])
        if not q_emb:
            return [], []

        q_vec = q_emb[0]
        scored = []
        for i, c_vec in enumerate(chunk_embeddings):
            sim = cosine_similarity(q_vec, c_vec)
            scored.append((i, sim))
        scored.sort(key=lambda x: x[1], reverse=True)
        top = scored[:TOP_K_RETRIEVE]

        top_chunks = [chunks[i] for i, _ in top]
        top_scores = [s for _, s in top]
        return top_chunks, top_scores

    # ── Step 2: LLM reranking with gpt-oss-120b ────────────────────────────

    def _rerank(self, field, candidate_chunks):
        """
        Ask gpt-oss-120b to score each passage 1-10 for relevance.
        Return top RERANK_TOP_K passages.
        """
        if len(candidate_chunks) <= RERANK_TOP_K:
            return candidate_chunks

        # Build numbered passage list (truncate long passages)
        passages = []
        for i, chunk in enumerate(candidate_chunks):
            short = chunk[:1200] if len(chunk) > 1200 else chunk
            passages.append(f"[{i+1}] {short}")

        passages_text = "\n---\n".join(passages)

        system_prompt = (
            "You are a passage relevance scorer. For each numbered passage, "
            "output its number and a relevance score from 1 (irrelevant) to "
            "10 (highly relevant). Output ONLY lines like: 1: 8\n2: 3\n "
            "No other text."
        )
        user_prompt = (
            f"FIELD: {field}\n"
            f"AREA: {self.area_name}\n\n"
            f"Score each passage for relevance to \"{field}\":\n\n"
            f"{passages_text}\n\n"
            "Output ONLY number: score pairs, one per line."
        )

        raw = self.client.chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=MAX_TOKENS_RERANK,
        )

        # Parse scores
        scored = {}
        for line in str(raw).strip().splitlines():
            m = re.match(r"(\d+)\s*:\s*(\d+)", line.strip())
            if m:
                idx = int(m.group(1)) - 1
                score = int(m.group(2))
                if 0 <= idx < len(candidate_chunks):
                    scored[idx] = score

        # Sort by score descending
        ranked = sorted(scored.items(), key=lambda x: x[1], reverse=True)
        reranked = [candidate_chunks[i] for i, _ in ranked[:RERANK_TOP_K]]

        # Fill with originals if parsing failed
        if len(reranked) < RERANK_TOP_K:
            seen = {i for i, _ in ranked[:RERANK_TOP_K]}
            for i, chunk in enumerate(candidate_chunks):
                if i not in seen:
                    reranked.append(chunk)
                if len(reranked) >= RERANK_TOP_K:
                    break

        return reranked[:RERANK_TOP_K]

    # ── Step 3: Extract plain-text answer ───────────────────────────────────

    def _extract_answer(self, field, passages):
        """
        Ask the LLM to extract a one-sentence answer from the passages.
        Returns the plain-text answer string.
        """
        system_prompt = FIELD_EXTRACTION_PROMPTS.get(field, (
            "You extract scientific information from research papers."
        ))

        passage_block = "\n-----\n".join(passages)

        user_prompt = (
            f"FIELD: {field}\n"
            f"AREA: {self.area_name}\n\n"
            "SOURCE PASSAGES:\n"
            "-----\n"
            f"{passage_block}\n"
            "-----\n\n"
            "INSTRUCTIONS:\n"
            "1. Read the passages above carefully.\n"
            "2. If the passages contain information relevant to the FIELD, "
            "extract it as ONE short factual sentence.\n"
            "3. If the information is NOT present in the passages, respond "
            "with EXACTLY: Not Mentioned\n\n"
            "Output ONLY the extracted sentence or 'Not Mentioned'. "
            "Do NOT include any reasoning, explanation, or other text."
        )

        raw = self.client.chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=MAX_TOKENS_FIELD,
        )

        answer = str(raw).strip().strip('"').strip()
        if self._is_not_mentioned(answer):
            return NOT_MENTIONED
        return answer if answer else NOT_MENTIONED

    @staticmethod
    def _is_not_mentioned(text):
        """Detect answers that say 'not found/mentioned' in various ways."""
        if not text or not isinstance(text, str):
            return True
        t = text.strip().strip('"').strip("'").strip()
        if not t:
            return True
        t_upper = t.upper()
        if t_upper in ("NA", "N/A", "NOT MENTIONED", "NONE", "NOT AVAILABLE"):
            return True
        patterns = [
            r"(?i)^no\s+(specific\s+)?(information|data|evidence|details|mention)",
            r"(?i)^the\s+(provided\s+)?(passages?|text|context)\s+(do|does)\s+not",
            r"(?i)^(there\s+is\s+)?no\s+(explicit\s+)?(mention|reference|discussion)",
            r"(?i)^not\s+(explicitly\s+)?(mentioned|stated|provided|discussed|found)",
            r"(?i)^(the\s+)?(paper|article|study|document)\s+(does\s+not|doesn.t)",
            r"(?i)^none\s*(found|available|mentioned|provided)?\.?$",
            r"(?i)^information\s+(is\s+)?not\s+(available|provided|found)",
        ]
        for pat in patterns:
            if re.search(pat, t):
                return True
        return False

    # ── Main pipeline ───────────────────────────────────────────────────────

    def extract_fields(self, full_text):
        """
        For each field:
          1. Embedding retrieval → top 10 chunks
          2. LLM reranking (gpt-oss-120b) → top 5 chunks
          3. LLM extraction → plain-text answer
          4. Cosine validation: embed answer vs source chunks
        Returns: (area_data, validation_info)
        """
        chunks = make_chunks(full_text)
        if not chunks:
            empty = {f: NOT_MENTIONED for f in self.area_fields}
            info = {f: {"status": "no_chunks", "cosine_sim": -1.0}
                    for f in self.area_fields}
            return empty, info

        # Embed all chunks once
        chunk_embeddings = self.client.embed_texts(chunks)
        if len(chunk_embeddings) != len(chunks):
            print("[WARN] Embedding count mismatch; truncating.")
            limit = min(len(chunk_embeddings), len(chunks))
            chunks, chunk_embeddings = chunks[:limit], chunk_embeddings[:limit]

        area_data = {}
        validation_info = {}

        for idx, field in enumerate(self.area_fields, start=1):
            # Step 1: Retrieve top-K by cosine similarity
            top_chunks, top_scores = self._retrieve(field, chunks, chunk_embeddings)
            best_ret_sim = top_scores[0] if top_scores else -1.0

            if not top_chunks:
                area_data[field] = NOT_MENTIONED
                validation_info[field] = {
                    "status": "no_retrieval", "cosine_sim": -1.0,
                    "retrieval_sim": -1.0,
                }
                print(f"  [{idx:02d}/{len(self.area_fields):02d}] {field}  "
                      f"NO RETRIEVAL → {NOT_MENTIONED}")
                continue

            # Step 2: LLM reranking with gpt-oss-120b
            reranked = self._rerank(field, top_chunks)

            # Step 3: Extract plain-text answer
            answer = self._extract_answer(field, reranked)

            # Step 4: Cosine validation
            if answer == NOT_MENTIONED:
                area_data[field] = NOT_MENTIONED
                validation_info[field] = {
                    "status": "not_mentioned", "cosine_sim": -1.0,
                    "retrieval_sim": best_ret_sim,
                }
                print(f"  [{idx:02d}/{len(self.area_fields):02d}] {field}  "
                      f"not_mentioned ret_sim={best_ret_sim:.3f} "
                      f"→ {NOT_MENTIONED}")
                continue

            # Embed the answer and compute cosine similarity vs chunks
            answer_emb = self.client.embed_texts([answer])
            if not answer_emb:
                area_data[field] = NOT_MENTIONED
                validation_info[field] = {
                    "status": "embed_failed", "cosine_sim": -1.0,
                    "retrieval_sim": best_ret_sim,
                }
                continue

            answer_vec = answer_emb[0]
            # Re-embed the reranked chunks for validation
            chunk_embs = self.client.embed_texts(reranked)
            similarities = [
                cosine_similarity(answer_vec, c_vec) for c_vec in chunk_embs
            ]
            max_sim = max(similarities) if similarities else -1.0

            if max_sim >= COSINE_MIN_SIMILARITY:
                area_data[field] = answer
                validation_info[field] = {
                    "status": "validated", "cosine_sim": max_sim,
                    "retrieval_sim": best_ret_sim,
                }
                preview = answer[:70]
                print(f"  [{idx:02d}/{len(self.area_fields):02d}] {field}  "
                      f"VALID (cosine={max_sim:.3f}) ret_sim={best_ret_sim:.3f} "
                      f"→ {preview!r}")
            else:
                area_data[field] = NOT_MENTIONED
                validation_info[field] = {
                    "status": "cosine_failed", "cosine_sim": max_sim,
                    "retrieval_sim": best_ret_sim,
                }
                print(f"  [{idx:02d}/{len(self.area_fields):02d}] {field}  "
                      f"COSINE FAILED ({max_sim:.3f} < {COSINE_MIN_SIMILARITY}) "
                      f"ret_sim={best_ret_sim:.3f} → {NOT_MENTIONED}")
                print(f"       answer: {answer[:100]!r}")

        return area_data, validation_info


###############################################################################
# LOGGING
###############################################################################


class ScoreLogger:
    FIELD_HEADERS = [
        "timestamp", "area", "pdf_name", "field",
        "retrieval_sim", "cosine_sim", "status",
        "raw_answer_short",
    ]
    SUMMARY_HEADERS = [
        "timestamp", "area", "pdf_name", "total_fields",
        "fields_valid", "fields_not_mentioned", "fields_cosine_failed",
        "avg_cosine_sim",
    ]

    def __init__(self, csv_path, summary_csv_path=None, delimiter=";",
                 privacy_mode=False):
        self.csv_path = Path(csv_path) if csv_path else None
        self.summary_csv_path = Path(summary_csv_path) if summary_csv_path else None
        self.delimiter = delimiter
        self.privacy_mode = privacy_mode

    def _safe_pdf_name(self, pdf_name):
        name = Path(pdf_name).name
        return privacy_hash(name, prefix="pdf") if self.privacy_mode else name

    @staticmethod
    def _one_line(text, max_len=180):
        t = re.sub(r"[\r\n]+", " ", str(text or "")).strip()
        return t[:max_len] if len(t) > max_len else t

    def log_field_scores(self, area, pdf_name, area_data, validation_info):
        if not self.csv_path:
            return
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        file_exists = self.csv_path.exists()
        with self.csv_path.open("a", newline="", encoding="utf-8-sig") as fp:
            writer = csv.DictWriter(
                fp, fieldnames=self.FIELD_HEADERS,
                delimiter=self.delimiter, lineterminator="\n",
            )
            if not file_exists:
                writer.writeheader()
            for field, info in validation_info.items():
                writer.writerow({
                    "timestamp": ts,
                    "area": area,
                    "pdf_name": self._safe_pdf_name(pdf_name),
                    "field": field,
                    "retrieval_sim": f"{info.get('retrieval_sim', -1):.4f}",
                    "cosine_sim": f"{info.get('cosine_sim', -1):.4f}",
                    "status": info.get("status", "unknown"),
                    "raw_answer_short": self._one_line(
                        area_data.get(field, NOT_MENTIONED)
                    ),
                })

    def log_pdf_summary(self, area, pdf_name, validation_info):
        if not self.summary_csv_path:
            return
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        total = len(validation_info)
        valid = sum(1 for v in validation_info.values()
                    if v["status"] == "validated")
        not_mentioned = sum(1 for v in validation_info.values()
                           if v["status"] == "not_mentioned")
        cosine_failed = sum(1 for v in validation_info.values()
                           if v["status"] == "cosine_failed")
        sims = [v["cosine_sim"] for v in validation_info.values()
                if v.get("cosine_sim", -1) > 0]
        avg_sim = sum(sims) / len(sims) if sims else -1.0

        file_exists = self.summary_csv_path.exists()
        with self.summary_csv_path.open("a", newline="", encoding="utf-8-sig") as fp:
            writer = csv.DictWriter(
                fp, fieldnames=self.SUMMARY_HEADERS,
                delimiter=self.delimiter, lineterminator="\n",
            )
            if not file_exists:
                writer.writeheader()
            writer.writerow({
                "timestamp": ts,
                "area": area,
                "pdf_name": self._safe_pdf_name(pdf_name),
                "total_fields": total,
                "fields_valid": valid,
                "fields_not_mentioned": not_mentioned,
                "fields_cosine_failed": cosine_failed,
                "avg_cosine_sim": f"{avg_sim:.4f}",
            })


class AreaStatsLogger:
    HEADERS = [
        "timestamp", "area", "pdfs_selected", "pdfs_processed",
        "rows_written", "duplicates_skipped", "no_text_skipped",
        "avg_valid_rate", "avg_cosine_sim",
    ]

    def __init__(self, csv_path, delimiter=";"):
        self.csv_path = Path(csv_path) if csv_path else None
        self.delimiter = delimiter
        self._areas = {}

    def start_area(self, area_name, pdfs_selected):
        self._areas[area_name] = {
            "pdfs_selected": pdfs_selected,
            "pdfs_processed": 0,
            "rows_written": 0,
            "duplicates_skipped": 0,
            "no_text_skipped": 0,
            "valid_rates": [],
            "cosine_sims": [],
        }

    def mark_duplicate(self, area_name):
        if area_name in self._areas:
            self._areas[area_name]["duplicates_skipped"] += 1

    def mark_no_text(self, area_name):
        if area_name in self._areas:
            self._areas[area_name]["no_text_skipped"] += 1

    def mark_processed(self, area_name, validation_info):
        info = self._areas.get(area_name)
        if not info:
            return
        info["pdfs_processed"] += 1
        total = len(validation_info)
        valid = sum(1 for v in validation_info.values()
                    if v["status"] == "validated")
        info["valid_rates"].append(valid / total if total else 0.0)
        sims = [v["cosine_sim"] for v in validation_info.values()
                if v.get("cosine_sim", -1) > 0]
        if sims:
            info["cosine_sims"].append(sum(sims) / len(sims))

    def mark_written(self, area_name):
        if area_name in self._areas:
            self._areas[area_name]["rows_written"] += 1

    def flush_area(self, area_name):
        if not self.csv_path:
            return
        info = self._areas.get(area_name)
        if not info:
            return
        avg_valid = (sum(info["valid_rates"]) / len(info["valid_rates"])
                     if info["valid_rates"] else 0.0)
        avg_cs = (sum(info["cosine_sims"]) / len(info["cosine_sims"])
                  if info["cosine_sims"] else -1.0)
        file_exists = self.csv_path.exists()
        with self.csv_path.open("a", newline="", encoding="utf-8-sig") as fp:
            writer = csv.DictWriter(
                fp, fieldnames=self.HEADERS,
                delimiter=self.delimiter, lineterminator="\n",
            )
            if not file_exists:
                writer.writeheader()
            writer.writerow({
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "area": area_name,
                "pdfs_selected": info["pdfs_selected"],
                "pdfs_processed": info["pdfs_processed"],
                "rows_written": info["rows_written"],
                "duplicates_skipped": info["duplicates_skipped"],
                "no_text_skipped": info["no_text_skipped"],
                "avg_valid_rate": f"{avg_valid:.4f}",
                "avg_cosine_sim": f"{avg_cs:.4f}",
            })


###############################################################################
# EXCEL WRITER
###############################################################################


class ExcelManager:
    def __init__(self, path, sheet_name, doi_registry=None, headers=None):
        self.path = path
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            wb = openpyxl.Workbook()
            if wb.sheetnames:
                wb.remove(wb[wb.sheetnames[0]])
            wb.save(p)
        self.wb = openpyxl.load_workbook(p)
        if sheet_name not in self.wb.sheetnames:
            ws = self.wb.create_sheet(title=sheet_name)
            if headers:
                ws.append(headers)
            self.wb.save(p)
        self.sheet = self.wb[sheet_name]
        self.doi_registry = doi_registry if doi_registry is not None else {}

    def save(self):
        self.wb.save(self.path)
        sheet_name = self.sheet.title
        self.wb = openpyxl.load_workbook(self.path)
        self.sheet = self.wb[sheet_name]

    def _find_col(self, header):
        for col in range(1, 250):
            val = self.sheet.cell(1, col).value
            if val and str(val).strip() == header:
                return col
        return None

    def _next_row(self):
        row = 4
        while True:
            if not any(self.sheet.cell(row, col).value for col in range(1, 80)):
                return row
            row += 1

    def is_duplicate_doi(self, doi):
        key = normalize_doi(doi)
        return bool(key and self.doi_registry.get(key, 0) > 0)

    @staticmethod
    def _sanitize_value(value):
        if not isinstance(value, str):
            return value
        cleaned = ILLEGAL_CHARACTERS_RE.sub("", value)
        cleaned = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F]", "", cleaned)
        cleaned = cleaned.replace("\ufffe", "").replace("\uffff", "")
        return cleaned

    def _last_used_col(self):
        last = 0
        for col in range(1, 500):
            if self.sheet.cell(1, col).value is not None:
                last = col
        return last

    def _find_or_create_col(self, header):
        col = self._find_col(header)
        if col is not None:
            return col
        new_col = self._last_used_col() + 1
        self.sheet.cell(1, new_col).value = header
        return new_col

    def _find_row_by_doi(self, doi):
        key = normalize_doi(doi)
        if not key:
            return None
        doi_col = self._find_col("DOI/URL")
        if doi_col is None:
            return None
        row = 4
        while True:
            if not any(self.sheet.cell(row, col).value for col in range(1, 80)):
                break
            cell_doi = self.sheet.cell(row, doi_col).value
            if normalize_doi(str(cell_doi) if cell_doi is not None else "") == key:
                return row
            row += 1
        return None

    def append_showcase(self, doi, new_cs):
        row = self._find_row_by_doi(doi)
        if row is None:
            return
        sc_col = self._find_or_create_col("Show_Case")
        cell = self.sheet.cell(row, sc_col)
        if isinstance(cell, MergedCell):
            return
        current = str(cell.value or "").strip()
        if not current or current == "NA":
            cell.value = new_cs
        elif new_cs not in current.split(", "):
            cell.value = current + f", {new_cs}"
        cell.alignment = Alignment(wrap_text=True, vertical="top")

    def write_row(self, metadata, area_data, doi, cs_label=None,
                  validation_info=None):
        row = self._next_row()
        row_id = row - 3

        doi_key = normalize_doi(doi)
        prev_count = self.doi_registry.get(doi_key, 0) if doi_key else 0
        is_duplicate = prev_count > 0
        duplicate_code = f"DUP-{prev_count + 1:04d}" if is_duplicate else ""
        if doi_key:
            self.doi_registry[doi_key] = prev_count + 1

        all_values = {
            "ID": row_id,
            "DOI/URL": doi,
            "CS": cs_label,
            "Duplicate DOI": "YES" if is_duplicate else "NO",
            "Duplicate Code": duplicate_code,
            **metadata,
            **area_data,
        }

        for header, value in all_values.items():
            col = self._find_col(header)
            if col is None:
                continue
            cell = self.sheet.cell(row, col)
            if isinstance(cell, MergedCell):
                continue
            cell.value = self._sanitize_value(value)
            cell.alignment = Alignment(wrap_text=True, vertical="top")

        sc_col = self._find_or_create_col("Show_Case")
        sc_cell = self.sheet.cell(row, sc_col)
        if not isinstance(sc_cell, MergedCell):
            sc_cell.value = cs_label if cs_label else "NA"
            sc_cell.alignment = Alignment(wrap_text=True, vertical="top")

        # Write validation status per field
        if validation_info:
            for field, info in validation_info.items():
                val_col = self._find_or_create_col(f"{field} [SIM]")
                if val_col:
                    vcell = self.sheet.cell(row, val_col)
                    if not isinstance(vcell, MergedCell):
                        status = info.get("status", "unknown")
                        cs = info.get("cosine_sim", -1)
                        label = f"{status} ({cs:.3f})" if cs > 0 else status
                        vcell.value = label
                        vcell.alignment = Alignment(wrap_text=True, vertical="top")

        return row


###############################################################################
# DISCOVERY
###############################################################################


def _normalize_showcase_ids(showcases):
    if not showcases:
        return None
    out = set()
    for sc in showcases:
        value = str(sc).strip().upper().replace("SC", "")
        if value.isdigit():
            out.add(value)
    return out if out else None


def collect_pdfs_recursive(pdf_root, area_name, showcases=None):
    root = Path(pdf_root)
    prefix = AREA_CONFIG[area_name]["showcase_prefix"]
    wanted = _normalize_showcase_ids(showcases)
    selected = []
    if not root.exists():
        return selected
    for sc_dir in sorted(root.glob("SC*")):
        if not sc_dir.is_dir():
            continue
        sc_num = sc_dir.name.upper().replace("SC", "")
        if wanted and sc_num not in wanted:
            continue
        for area_dir in sc_dir.glob(f"Pdfs_{prefix}_SC*"):
            if not area_dir.is_dir():
                continue
            pdfs = sorted(area_dir.rglob("*.pdf"))
            print(f"  -> {area_name} {sc_dir.name}/{area_dir.name}: "
                  f"{len(pdfs)} PDFs")
            selected.extend(pdfs)
    return selected


###############################################################################
# PROCESSOR
###############################################################################


class RAGv12Processor:
    def __init__(self, excel_path, area_name, api_client,
                 score_logger=None, area_stats_logger=None,
                 duplicate_log_csv=DEFAULT_DUPLICATE_LOG_CSV,
                 doi_registry=None, privacy_mode=False):
        config = AREA_CONFIG[area_name]
        self.area_name = area_name
        self.area_fields = config["fields"]
        self.score_logger = score_logger
        self.area_stats_logger = area_stats_logger
        self.privacy_mode = privacy_mode
        self.duplicate_log_csv = Path(duplicate_log_csv)
        self.duplicate_log_csv.parent.mkdir(parents=True, exist_ok=True)
        headers = [
            "ID", "DOI/URL", "CS", "Duplicate DOI", "Duplicate Code",
        ] + METADATA_FIELDS + self.area_fields
        self.excel = ExcelManager(
            excel_path, config["sheet"],
            doi_registry=doi_registry, headers=headers,
        )
        self.rag = RAGv12Extractor(api_client, area_name, self.area_fields)

    def _log_duplicate_skip(self, pdf_path, doi, cs_label):
        file_exists = self.duplicate_log_csv.exists()
        with self.duplicate_log_csv.open("a", newline="", encoding="utf-8-sig") as fp:
            writer = csv.DictWriter(
                fp,
                fieldnames=["timestamp", "area", "pdf_name", "doi", "cs",
                            "reason"],
                delimiter=";", lineterminator="\n",
            )
            if not file_exists:
                writer.writeheader()
            writer.writerow({
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "area": self.area_name,
                "pdf_name": (privacy_hash(Path(pdf_path).name, prefix="pdf")
                             if self.privacy_mode else Path(pdf_path).name),
                "doi": (privacy_hash(doi, prefix="doi")
                        if self.privacy_mode else doi),
                "cs": cs_label,
                "reason": "duplicate_doi",
            })

    def process_pdf(self, pdf_path):
        start = time.time()
        pdf_name = Path(pdf_path).name
        cs_label = extract_showcase_from_path(pdf_path)
        display_pdf_name = (
            privacy_hash(pdf_name, prefix="pdf")
            if self.privacy_mode else pdf_name
        )
        print(f"\n  PDF: {display_pdf_name}  [{cs_label}]")

        pdf = PDFProcessor(pdf_path)
        full_text = pdf.extract_text()
        if not full_text or len(full_text.strip()) < 200:
            print("  -> SKIP: no/insufficient text")
            if self.area_stats_logger:
                self.area_stats_logger.mark_no_text(self.area_name)
            return None

        first_pages = pdf.extract_first_n_pages_text(3)
        doi = pdf.extract_doi(first_pages or full_text)

        # Duplicate check
        if self.excel.is_duplicate_doi(doi):
            if self.privacy_mode:
                print("  -> DUPLICATE DOI detected — appending showcase")
            else:
                print(f"  -> DUPLICATE DOI: {doi} — appending showcase")
            self.excel.append_showcase(doi, cs_label)
            self._log_duplicate_skip(pdf_path, doi, cs_label)
            if self.area_stats_logger:
                self.area_stats_logger.mark_duplicate(self.area_name)
            return None

        # Metadata
        print("  -> Extracting metadata...")
        metadata = self.rag.extract_metadata(first_pages or full_text)

        # Per-field extraction with quote validation
        print("  -> Extracting fields...")
        area_data, validation_info = self.rag.extract_fields(full_text)

        # Log
        if self.score_logger:
            self.score_logger.log_field_scores(
                self.area_name, pdf_name, area_data, validation_info,
            )
            self.score_logger.log_pdf_summary(
                self.area_name, pdf_name, validation_info,
            )
        if self.area_stats_logger:
            self.area_stats_logger.mark_processed(
                self.area_name, validation_info,
            )

        # Write to Excel
        row = self.excel.write_row(
            metadata=metadata, area_data=area_data, doi=doi,
            cs_label=cs_label, validation_info=validation_info,
        )
        if self.area_stats_logger:
            self.area_stats_logger.mark_written(self.area_name)

        elapsed = time.time() - start
        valid_count = sum(1 for v in validation_info.values()
                         if v["status"] == "validated")
        print(f"  -> Row {row} written in {elapsed:.1f}s  "
              f"({valid_count}/{len(validation_info)} fields validated)")
        return row

    def run(self, pdfs, limit=None, save_every=2):
        if limit:
            pdfs = pdfs[:limit]
        print(f"\n[{self.area_name.upper()} RAG v12rc] PDFs selected: {len(pdfs)}")
        for index, pdf in enumerate(pdfs, start=1):
            self.process_pdf(pdf)
            if index % save_every == 0:
                print("  -> Batch save")
                self.excel.save()
        print("  -> Final save")
        self.excel.save()


###############################################################################
# PIPELINE
###############################################################################


def run_pipeline(area, excel_path, pdf_root, api_base_url, api_key,
                 extraction_model, embedder_model,
                 score_log_csv, score_summary_csv, area_stats_csv,
                 duplicate_log_csv, limit=None, save_every=2,
                 showcases=None, test_pdf=None, shuffle=False,
                 seed=None, privacy_mode=PRIVACY_MODE_DEFAULT):
    area_list = (["monitoring", "evaluation", "barriers"]
                 if area == "all" else [area])

    client = APIClient(
        api_base_url=api_base_url, api_key=api_key,
        extraction_model=extraction_model,
        embedder_model=embedder_model,
    )

    score_logger = (
        ScoreLogger(
            score_log_csv,
            summary_csv_path=score_summary_csv,
            privacy_mode=privacy_mode,
        )
        if score_log_csv or score_summary_csv else None
    )
    area_stats_logger = (
        AreaStatsLogger(area_stats_csv) if area_stats_csv else None
    )
    doi_registry = build_doi_registry(excel_path)

    for area_name in area_list:
        if test_pdf:
            p = Path(test_pdf)
            pdfs = [p] if p.exists() else []
        else:
            pdfs = collect_pdfs_recursive(pdf_root, area_name,
                                          showcases=showcases)
        if not pdfs:
            print(f"[WARN] Skipping {area_name}: no PDFs found")
            continue

        if shuffle:
            rng = random.Random(seed)
            rng.shuffle(pdfs)
            print(f"  [INFO] Shuffled {len(pdfs)} PDFs (seed={seed})")

        effective_pdfs = pdfs[:limit] if limit else pdfs
        if area_stats_logger:
            area_stats_logger.start_area(
                area_name=area_name, pdfs_selected=len(effective_pdfs),
            )

        processor = RAGv12Processor(
            excel_path=excel_path, area_name=area_name,
            api_client=client, score_logger=score_logger,
            area_stats_logger=area_stats_logger,
            duplicate_log_csv=duplicate_log_csv,
            doi_registry=doi_registry,
            privacy_mode=privacy_mode,
        )
        processor.run(pdfs=pdfs, limit=limit, save_every=save_every)

        if area_stats_logger:
            area_stats_logger.flush_area(area_name)


###############################################################################
# CLI
###############################################################################


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="RAG v12rc — LLM reranking (gpt-oss-120b) + cosine validation"
    )
    parser.add_argument("--area",
                        choices=["monitoring", "evaluation", "barriers", "all"],
                        default="all")
    parser.add_argument("--pdf-root", default=DEFAULT_PDF_ROOT)
    parser.add_argument("--excel", default=DEFAULT_EXCEL)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--save-every", type=int, default=2)
    parser.add_argument("--showcases", default="")
    parser.add_argument("--sheet-suffix", default="_v12Good")
    parser.add_argument("--test-pdf")

    parser.add_argument("--api-base-url", default=API_BASE_URL)
    parser.add_argument("--api-key", default=API_KEY)
    parser.add_argument("--extraction-model", default=EXTRACTION_MODEL)
    parser.add_argument("--embedder-model", default=EMBEDDER_MODEL)

    parser.add_argument("--score-log-csv", default=DEFAULT_SCORE_LOG_CSV)
    parser.add_argument("--disable-score-log", action="store_true")
    parser.add_argument("--score-summary-csv", default=DEFAULT_SCORE_SUMMARY_CSV)
    parser.add_argument("--area-stats-csv", default=DEFAULT_AREA_STATS_CSV)
    parser.add_argument("--duplicate-log-csv", default=DEFAULT_DUPLICATE_LOG_CSV)
    parser.add_argument("--seed", type=int, default=780464,
                        help="Random seed for reproducible PDF selection")
    parser.add_argument("--shuffle", action="store_true",
                        help="Randomly shuffle PDFs before applying --limit")
    parser.add_argument("--privacy", dest="privacy", action="store_true",
                        help="Enable privacy mode (anonymized log identifiers)")
    parser.add_argument("--no-privacy", dest="privacy", action="store_false",
                        help="Disable privacy mode and log real PDF names/DOIs")
    parser.set_defaults(privacy=PRIVACY_MODE_DEFAULT)

    args = parser.parse_args()

    if not args.api_key:
        raise ValueError(
            "No API key. Use --api-key or set WILLMA_API_KEY env var."
        )

    showcase_list = [s.strip() for s in args.showcases.split(",") if s.strip()]

    if args.sheet_suffix:
        for a in AREA_CONFIG:
            AREA_CONFIG[a]["sheet"] = (
                f"{AREA_CONFIG[a]['sheet']}{args.sheet_suffix}"
            )

    run_pipeline(
        area=args.area,
        excel_path=args.excel,
        pdf_root=args.pdf_root,
        api_base_url=args.api_base_url,
        api_key=args.api_key,
        extraction_model=args.extraction_model,
        embedder_model=args.embedder_model,
        score_log_csv=(None if args.disable_score_log
                       else args.score_log_csv),
        score_summary_csv=(None if args.disable_score_log
                           else args.score_summary_csv),
        area_stats_csv=args.area_stats_csv,
        duplicate_log_csv=args.duplicate_log_csv,
        limit=args.limit,
        save_every=args.save_every,
        showcases=showcase_list if showcase_list else None,
        test_pdf=args.test_pdf,
        shuffle=args.shuffle,
        seed=args.seed,
        privacy_mode=args.privacy,
    )
