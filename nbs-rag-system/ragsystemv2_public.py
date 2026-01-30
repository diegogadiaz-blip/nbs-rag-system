"""
RAG System - PDF processing with Ollama LLM and Excel output
A parallel processing system for extracting information from research papers
"""

import re
from pathlib import Path
import pdfplumber
import openpyxl
from openpyxl.styles import Alignment
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import time
from filelock import FileLock
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse


# ============================================================================
# PDF PROCESSOR
# ============================================================================

class PDFProcessor:
    """Extract text and metadata from PDF files"""
    
    def __init__(self, pdf_path):
        self.pdf_path = pdf_path
    
    def extract_text(self):
        """Extract all text from PDF"""
        full_text = ""
        try:
            with pdfplumber.open(self.pdf_path) as pdf:
                for page in pdf.pages:
                    if page_text := page.extract_text():
                        full_text += page_text + "\n"
        except Exception as e:
            print(f"Error reading PDF {self.pdf_path}: {e}")
        return full_text
    
    def extract_metadata(self):
        """Extract title, author, year, and DOI"""
        metadata = {"title": "", "authors": "", "year": "", "doi": ""}
        
        try:
            with pdfplumber.open(self.pdf_path) as pdf:
                if pdf.metadata:
                    metadata["title"] = pdf.metadata.get("Title", "")
                    metadata["authors"] = pdf.metadata.get("Author", "")
                
                # Extract from first 3 pages
                first_pages = "".join(page.extract_text() + "\n" for page in pdf.pages[:3])
                
                # Find DOI and year
                if dois := re.findall(r'10\.\d{4,}/[^\s]+', first_pages):
                    doi = dois[0].rstrip('.,;:)')
                    metadata["doi"] = f"https://doi.org/{doi}"
                    if year_match := re.search(r'10\.\d{4,}/(\d{4})', doi):
                        metadata["year"] = year_match.group(1)
                
                # Fallback year extraction
                if not metadata["year"]:
                    if years := re.findall(r'\b(?:19|20)\d{2}\b', first_pages):
                        metadata["year"] = years[-1]
                
                # Fallback URL extraction if no DOI
                if not metadata["doi"]:
                    if urls := re.findall(r'https?://[^\s]+', first_pages):
                        for url in urls:
                            if 'doi.org' in url:
                                metadata["doi"] = url.rstrip('.,;:)')
                                break
                        else:
                            metadata["doi"] = urls[0].rstrip('.,;:)')
        
        except Exception as e:
            print(f"Error extracting metadata: {e}")
        
        return metadata


# ============================================================================
# LLM MODEL (Ollama)
# ============================================================================

class LFMModel:
    """Ollama integration for information extraction"""
    
    # Keyword mapping for relevance scoring
    KEYWORD_MAP = {
        "Evaluation Framework Used": ["evaluation framework", "methodology", "assessment", "criteria", "metric"],
        "HYDROLOGICAL PERFORMANCE EVALUATION": ["hydrological", "hydrology", "water level", "discharge", "runoff", "flow"],
        "LIFE CYCLE ASSESSMENT": ["life cycle", "lca", "embodied", "cradle", "inventory"],
        "SOCIAL ASSESSMENT ": ["social", "community", "stakeholder", "acceptance", "engagement"],
        "ECONOMIC ASSESSMENT": ["economic", "cost", "benefit", "finance", "budget"],
        "ECOLOGICAL EFFECTIVENESS": ["ecological", "biodiversity", "species", "habitat", "ecosystem"],
        "OVERALL EVALUATION & TRANSFERABILITY": ["overall", "conclusion", "transferability", "replicability"],
        "Monitoring Framework": ["monitoring", "protocol", "design", "plan", "method"],
        "Monitoring Duration (Years)": ["duration", "year", "month", "period"],
        "Monitoring Frequency": ["frequency", "interval", "weekly", "monthly", "daily"],
        "HYDROLOGICAL MONITORING": ["flow", "discharge", "runoff", "water level"],
        "WATER QUALITY MONITORING": ["water quality", "ph", "turbidity", "nitrate", "nitrogen"],
        "CARBON & BIODIVERSITY MONITORING": ["carbon", "ghg", "biodiversity", "species"],
        "ECONOMIC MONITORING": ["economic", "cost", "benefit", "finance"],
        "SOCIAL MONITORING": ["social", "community", "engagement"],
        "Project Phase": ["phase", "planning", "design", "construction", "operation"],
        "Barrier Type/Category": ["barrier", "constraint", "challenge", "category"],
        "Barrier Description": ["barrier", "problem", "issue", "description"],
        "Stakeholders Affected": ["stakeholder", "community", "agency", "farmer"],
        "Root Causes": ["root cause", "underlying", "driver", "reason"],
        "Solutions/Interventions Applied": ["solution", "intervention", "mitigation", "action"],
        "Effectiveness of Solutions": ["effective", "success", "impact", "result"],
        "Lessons Learned": ["lesson", "learned", "insight"],
        "Recommendations for Future Projects": ["recommendation", "future", "suggest"],
    }
    
    def __init__(self, model_name="yourmodel", ollama_url="http://localhost:11434"):
        self.model_name = model_name
        self.ollama_url = ollama_url
        self.ollama_available = False
        
        try:
            response = requests.get(f"{self.ollama_url}/api/tags", timeout=5)
            if response.status_code == 200:
                print(f"✓ Connected to Ollama: {self.model_name}")
                self.ollama_available = True
            else:
                print(f"⚠ Ollama not responding (status {response.status_code})")
        except Exception as e:
            print(f"⚠ Cannot connect to Ollama: {e}")
    
    def _make_chunks(self, text, chunk_size=1500, overlap=200):
        """Split text into overlapping chunks"""
        if not text:
            return []
        chunks = []
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunks.append(text[start:end])
            if end == len(text):
                break
            start = end - overlap
        return chunks
    
    def _score_chunk(self, chunk, column_name):
        """Score chunk relevance using keywords + semantic similarity"""
        keywords = self.KEYWORD_MAP.get(column_name, [column_name.lower()])
        text_lower = chunk.lower()
        
        # Keyword score
        keyword_score = sum(text_lower.count(kw) for kw in keywords)
        
        # Semantic score
        semantic_score = 0
        try:
            column_text = " ".join([column_name] + keywords)
            vectorizer = TfidfVectorizer(lowercase=True, stop_words='english', ngram_range=(1, 2))
            vectors = vectorizer.fit_transform([column_text, text_lower])
            similarity = cosine_similarity(vectors[0:1], vectors[1:2]).flatten()[0]
            semantic_score = int(similarity * 10)
        except:
            pass
        
        return (keyword_score * 0.4) + (semantic_score * 0.6)
    
    def _select_relevant_chunks(self, text, column_name, max_chars=12000, max_chunks=8):
        """Select most relevant chunks for a column"""
        chunks = self._make_chunks(text)
        if not chunks:
            return text[:2000]
        
        scored = [(self._score_chunk(ch, column_name), idx, ch) for idx, ch in enumerate(chunks)]
        scored.sort(key=lambda x: (-x[0], x[1]))
        
        selected = []
        total_len = 0
        for score, _, ch in scored:
            if score == 0 and selected:
                break
            if len(selected) >= max_chunks or total_len + len(ch) > max_chars:
                break
            selected.append(ch)
            total_len += len(ch)
        
        return "\n\n---\n\n".join(selected) if selected else text[:2000]
    
    def extract_info(self, pdf_text, column_name):
        """Extract information using Ollama"""
        if not self.ollama_available:
            raise RuntimeError("Ollama is not available")
        
        context = self._select_relevant_chunks(pdf_text, column_name)
        prompt = f"""Extract relevant information about "{column_name}" from this research paper.
Provide actual findings, methodology, metrics, or results. Include all relevant information.
If the topic is not covered at all, respond with only: NA

Paper excerpts:
{context}

What information does this paper provide about {column_name}?:"""
        
        for attempt in range(6):
            try:
                print(f"    [Ollama attempt {attempt + 1}/6]", end=" ", flush=True)
                
                response = requests.post(
                    f"{self.ollama_url}/api/generate",
                    json={
                        "model": self.model_name,
                        "prompt": prompt,
                        "stream": False,
                        "temperature": 0.1,
                        "num_predict": 400,
                        "top_k": 30,
                        "top_p": 0.9
                    },
                    timeout=900
                )
                
                if response.status_code == 200:
                    answer = response.json().get("response", "").strip()
                    
                    # Check for "no information" responses
                    no_info = ["no information", "not mentioned", "does not provide", "not covered"]
                    if not answer or len(answer) < 5 or answer.lower() in ["na", "n/a"] or \
                       any(phrase in answer.lower() for phrase in no_info):
                        print("✓ (NA)")
                        return "NA"
                    
                    print("✓")
                    return answer
                
                if attempt < 5:
                    print(f"Error {response.status_code}, retrying...")
                    continue
                raise RuntimeError(f"Ollama error {response.status_code}")
            
            except (requests.exceptions.Timeout, TimeoutError):
                print("Timeout" + (", retrying..." if attempt < 5 else ""))
                if attempt == 5:
                    raise RuntimeError("Ollama timed out")
            except KeyboardInterrupt:
                raise
            except Exception as e:
                if attempt < 5:
                    print(f"Error, retrying...")
                    continue
                raise


# ============================================================================
# EXCEL MANAGER
# ============================================================================

class ExcelManager:
    """Thread-safe Excel file operations"""
    
    def __init__(self, excel_path):
        self.excel_path = excel_path
        self.lock_path = str(excel_path) + ".lock"
        self.file_lock = FileLock(self.lock_path, timeout=300)
        self.thread_lock = threading.RLock()
        
        with self.file_lock:
            self.workbook = openpyxl.load_workbook(excel_path)

    @staticmethod
    def _sanitize(value):
        """Remove chars disallowed in Excel XML"""
        if value is None:
            return value
        text = str(value)
        # Strip control chars and invalid XML chars (incl. U+FFFE/U+FFFF)
        text = re.sub(r"[\x00-\x08\x0B-\x0C\x0E-\x1F\uFFFE\uFFFF]", "", text)
        return text
    
    def get_headers(self, sheet_name):
        """Get all column headers from sheet"""
        with self.thread_lock:
            sheet = self.workbook[sheet_name]
            return [cell.value for cell in sheet[1] if cell.value]
    
    def find_next_row(self, sheet_name):
        """Find next empty row (starts at row 4)"""
        with self.thread_lock:
            sheet = self.workbook[sheet_name]
            for row_num in range(4, sheet.max_row + 10):
                if not sheet.cell(row=row_num, column=2).value and \
                   not sheet.cell(row=row_num, column=3).value:
                    return row_num
            return sheet.max_row + 1
    
    def set_cell(self, sheet_name, row, column_name, value):
        """Write value to cell with text wrapping"""
        with self.thread_lock:
            sheet = self.workbook[sheet_name]
            
            # Find column number
            col_num = None
            for col, cell in enumerate(sheet[1], 1):
                if cell.value == column_name:
                    col_num = col
                    break
            
            if col_num:
                cell = sheet.cell(row=row, column=col_num)
                cell.value = self._sanitize(value)
                cell.alignment = Alignment(wrap_text=True, vertical='top')
                preview_val = self._sanitize(value)
                preview = preview_val[:50] + "..." if len(preview_val) > 50 else preview_val
                print(f"      ✓ {column_name}: {preview}")
            else:
                print(f"      ⚠ Column '{column_name}' not found")
    
    def save(self):
        """Save workbook and reload"""
        with self.file_lock:
            with self.thread_lock:
                self.workbook.save(self.excel_path)
                self.workbook = openpyxl.load_workbook(self.excel_path)


# ============================================================================
# RAG PROCESSOR
# ============================================================================

class RAGProcessor:
    """Main processor: parallel extraction + batched saves"""
    
    def __init__(self, pdf_folder, excel_path, sheet_name, columns_to_fill=None):
        self.pdf_folder = Path(pdf_folder)
        self.excel_path = excel_path
        self.sheet_name = sheet_name
        self.used_rows = set()
        self.row_lock = threading.RLock()
        
        self.model = LFMModel()
        self.excel = ExcelManager(excel_path)
        
        # Validate sheet name
        with self.excel.thread_lock:
            resolved = next((s for s in self.excel.workbook.sheetnames 
                           if s.lower() == sheet_name.lower()), None)
            if not resolved:
                raise ValueError(f"Sheet '{sheet_name}' not found")
            self.sheet_name = resolved
        
        # Auto-detect columns (exclude metadata)
        if columns_to_fill:
            self.columns_to_fill = columns_to_fill
        else:
            headers = self.excel.get_headers(self.sheet_name)
            meta_cols = {"Source Title", "Authors", "Year", "DOI/URL"}
            self.columns_to_fill = [h for h in headers if h and h not in meta_cols]
    
    def extract_pdf_data(self, pdf_file):
        """Extract all data from PDF (no Excel writes)"""
        processor = PDFProcessor(str(pdf_file))
        pdf_text = processor.extract_text()
        metadata = processor.extract_metadata()
        
        if not pdf_text:
            return {"skip": True, "reason": "no text", "pdf": Path(pdf_file).name}
        
        data = {}
        for column in self.columns_to_fill:
            try:
                data[column] = self.model.extract_info(pdf_text, column)
            except Exception:
                data[column] = "NA"
        
        return {"skip": False, "meta": metadata, "data": data, "pdf": Path(pdf_file).name}
    
    def write_result_row(self, meta, data):
        """Write one result row to Excel (thread-safe)"""
        with self.row_lock:
            row = self.excel.find_next_row(self.sheet_name)
            while row in self.used_rows:
                row += 1
            self.used_rows.add(row)
        
        # Write metadata
        self.excel.set_cell(self.sheet_name, row, "Source Title", meta.get("title", ""))
        self.excel.set_cell(self.sheet_name, row, "Authors", meta.get("authors", ""))
        self.excel.set_cell(self.sheet_name, row, "Year", meta.get("year", ""))
        self.excel.set_cell(self.sheet_name, row, "DOI/URL", meta.get("doi", ""))
        
        # Write content
        for col, val in data.items():
            self.excel.set_cell(self.sheet_name, row, col, val)
        
        return row
    
    def process_pdfs_parallel(self, threads=4, max_files=None, batch_save=5):
        """Process PDFs in parallel with batched saves"""
        pdf_files = sorted(self.pdf_folder.glob("*.pdf"))
        if max_files:
            pdf_files = pdf_files[:max_files]
        
        if not pdf_files:
            print("No PDFs found!")
            return
        
        print(f"\n[{self.sheet_name}] Processing {len(pdf_files)} PDFs ({threads} threads, save every {batch_save})")
        
        processed, skipped = 0, 0
        start = time.time()
        
        try:
            with ThreadPoolExecutor(max_workers=threads) as pool:
                futures = [pool.submit(self.extract_pdf_data, f) for f in pdf_files]
                
                for fut in as_completed(futures):
                    res = fut.result()
                    
                    if res.get("skip"):
                        print(f"   Skipping {res['pdf']}: {res.get('reason')}")
                        skipped += 1
                        continue
                    
                    row = self.write_result_row(res["meta"], res["data"])
                    processed += 1
                    print(f"  ✓ Row {row}: {res['pdf']} ({processed}/{len(pdf_files)})")
                    
                    # Batch save
                    if processed % batch_save == 0:
                        print(f"  Saving batch...")
                        self.excel.save()
                
                # Final save
                if processed % batch_save != 0:
                    print(f"   Final save...")
                    self.excel.save()
        
        except KeyboardInterrupt:
            print("\n⚠ Interrupted - saving progress...")
            self.excel.save()
            raise
        
        duration = time.time() - start
        print(f"\n✓ Done: {processed} processed, {skipped} skipped in {duration:.1f}s")


# ============================================================================
# CLI
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG parallel PDF processor")
    parser.add_argument("--pdf-dir", default=".", help="PDF folder")
    parser.add_argument("--excel", required=True, help="Excel workbook path")
    parser.add_argument("--sheet", default="EVALUATION", help="Sheet name")
    parser.add_argument("--threads", type=int, default=4, help="Parallel threads")
    parser.add_argument("--max-files", type=int, help="Limit PDFs")
    parser.add_argument("--batch", type=int, default=5, help="Save every N papers")
    args = parser.parse_args()
    
    proc = RAGProcessor(
        pdf_folder=args.pdf_dir,
        excel_path=args.excel,
        sheet_name=args.sheet,
        columns_to_fill=None
    )
    proc.process_pdfs_parallel(
        threads=args.threads,
        max_files=args.max_files,
        batch_save=args.batch
    )


