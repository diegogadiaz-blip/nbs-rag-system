"""
RAG System for JSON Data - Nature-Based Solutions Cases
Extracts cases from JSON datasets and populates Excel with LLM analysis
"""

import json
import re
from pathlib import Path
import openpyxl
from openpyxl.styles import Alignment, Font
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import time
from filelock import FileLock
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse


# ============================================================================
# OLLAMA LLM MODEL
# ============================================================================

class OllamaLLM:
    """Ollama integration for information extraction"""
    
    # Column-specific prompts
    COLUMN_PROMPTS = {
        "Evaluation": "Summarize what evaluation frameworks, methods, or assessment approaches were used in this case. Include specific methodologies, metrics, or evaluation criteria mentioned.",
        "Monitoring": "Summarize the monitoring approaches, methods, protocols, or indicators used to track this initiative. Include frequency, duration, and what was monitored.",
        "Barriers": "Summarize the barriers, challenges, obstacles, or constraints encountered in this project. Include root causes and types of barriers (technical, financial, social, governance, etc.).",
        "Governance": "Summarize the governance arrangements, decision-making structures, stakeholder involvement, and institutional frameworks used in this case.",
        "Finance": "Summarize the financing mechanisms, funding sources, budget information, cost-benefit considerations, and economic aspects of this project."
    }
    
    def __init__(self, model_name="qwen3:8b", ollama_url="http://localhost:11434"):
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
    
    def extract_info(self, text_content, column_name):
        """Extract information using Ollama for specific column"""
        if not self.ollama_available:
            return "Ollama not available"
        
        if not text_content or len(text_content.strip()) < 10:
            return "NA"
        
        prompt_template = self.COLUMN_PROMPTS.get(column_name, 
            f"Summarize information about {column_name} from this case.")
        
        prompt = f"""{prompt_template}

Case information:
{text_content[:8000]}

Provide a clear, concise summary (2-4 sentences). If no relevant information, respond with only: NA"""
        
        for attempt in range(3):
            try:
                print(f"    [Ollama {column_name} attempt {attempt + 1}/3]", end=" ", flush=True)
                
                response = requests.post(
                    f"{self.ollama_url}/api/generate",
                    json={
                        "model": self.model_name,
                        "prompt": prompt,
                        "stream": False,
                        "temperature": 0.1,
                        "num_predict": 300,
                        "top_k": 30,
                        "top_p": 0.9
                    },
                    timeout=120
                )
                
                if response.status_code == 200:
                    answer = response.json().get("response", "").strip()
                    
                    # Check for "no information" responses
                    no_info = ["no information", "not mentioned", "does not provide", "not covered", "not specified"]
                    if not answer or len(answer) < 5 or answer.lower() in ["na", "n/a", "unknown"] or \
                       any(phrase in answer.lower() for phrase in no_info):
                        print("✓ (NA)")
                        return "NA"
                    
                    print("✓")
                    return answer
                
                if attempt < 2:
                    print(f"Error {response.status_code}, retrying...")
                    time.sleep(1)
                    continue
                return f"Error: Ollama returned {response.status_code}"
            
            except (requests.exceptions.Timeout, TimeoutError):
                print("Timeout" + (", retrying..." if attempt < 2 else ""))
                if attempt < 2:
                    time.sleep(1)
                else:
                    return "Error: Timeout"
            except KeyboardInterrupt:
                raise
            except Exception as e:
                if attempt < 2:
                    print(f"Error, retrying...")
                    time.sleep(1)
                    continue
                return f"Error: {str(e)}"


# ============================================================================
# JSON DATA EXTRACTOR
# ============================================================================

class JSONDataExtractor:
    """Extract and process JSON case study data"""
    
    def __init__(self, json_path):
        self.json_path = json_path
        self.data = []
        self.load_json()
    
    def load_json(self):
        """Load JSON data from file"""
        print(f"\n📂 Loading JSON from: {self.json_path}")
        try:
            with open(self.json_path, 'r', encoding='utf-8') as f:
                self.data = json.load(f)
            print(f"✓ Loaded {len(self.data)} total cases")
        except Exception as e:
            print(f"✗ Error loading JSON: {e}")
            raise
    
    def is_relevant_case(self, case):
        """Filter cases based on criteria (customize based on your JSON structure)"""
        # Example: Filter by ecological domain ID
        # Modify this method to match your JSON structure and filtering needs
        ecological_domains = case.get("field_ecological_domains", [])
        for domain in ecological_domains:
            if domain.get("target_id") == 49:  # Example: ID for specific ecosystem type
                return True
        return False
    
    def extract_case_info(self, case):
        """Extract relevant information from a case"""
        info = {
            "title": "",
            "source_url": "",
            "description": "",
            "full_text": "",
            "funding_sources": [],
            "governance_actors": [],
            "region": ""
        }
        
        # Extract title
        title_field = case.get("title", [])
        if title_field and len(title_field) > 0:
            info["title"] = title_field[0].get("value", "")
        
        # Extract URL from path field (customize based on your JSON structure)
        path_field = case.get("path", [])
        if path_field and len(path_field) > 0:
            alias = path_field[0].get("alias", "")
            if alias:
                info["source_url"] = alias  # Store path/URL as needed
        
        # Extract funding sources for summary
        funding_field = case.get("field_funding_source", [])
        for fund in funding_field:
            url = fund.get("url", "")
            if url:
                info["funding_sources"].append(url.split("/")[-1])
        
        # Extract governance actors for summary
        actors_field = case.get("field_key_actors_involved", [])
        for actor in actors_field:
            url = actor.get("url", "")
            if url:
                info["governance_actors"].append(url.split("/")[-1])
        
        # Extract region
        region_field = case.get("field_nbs_region", [])
        if region_field and len(region_field) > 0:
            info["region"] = region_field[0].get("value", "")
        
        # Extract description
        desc_field = case.get("field_short_description", [])
        if desc_field and len(desc_field) > 0:
            info["description"] = desc_field[0].get("value", "")
        
        # Build full text from multiple fields for LLM analysis
        text_parts = []
        
        # Add all relevant text fields
        fields_to_extract = [
            "field_short_description",
            "field_goals",
            "field_implementation_activities",
            "field_environmental_impacts_desc",
            "field_social_impacts_desc",
            "field_economic_impacts_desc",
            "field_monitoring_indicators",
            "field_monitoring_method",
            "field_impact_assessment_tool",
            "field_implementation_problems",
            "field_please_specify_roles",
            "field_funding_source",
            "field_funding_type",
            "field_list_of_references"
        ]
        
        for field in fields_to_extract:
            field_data = case.get(field, [])
            if field_data and len(field_data) > 0:
                if isinstance(field_data[0], dict) and "value" in field_data[0]:
                    value = field_data[0]["value"]
                    if value:
                        text_parts.append(f"{field}: {value}")
        
        info["full_text"] = "\n\n".join(text_parts)
        
        return info
    
    def filter_relevant_cases(self):
        """Filter and extract relevant cases based on criteria"""
        filtered_cases = []
        
        print(f"\n Filtering cases based on criteria...")
        for case in self.data:
            if self.is_relevant_case(case):
                case_info = self.extract_case_info(case)
                if case_info["title"]:  # Only include if has a title
                    filtered_cases.append(case_info)
        
        print(f"✓ Found {len(filtered_cases)} matching cases")
        return filtered_cases


# ============================================================================
# EXCEL MANAGER
# ============================================================================

class ExcelManager:
    """Thread-safe Excel file operations"""
    
    def __init__(self, excel_path):
        self.excel_path = Path(excel_path)
        self.lock_path = str(self.excel_path) + ".lock"
        self.file_lock = FileLock(self.lock_path, timeout=300)
        self.thread_lock = threading.RLock()
        
        # Create new workbook if doesn't exist
        if not self.excel_path.exists():
            self.workbook = openpyxl.Workbook()
            self.workbook.remove(self.workbook.active)  # Remove default sheet
        else:
            with self.file_lock:
                self.workbook = openpyxl.load_workbook(excel_path)
    
    def create_sheet(self, sheet_name):
        """Create new sheet with headers"""
        with self.thread_lock:
            if sheet_name not in self.workbook.sheetnames:
                sheet = self.workbook.create_sheet(sheet_name)
                
                # Define headers
                headers = ["Case Name", "Source URL", "Evaluation", "Monitoring", "Barriers", "Governance", "Finance"]
                
                # Write headers with formatting
                for col_num, header in enumerate(headers, 1):
                    cell = sheet.cell(row=1, column=col_num)
                    cell.value = header
                    cell.font = Font(bold=True, size=12)
                    cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
                
                # Set column widths
                sheet.column_dimensions['A'].width = 30  # Case Name
                sheet.column_dimensions['B'].width = 50  # Source URL
                sheet.column_dimensions['C'].width = 50  # Evaluation
                sheet.column_dimensions['D'].width = 50  # Monitoring
                sheet.column_dimensions['E'].width = 50  # Barriers
                sheet.column_dimensions['F'].width = 50  # Governance
                sheet.column_dimensions['G'].width = 50  # Finance
                
                print(f"✓ Created sheet '{sheet_name}' with headers")
    
    @staticmethod
    def _sanitize(value):
        """Remove chars disallowed in Excel XML"""
        if value is None:
            return value
        text = str(value)
        text = re.sub(r"[\x00-\x08\x0B-\x0C\x0E-\x1F\uFFFE\uFFFF]", "", text)
        return text
    
    def write_row(self, sheet_name, row_data):
        """Write a row of data to sheet"""
        with self.thread_lock:
            sheet = self.workbook[sheet_name]
            next_row = sheet.max_row + 1
            
            for col_num, value in enumerate(row_data, 1):
                cell = sheet.cell(row=next_row, column=col_num)
                cell.value = self._sanitize(value)
                cell.alignment = Alignment(wrap_text=True, vertical='top')
            
            return next_row
    
    def save(self):
        """Save workbook"""
        with self.file_lock:
            with self.thread_lock:
                self.workbook.save(self.excel_path)
                print(f"  💾 Saved to {self.excel_path}")


# ============================================================================
# UNA RAG PROCESSOR
# ============================================================================

class JSONRAGProcessor:
    """Main processor for JSON case study data"""
    
    def __init__(self, json_path, excel_path, sheet_name="Cases"):
        self.json_path = json_path
        self.excel_path = excel_path
        self.sheet_name = sheet_name
        
        self.extractor = JSONDataExtractor(json_path)
        self.model = OllamaLLM()
        self.excel = ExcelManager(excel_path)
        
        # Track all cases for summary
        self.all_cases_data = []
        
        # Create sheet
        self.excel.create_sheet(sheet_name)
    
    def process_case(self, case_info):
        """Process a single case with LLM"""
        print(f"\n Processing: {case_info['title']}")
        
        # Extract information for each column using LLM
        row_data = [
            case_info["title"],
            case_info["source_url"] or "No URL available"
        ]
        
        # Process each column with LLM
        columns = ["Evaluation", "Monitoring", "Barriers", "Governance", "Finance"]
        results = {}
        for column in columns:
            print(f"  → Extracting {column}...")
            result = self.model.extract_info(case_info["full_text"], column)
            results[column] = result
            row_data.append(result)
            time.sleep(0.5)  # Rate limiting
        
        # Store for summary
        case_info["llm_results"] = results
        
        return row_data, case_info
    
    def process_all_cases(self, max_cases=None):
        """Process all filtered cases"""
        # Filter for relevant cases
        cases = self.extractor.filter_relevant_cases()
        
        if max_cases:
            cases = cases[:max_cases]
        
        if not cases:
            print(" No matching cases found!")
            return
        
        print(f"\n Processing {len(cases)} cases...")
        start_time = time.time()
        
        processed = 0
        for idx, case_info in enumerate(cases, 1):
            try:
                row_data, enriched_case_info = self.process_case(case_info)
                row_num = self.excel.write_row(self.sheet_name, row_data)
                processed += 1
                
                # Store for summary
                self.all_cases_data.append(enriched_case_info)
                
                print(f"  ✓ Written to row {row_num} ({idx}/{len(cases)})")
                
                # Save every 5 cases
                if processed % 5 == 0:
                    self.excel.save()
            
            except KeyboardInterrupt:
                print("\n Interrupted - saving progress...")
                self.excel.save()
                raise
            except Exception as e:
                print(f"  ✗ Error processing case: {e}")
                # Write partial data
                row_data_partial = [case_info["title"], case_info.get("source_url", ""), 
                                  f"Error: {e}", "", "", "", ""]
                self.excel.write_row(self.sheet_name, row_data_partial)
        
        # Final save
        self.excel.save()
        
        duration = time.time() - start_time
        print(f"\n✓ Done! Processed {processed} cases in {duration:.1f}s")
        
        # Generate summary sheet
        if self.all_cases_data:
            print(f"\n Generating summary sheet...")
            self.generate_summary_sheet()
        
        print(f" Results saved to: {self.excel_path}")
    
    def generate_summary_sheet(self):
        """Generate summary sheet with aggregated statistics and links"""
        summary_sheet = "SUMMARY"
        
        # Create summary sheet
        self.excel.create_sheet(summary_sheet)
        
        # Analyze data
        total_cases = len(self.all_cases_data)
        
        # Count by funding source
        funding_counts = {}
        for case in self.all_cases_data:
            for funding in case.get("funding_sources", []):
                funding_counts[funding] = funding_counts.get(funding, 0) + 1
        
        # Count by region
        region_counts = {}
        for case in self.all_cases_data:
            region = case.get("region", "unknown")
            region_counts[region] = region_counts.get(region, 0) + 1
        
        # Analyze barriers, evaluation, monitoring
        categories = ["Barriers", "Evaluation", "Monitoring", "Governance", "Finance"]
        category_stats = {cat: {"with_data": 0, "cases": []} for cat in categories}
        
        for case in self.all_cases_data:
            results = case.get("llm_results", {})
            for cat in categories:
                result = results.get(cat, "")
                if result and result != "NA" and not result.startswith("Error"):
                    category_stats[cat]["with_data"] += 1
                    category_stats[cat]["cases"].append({
                        "title": case["title"],
                        "url": case["source_url"],
                        "content": result
                    })
        
        # Write summary data
        row = 1
        
        # Title
        self.excel.write_row(summary_sheet, ["CASE STUDY ANALYSIS - SUMMARY REPORT"])
        row += 1
        self.excel.write_row(summary_sheet, [f"Total Cases Analyzed: {total_cases}"])
        row += 2
        
        # Funding Sources
        self.excel.write_row(summary_sheet, ["FUNDING SOURCES"])
        row += 1
        for funding, count in sorted(funding_counts.items(), key=lambda x: -x[1]):
            # Get cases with this funding
            funding_cases = [c for c in self.all_cases_data if funding in c.get("funding_sources", [])]
            urls = " | ".join([c["source_url"] for c in funding_cases[:10]])  # First 10
            self.excel.write_row(summary_sheet, [
                f"{funding.replace('-', ' ').title()}",
                f"{count} cases",
                urls
            ])
            row += 1
        row += 1
        
        # Regional Distribution
        self.excel.write_row(summary_sheet, ["REGIONAL DISTRIBUTION"])
        row += 1
        for region, count in sorted(region_counts.items(), key=lambda x: -x[1]):
            region_cases = [c for c in self.all_cases_data if c.get("region") == region]
            urls = " | ".join([c["source_url"] for c in region_cases[:10]])
            self.excel.write_row(summary_sheet, [
                region.upper(),
                f"{count} cases",
                urls
            ])
            row += 1
        row += 1
        
        # Category Analysis
        for cat in categories:
            stats = category_stats[cat]
            self.excel.write_row(summary_sheet, [
                f"{cat.upper()} - {stats['with_data']}/{total_cases} cases have data"
            ])
            row += 1
            
            if stats["cases"]:
                # Show first few examples with links
                for i, case in enumerate(stats["cases"][:5], 1):
                    summary = case["content"][:100] + "..." if len(case["content"]) > 100 else case["content"]
                    self.excel.write_row(summary_sheet, [
                        f"  Example {i}:",
                        case["title"],
                        case["url"],
                        summary
                    ])
                    row += 1
                
                if len(stats["cases"]) > 5:
                    remaining_urls = " | ".join([c["url"] for c in stats["cases"][5:]])
                    self.excel.write_row(summary_sheet, [
                        f"  ... and {len(stats['cases']) - 5} more cases:",
                        remaining_urls
                    ])
                    row += 1
            row += 1
        
        # Use LLM to generate overall summaries
        print("  → Generating LLM-based summaries...")
        for cat in categories:
            stats = category_stats[cat]
            if stats["cases"]:
                # Combine all content for this category
                all_content = "\n---\n".join([
                    f"Case: {c['title']}\nURL: {c['url']}\n{c['content']}"
                    for c in stats["cases"][:20]  # Limit to first 20 to avoid token limits
                ])
                
                prompt = f"""Analyze these {cat.lower()} summaries from {len(stats['cases'])} case studies and provide:
1. Most common themes/approaches (3-5 bullet points)
2. Key findings or patterns across cases

Content from cases:
{all_content[:6000]}

Provide a concise summary (4-6 sentences)."""
                
                try:
                    response = requests.post(
                        f"{self.model.ollama_url}/api/generate",
                        json={
                            "model": self.model.model_name,
                            "prompt": prompt,
                            "stream": False,
                            "temperature": 0.2,
                            "num_predict": 400
                        },
                        timeout=180
                    )
                    
                    if response.status_code == 200:
                        summary = response.json().get("response", "").strip()
                        self.excel.write_row(summary_sheet, [
                            f"OVERALL {cat.upper()} SUMMARY:",
                            summary
                        ])
                        row += 1
                        print(f"  ✓ Generated {cat} summary")
                except Exception as e:
                    print(f"  ⚠ Could not generate {cat} summary: {e}")
        
        # Save
        self.excel.save()
        print(f"✓ Summary sheet created: '{summary_sheet}'")


# ============================================================================
# CLI
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="JSON Case Study Analysis to Excel")
    parser.add_argument("--json", default="data.json", help="Path to JSON file with case studies")
    parser.add_argument("--excel", default="Case_Study_Analysis.xlsx", help="Output Excel file")
    parser.add_argument("--sheet", default="Cases", help="Sheet name")
    parser.add_argument("--max-cases", type=int, help="Limit number of cases to process")
    args = parser.parse_args()
    
    processor = JSONRAGProcessor(
        json_path=args.json,
        excel_path=args.excel,
        sheet_name=args.sheet
    )
    
    processor.process_all_cases(max_cases=args.max_cases)
