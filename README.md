# RAG System for Wetlands and Nature Based Solutions Research Analysis

A sophisticated Python-based RAG (Retrieval-Augmented Generation) system for extracting and analyzing information from research papers about wetlands and Nature-Based Solutions. The system uses local LLMs via Ollama to process PDF documents and JSON data, extracting structured information into Excel spreadsheets.

##  Overview

This project provides tools for automated extraction and analysis of research literature on Nature-Based Solutions, specifically focusing on:
- **Evaluation frameworks** and assessment methodologies
- **Monitoring** protocols and indicators
- **Barriers** and challenges in implementation


The system supports both PDF-based research papers and structured JSON datasets, making it versatile for different data sources.

##  Features

- **Parallel PDF Processing**: Multi-threaded extraction from research papers
- **Intelligent Chunking**: Smart text segmentation with relevance scoring
- **LLM Integration**: Uses Ollama for local, privacy-preserving AI analysis
- **Excel Output**: Structured data export with metadata (authors, DOI, year)
- **Thread-Safe Operations**: Concurrent processing with file locking
- **JSON Data Processing**: Extract and analyze structured datasets
- **Summary Generation**: Automated aggregation and insight generation
- **Configurable Categories**: Flexible column mapping for different research domains


## Project Structure

```
nbs-rag-system/
├── ragsystemv2_public.py          # Core RAG system for PDF processing
├── rag_JSON_public.py                  # JSON data processor for case study datasets
├── process_barriers_public.py     # Barriers category processor
├── process_evaluation_public.py   # Evaluation category processor
├── process_monitoring_public.py   # Monitoring category processor
├── requirements.txt               # Python dependencies
├── README.md                      # This file
└── data/
    ├── training_barriers/         # PDF folder for barriers
    ├── training_evaluation/       # PDF folder for evaluation
    ├── training_monitoring/       # PDF folder for monitoring
    └── data.json                  # JSON dataset (optional)
```

### Excel Sheet Structure

The system expects Excel sheets with specific column headers:

**Evaluation Sheet:**
- Source Title, Authors, Year, DOI/URL
- Evaluation Framework Used
- HYDROLOGICAL PERFORMANCE EVALUATION
- LIFE CYCLE ASSESSMENT
- SOCIAL ASSESSMENT
- ECONOMIC ASSESSMENT
- ECOLOGICAL EFFECTIVENESS
- OVERALL EVALUATION & TRANSFERABILITY

**Monitoring Sheet:**
- Source Title, Authors, Year, DOI/URL
- Monitoring Framework
- Monitoring Duration (Years)
- Monitoring Frequency
- HYDROLOGICAL MONITORING
- WATER QUALITY MONITORING
- CARBON & BIODIVERSITY MONITORING
- ECONOMIC MONITORING
- SOCIAL MONITORING

**Barriers Sheet:**
- Source Title, Authors, Year, DOI/URL
- Project Phase
- Barrier Type/Category
- Barrier Description
- Stakeholders Affected
- Root Causes
- Solutions/Interventions Applied
- Effectiveness of Solutions
- Lessons Learned
- Recommendations for Future Projects


##  How It Works

### PDF Processing Pipeline

1. **PDF Reading**: Extract text using `pdfplumber`
2. **Metadata Extraction**: Parse titles, authors, DOIs, years
3. **Text Chunking**: Split documents into overlapping chunks
4. **Relevance Scoring**: Rank chunks by keyword + semantic similarity
5. **LLM Extraction**: Send relevant chunks to Ollama for information extraction
6. **Excel Writing**: Structured output with thread-safe file operations
7. **Batch Saving**: Periodic saves to prevent data loss

### JSON Processing Pipeline

1. **Data Loading**: Read JSON file with case studies
2. **Filtering**: Select cases matching criteria (e.g., inland wetlands)
3. **Field Extraction**: Parse structured fields from JSON
4. **LLM Analysis**: Summarize information for each category
5. **Excel Export**: Write cases and generate summary statistics
6. **Aggregation**: Create summary sheets with cross-case insights

### Intelligent Chunking Strategy

The system uses a hybrid approach for relevance:
- **Keyword matching** (40% weight): Direct term frequency
- **Semantic similarity** (60% weight): TF-IDF + cosine similarity
- **Overlap**: 200-character overlap between chunks for context
- **Selection**: Top 8 chunks, max 12,000 characters

##  License

This project is open-source and available under the Apache License 2.0.

##  Citation

If you use this tool in your research, please cite:

```bibtex
@software{nbs_rag_system,
  title={RAG System for Nature-Based Solutions Research Analysis},
  author={Diego Gallardo Diaz PhD candidate},
  year={2026},
  url={https://github.com/diegogadiaz/nbs-rag-system}
}
```

##  Acknowledgments

- Built with [Ollama](https://ollama.ai) for local LLM inference
- Uses [pdfplumber](https://github.com/jsvine/pdfplumber) for PDF extraction
- Developed for NBS4Drought EU funded project

##  Contact

For questions, issues, or collaborations, please open an issue on GitHub.


---

**Version**: 2.0  
**Last Updated**: January 2026  
**Status**: Active Development









