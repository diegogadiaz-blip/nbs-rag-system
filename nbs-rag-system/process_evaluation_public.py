"""
EVALUATION Category RAG Script
Processes evaluation PDFs and fills the "Evaluation" sheet in Excel
"""

from pathlib import Path
from ragsystemv2_public import RAGProcessor


def main():
    """Main function - processes evaluation-related PDFs"""
    
    # ===== STEP 1: Set up paths =====
    # Get the current folder where this script is located
    base_path = Path(__file__).parent
    print(f"Working directory: {base_path}")
    
    # Path to the folder with evaluation PDFs
    pdf_folder = base_path / "training_evaluation"
    print(f"PDF folder: {pdf_folder}")
    
    # Path to the Excel file
    excel_path = base_path / "wetlands_nbs_repository.xlsx"
    print(f"Excel file: {excel_path}")
    
    
    # ===== STEP 2: Define which columns to fill =====
    # These column names must match exactly what's in the Excel "Evaluation" sheet
    columns_to_fill = [
        "Evaluation Framework Used",
        "HYDROLOGICAL PERFORMANCE EVALUATION",
        "LIFE CYCLE ASSESSMENT",
        "SOCIAL ASSESSMENT ",
        "ECONOMIC ASSESSMENT",
        "ECOLOGICAL EFFECTIVENESS",
        "OVERALL EVALUATION & TRANSFERABILITY",
        "ADDITIONAL EVALUATION DATA (Interesting findings from papers)"
    ]
    
    
    # ===== STEP 3: Create the RAG Processor =====
    # This creates an instance of our RAGProcessor with:
    # - The PDF folder to read from
    # - The Excel file to write to
    # - The sheet name ("Evaluation")
    # - The columns we want to fill
    processor = RAGProcessor(
        pdf_folder=str(pdf_folder),
        excel_path=str(excel_path),
        sheet_name="Evaluation",
        columns_to_fill=columns_to_fill
    )
    
    
    # ===== STEP 4: Run the processor =====
    # This will:
    # 1. Find all PDFs in training_evaluation folder
    # 2. Extract text and metadata from each PDF
    # 3. Use the LLM to extract information for each column
    # 4. Write everything to the Excel file
    processor.process_pdfs_parallel(threads=4, max_files=None, batch_save=5)


# Run the main function when this script is executed
if __name__ == "__main__":
    main()
