"""
BARRIERS Category RAG Script
Processes barriers PDFs and fills the "Barriers" sheet in Excel
"""

from pathlib import Path
from ragsystemv2_public import RAGProcessor


def main():
    """Main function - processes barriers-related PDFs"""
    
    # ===== STEP 1: Set up paths =====
    # Get the current folder where this script is located
    base_path = Path(__file__).parent
    print(f"Working directory: {base_path}")
    
    # Path to the folder with barriers PDFs
    pdf_folder = base_path / "training_barriers"
    print(f"PDF folder: {pdf_folder}")
    
    # Path to the Excel file
    excel_path = base_path / "wetlands_nbs_repository.xlsx"
    print(f"Excel file: {excel_path}")
    
    
    # ===== STEP 2: Define which columns to fill =====
    # These column names must match exactly what's in the Excel "Barriers" sheet
    columns_to_fill = [
        "Project Phase",
        "Barrier Type/Category",
        "Barrier Description",
        "Stakeholders Affected",
        "Root Causes",
        "Solutions/Interventions Applied",
        "Effectiveness of Solutions",
        "Lessons Learned",
        "Recommendations for Future Projects",
        "Additional Notes"
    ]
    
    
    # ===== STEP 3: Create the RAG Processor =====
    # This creates an instance of our RAGProcessor with:
    # - The PDF folder to read from
    # - The Excel file to write to
    # - The sheet name ("Barriers")
    # - The columns we want to fill
    processor = RAGProcessor(
        pdf_folder=str(pdf_folder),
        excel_path=str(excel_path),
        sheet_name="Barriers",
        columns_to_fill=columns_to_fill
    )
    
    
    # ===== STEP 4: Run the processor =====
    # This will:
    # 1. Find all PDFs in training_barriers folder
    # 2. Extract text and metadata from each PDF
    # 3. Use the LLM to extract information for each column
    # 4. Write everything to the Excel file
    processor.process_pdfs_parallel(threads=4, max_files=None, batch_save=5)


# Run the main function when this script is executed
if __name__ == "__main__":
    main()
