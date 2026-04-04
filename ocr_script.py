"""
OCR Script - Extract text from document images and PDFs
This script reads images and PDFs from the 'documents' folder and extracts text using Tesseract OCR
"""

import os
import pytesseract
from PIL import Image
import cv2
from pathlib import Path
import pdfplumber

# Configure Tesseract path (important for Windows)
# If Tesseract is not found, uncomment and set the path below
# pytesseract.pytesseract.pytesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

class OCRProcessor:
    def __init__(self, documents_folder='documents', output_folder='output'):
        """
        Initialize the OCR processor
        
        Args:
            documents_folder: Folder containing document images and PDFs
            output_folder: Folder to save extracted text
        """
        self.documents_folder = documents_folder
        self.output_folder = output_folder
        
        # Create output folder if it doesn't exist
        Path(self.output_folder).mkdir(exist_ok=True)
        
    def process_image(self, image_path):
        """
        Extract text from a single image using OCR
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Extracted text string
        """
        try:
            # Open the image
            image = Image.open(image_path)
            
            # Optionally: preprocess the image for better OCR results
            # Convert to grayscale
            image = image.convert('L')
            
            # Extract text using Tesseract OCR
            extracted_text = pytesseract.image_to_string(image)
            
            return extracted_text
            
        except Exception as e:
            return f"Error processing {image_path}: {str(e)}"
    
    def process_all_documents(self):
        """
        Process all images and PDFs in the documents folder
        """
        # Supported formats
        image_formats = ('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff')
        pdf_formats = ('.pdf',)
        
        # Get all files
        all_files = [f for f in os.listdir(self.documents_folder)]
        image_files = [f for f in all_files if f.lower().endswith(image_formats)]
        pdf_files = [f for f in all_files if f.lower().endswith(pdf_formats)]
        
        if not image_files and not pdf_files:
            print(f"No image or PDF files found in {self.documents_folder}")
            return
        
        total_files = len(image_files) + len(pdf_files)
        print(f"Found {total_files} file(s) to process\n")
        
        # Process PDF files first
        for pdf_file in pdf_files:
            pdf_path = os.path.join(self.documents_folder, pdf_file)
            print(f"Processing PDF: {pdf_file}")
            print("-" * 50)
            
            try:
                # Extract text from PDF using pdfplumber (no OCR needed for searchable PDFs)
                with pdfplumber.open(pdf_path) as pdf:
                    extracted_text = ""
                    for page_num, page in enumerate(pdf.pages, 1):
                        page_text = page.extract_text()
                        extracted_text += f"--- Page {page_num} ---\n{page_text}\n\n"
                
                print("Extracted Text (first 500 characters):")
                preview = extracted_text[:500] + "..." if len(extracted_text) > 500 else extracted_text
                print(preview)
                print("-" * 50)
                
                # Save to text file
                output_filename = os.path.splitext(pdf_file)[0] + '_extracted.txt'
                output_path = os.path.join(self.output_folder, output_filename)
                
                with open(output_path, 'w', encoding='utf-8') as f:
                    f.write(extracted_text)
                
                print(f"✓ Saved to: {output_path}\n")
                
            except Exception as e:
                print(f"✗ Error processing {pdf_file}: {str(e)}\n")
        
        # Process image files
        for image_file in image_files:
            image_path = os.path.join(self.documents_folder, image_file)
            
            print(f"Processing: {image_file}")
            print("-" * 50)
            
            # Extract text
            extracted_text = self.process_image(image_path)
            
            # Display extracted text
            print("Extracted Text:")
            print(extracted_text)
            print("-" * 50)
            
            # Save to text file
            output_filename = os.path.splitext(image_file)[0] + '_extracted.txt'
            output_path = os.path.join(self.output_folder, output_filename)
            
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(extracted_text)
            
            print(f"✓ Saved to: {output_path}\n")

def main():
    """Main function to run the OCR processor"""
    
    # Create OCR processor instance
    ocr = OCRProcessor(documents_folder='documents', output_folder='output')
    
    # Process all documents
    ocr.process_all_documents()
    
    print("=" * 50)
    print("OCR processing complete!")
    print(f"Results saved in: {ocr.output_folder}")
    print("=" * 50)

if __name__ == "__main__":
    main()