# OCR Project - Document Text Extraction

This project uses Tesseract OCR to extract text from document images.

## Project Structure

```
OCR_Project/
├── documents/          # Place your images here
├── output/            # Extracted text files will be saved here
├── ocr_script.py      # Main OCR script
├── pyproject.toml     # Project dependencies
└── README.md          # This file
```

## Installation

### Step 1: Install Tesseract OCR (Windows)

1. Download the installer from: https://github.com/UB-Mannheim/tesseract/wiki
2. Run the installer (tesseract-ocr-w64-v5.x.exe)
3. Install to default location: `C:\Program Files\Tesseract-OCR`

### Step 2: Set Up Python Environment

Navigate to this project folder and run:

```bash
uv sync
```

This will install all required Python packages:
- pillow (image processing)
- pytesseract (Python wrapper for Tesseract)
- opencv-python (image processing)

## Usage

### Step 1: Add Document Images

1. Place your image files (JPG, PNG, TIFF, etc.) in the `documents/` folder
2. Supported formats: `.png`, `.jpg`, `.jpeg`, `.bmp`, `.gif`, `.tiff`

### Step 2: Run OCR

Execute the script using uv:

```bash
uv run python ocr_script.py
```

Or run directly with Python:

```bash
python ocr_script.py
```

### Step 3: Check Results

The extracted text will be saved as `.txt` files in the `output/` folder.

Example:
- Input: `documents/invoice.jpg`
- Output: `output/invoice_extracted.txt`

## How It Works

1. **Image Loading**: Reads images from the documents folder
2. **Preprocessing**: Converts images to grayscale for better OCR accuracy
3. **Text Extraction**: Uses Tesseract OCR engine to extract text
4. **Output**: Saves extracted text to individual text files

## Troubleshooting

### Tesseract not found error:

If you get "tesseract is not installed or it's not in your PATH", do one of:

**Option 1: Update the script with full path**
Edit `ocr_script.py` and add after imports:
```python
pytesseract.pytesseract.pytesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
```

**Option 2: Add to Windows PATH**
1. Open Settings → System → Advanced system settings
2. Click Environment Variables
3. Add `C:\Program Files\Tesseract-OCR` to PATH

### Poor OCR results:

- Ensure images are clear and well-lit
- Increase image resolution (300+ DPI is ideal)
- Try adjusting image preprocessing in the script

## Example

Place a scanned document image:
```
documents/myhandwriting.jpg
```

Run:
```bash
uv run python ocr_script.py
```

Output created:
```
output/myhandwriting_extracted.txt
```

## Next Steps

- Improve OCR accuracy with better image preprocessing
- Add support for batch processing with progress bar
- Integrate with database for document management
- Add language detection for multi-language documents