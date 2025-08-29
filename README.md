# Ukrainian Document OCR Parser

A comprehensive Python application for processing scanned Ukrainian tax documents with OCR, table detection, and structured data extraction.

## Features

- **Smart Image Preprocessing**: Intelligent preprocessing that tests original image quality first, only applying transformations when needed
- **Multi-language OCR**: Ukrainian and English text recognition using Tesseract
- **Table Detection**: Automatic detection and extraction of table structures
- **Field Extraction**: Structured extraction of key document fields using regex patterns
- **Multiple Output Formats**: Results saved in TXT, JSON, and CSV formats
- **Modular Design**: Clean, maintainable code with comprehensive logging

## Requirements

- Python 3.7+
- Tesseract OCR with Ukrainian language pack
- OpenCV
- Various Python packages (see requirements.txt)

## Installation

1. **Install Tesseract OCR**:
   
   **macOS (using Homebrew):**
   ```bash
   brew install tesseract
   brew install tesseract-lang
   ```
   
   **Ubuntu/Debian:**
   ```bash
   sudo apt-get update
   sudo apt-get install tesseract-ocr tesseract-ocr-ukr tesseract-ocr-eng
   ```
   
   **Windows:**
   Download and install from: https://github.com/UB-Mannheim/tesseract/wiki

2. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd ScanDataExtractor
   ```

3. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Basic Usage

```bash
python main.py --input "path/to/document.png" --output "results/"
```

### Advanced Usage

```bash
# Enable debug logging
python main.py --input "document.png" --output "output/" --debug

# Process multiple formats
python main.py --input "scan.jpg" --output "results/"
python main.py --input "document.tiff" --output "results/"
```

### Command Line Arguments

- `--input, -i`: Path to input document image (required)
- `--output, -o`: Output directory for results (default: "output")
- `--debug, -d`: Enable debug logging

### Supported File Formats

- PNG
- JPG/JPEG
- TIFF/TIF
- BMP

## Output Files

The application generates three types of output files:

1. **extracted_text.txt**: Raw OCR text output
2. **structured_data.json**: Structured fields and metadata
3. **table_data.csv**: Extracted table data in spreadsheet format
4. **processed_image.png**: Preprocessed image (for debugging)

### Sample JSON Output

```json
{
  "document_path": "input/document.png",
  "extracted_fields": {
    "tax_period": "2024",
    "taxpayer_name": "ВАСЛІОГ ДО МАРІЯ ПЕТРІВНА",
    "tax_address": "23600, Вінницька область, Тульчинський район",
    "kved_code": "47.72",
    "registration_number": "2051606240",
    "phone": "0687564475"
  },
  "tables": [
    {
      "row_index": 0,
      "columns": ["Податкова декларація платника єдиного податку", "X", "Звітна"]
    }
  ],
  "processing_stats": {
    "text_length": 1234,
    "num_tables": 5,
    "num_fields": 6
  }
}
```

## Extracted Fields

The application automatically extracts the following Ukrainian tax document fields:

- **Податковий період** (Tax Period): Year and quarter information
- **Платник** (Taxpayer): Full name of the taxpayer
- **Податкова адреса** (Tax Address): Complete address
- **Код КВЕД** (KVED Code): Economic activity classification code
- **Назва КВЕД** (KVED Name): Economic activity description
- **Реєстраційний номер** (Registration Number): Tax registration number
- **Телефон** (Phone): Contact phone number
- **Email**: Email address (if present)

## Architecture

The application uses a modular design with the following components:

### DocumentPreprocessor
- **Smart Processing**: Tests original image quality first
- Conservative preprocessing approach to avoid over-processing
- Automatic skew detection and correction (only when needed)
- Gentle noise reduction when required
- Intelligent image scaling for optimal OCR
- Fallback to original image when preprocessing degrades quality

### OCRExtractor
- Text extraction with Ukrainian language support
- Structured data extraction with bounding boxes
- Configurable Tesseract parameters

### TableDetector
- Horizontal and vertical line detection
- Table cell boundary identification
- Content mapping to table cells

### DataStructurer
- Regex-based field extraction
- Table data organization
- Structured output formatting

### OutputManager
- Multi-format file output (TXT, JSON, CSV)
- UTF-8 encoding support
- Automatic directory creation

## Configuration

### OCR Configuration
The application uses the following Tesseract configuration:
- Language: Ukrainian + English (`-l ukr+eng`)
- OCR Engine Mode: 3 (default)
- Page Segmentation Mode: 6 (uniform text block)

### Image Processing Parameters
- Target DPI: 300 (adjustable in DocumentPreprocessor)
- Gaussian blur kernel: 5x5
- Morphological kernels: 25x1 (horizontal), 1x25 (vertical)

## Troubleshooting

### Common Issues

1. **"Tesseract not found" error**:
   - Ensure Tesseract is installed and in PATH
   - Verify Ukrainian language pack is installed

2. **Poor OCR accuracy**:
   - Check image quality and resolution
   - Ensure document is properly aligned
   - Try different denoising methods

3. **Missing table detection**:
   - Verify table has clear borders
   - Adjust morphological kernel sizes if needed
   - Check if document skew was properly corrected

### Debug Mode

Enable debug mode for detailed processing information:
```bash
python main.py --input document.png --debug
```

## Performance Tips

- Use high-resolution input images (300+ DPI recommended)
- Ensure good lighting and contrast in scanned documents
- Remove background noise before processing
- Process documents in batch for better efficiency

## Development

### Code Style
- Follows PEP8 conventions
- Comprehensive docstrings
- Type hints for better code maintainability
- Extensive logging for debugging

### Testing
Test the application with the provided sample:
```bash
python main.py --input input/1_2-1.png --output test_output/ --debug
```

## License

This project is open source. Please refer to the LICENSE file for details.

## Contributing

Contributions are welcome! Please follow these guidelines:
1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure code follows PEP8 style
5. Submit a pull request

## Support

For issues and questions:
1. Check the troubleshooting section
2. Enable debug mode for detailed logs
3. Create an issue with sample input and error logs
