#!/usr/bin/env python3
"""
Ukrainian Document OCR Parser
A comprehensive tool for processing scanned Ukrainian tax documents with OCR,
table detection, and structured data extraction.

Author: AI Assistant
Created: 2024
"""

import argparse
import os
import sys
import json
import re
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import cv2
import numpy as np
import pandas as pd
import pytesseract
from PIL import Image
from scipy import ndimage
import matplotlib.pyplot as plt


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DocumentPreprocessor:
    """Handle image preprocessing for optimal OCR results."""
    
    def __init__(self):
        self.target_dpi = 300
        
    def convert_to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """Convert image to grayscale."""
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image
        
    def denoise_image(self, image: np.ndarray, method: str = 'gaussian') -> np.ndarray:
        """Apply denoising to the image."""
        if method == 'gaussian':
            return cv2.GaussianBlur(image, (5, 5), 0)
        elif method == 'median':
            return cv2.medianBlur(image, 5)
        elif method == 'bilateral':
            return cv2.bilateralFilter(image, 9, 75, 75)
        return image
        
    def apply_thresholding(self, image: np.ndarray, method: str = 'otsu') -> np.ndarray:
        """Apply thresholding to create binary image."""
        if method == 'otsu':
            _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        elif method == 'adaptive':
            binary = cv2.adaptiveThreshold(
                image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
            )
        else:
            _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)
        return binary
        
    def detect_skew_angle(self, image: np.ndarray) -> float:
        """Detect skew angle of the document."""
        # Apply edge detection
        edges = cv2.Canny(image, 50, 150, apertureSize=3)
        
        # Use Hough line transform to detect lines
        lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=100)
        
        if lines is None:
            return 0.0
            
        # Calculate angles of detected lines
        angles = []
        for rho, theta in lines[:, 0]:
            angle = theta * 180 / np.pi
            # Convert to degrees relative to horizontal
            if angle > 90:
                angle = angle - 180
            angles.append(angle)
            
        # Return median angle to avoid outliers
        return np.median(angles) if angles else 0.0
        
    def deskew_image(self, image: np.ndarray) -> np.ndarray:
        """Deskew the image based on detected angle."""
        angle = self.detect_skew_angle(image)
        logger.info(f"Detected skew angle: {angle:.2f} degrees")
        
        if abs(angle) < 0.5:  # Skip rotation for very small angles
            return image
            
        # Get image center and rotation matrix
        (h, w) = image.shape[:2]
        center = (w // 2, h // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        # Apply rotation
        rotated = cv2.warpAffine(image, rotation_matrix, (w, h), 
                               flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return rotated
        
    def resize_for_ocr(self, image: np.ndarray, target_dpi: int = 300) -> np.ndarray:
        """Resize image to optimal DPI for OCR."""
        # Estimate current DPI (assume 72 DPI if unknown)
        current_dpi = 72
        scale_factor = target_dpi / current_dpi
        
        if scale_factor != 1.0:
            new_width = int(image.shape[1] * scale_factor)
            new_height = int(image.shape[0] * scale_factor)
            resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
            logger.info(f"Resized image from {image.shape} to {resized.shape}")
            return resized
        return image
        
    def resize_for_ocr_conservative(self, image: np.ndarray) -> np.ndarray:
        """Conservative resize that only upscales small images."""
        height, width = image.shape[:2]
        
        # Only resize if image is too small (less than 1500px width)
        if width < 3000:
            scale_factor = 3000 / width
            new_width = int(width * scale_factor)
            new_height = int(height * scale_factor)
            resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
            logger.debug(f"Upscaled image from {width}x{height} to {new_width}x{new_height}")
            return resized
        else:
            logger.debug("Image size sufficient, no resize needed")
            return image
        
    def clean_table_borders(self, image: np.ndarray) -> np.ndarray:
        """Apply morphological operations to clean table borders."""
        # Create morphological kernels
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25))
        
        # Detect horizontal and vertical lines
        horizontal_lines = cv2.morphologyEx(image, cv2.MORPH_OPEN, horizontal_kernel)
        vertical_lines = cv2.morphologyEx(image, cv2.MORPH_OPEN, vertical_kernel)
        
        # Combine lines
        table_structure = cv2.addWeighted(horizontal_lines, 0.5, vertical_lines, 0.5, 0.0)
        
        # Remove lines from original image
        cleaned = cv2.subtract(image, table_structure)
        return cleaned
        
    def preprocess_image(self, image_path: str) -> np.ndarray:
        """Complete preprocessing pipeline with gentle approach."""
        logger.info(f"Starting preprocessing of {image_path}")
        
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
            
        # Step 1: Convert to grayscale
        gray = self.convert_to_grayscale(image)
        logger.debug(f"Converted to grayscale: {gray.shape}")
        
        # Step 2: Gentle denoising only if image is very noisy
        # Check if denoising is needed by analyzing image variance
        image_variance = np.var(gray)
        if image_variance < 100:  # Very low variance indicates noise
            denoised = self.denoise_image(gray, method='bilateral')
            logger.debug("Applied gentle denoising")
        else:
            denoised = gray
            logger.debug("Skipped denoising - image quality sufficient")
        
        # Step 3: Detect and correct skew only if significant
        angle = self.detect_skew_angle(denoised)
        if abs(angle) > 1.0:  # Only correct significant skew
            deskewed = self.deskew_image(denoised)
            logger.debug(f"Corrected skew: {angle:.2f} degrees")
        else:
            deskewed = denoised
            logger.debug("Skipped deskewing - angle too small")
        
        # Step 4: Resize for optimal OCR (conservative scaling)
        resized = self.resize_for_ocr_conservative(deskewed)
        
        # Step 5: Return processed image WITHOUT aggressive thresholding
        # Let Tesseract handle its own binarization
        logger.info("Preprocessing completed with conservative approach")
        return resized


class OCRExtractor:
    """Handle OCR text extraction with Ukrainian language support."""
    
    def __init__(self):
        # OCR configurations optimized for document tables
        self.configs = [
            '--oem 3 --psm 3 -l ukr+eng',   # Fully automatic - best for mixed text/tables
            '--oem 3 --psm 6 -l ukr+eng',   # Uniform text block
            '--oem 3 --psm 4 -l ukr+eng',   # Single column of text
            '--oem 3 --psm 1 -l ukr+eng',   # Automatic page segmentation with OSD
        ]
        self.config = self.configs[0]
        
    def extract_text(self, image: np.ndarray) -> str:
        """Extract plain text from image with multiple OCR configurations."""
        best_text = ""
        best_length = 0
        
        for i, config in enumerate(self.configs):
            try:
                text = pytesseract.image_to_string(image, config=config)
                # Choose configuration that produces most text (usually more accurate)
                if len(text) > best_length:
                    best_text = text
                    best_length = len(text)
                    logger.debug(f"Config {i+1} produced {len(text)} characters")
            except Exception as e:
                logger.warning(f"OCR config {i+1} failed: {e}")
                continue
                
        if best_text:
            logger.info(f"OCR text extraction completed with {best_length} characters")
            return best_text
        else:
            logger.error("All OCR configurations failed")
            return ""
            
    def extract_data_with_boxes(self, image: np.ndarray) -> pd.DataFrame:
        """Extract structured data with bounding boxes."""
        try:
            data = pytesseract.image_to_data(image, config=self.config, output_type=pytesseract.Output.DICT)
            df = pd.DataFrame(data)
            # Filter out empty text
            df = df[df['text'].str.strip() != '']
            logger.info(f"OCR data extraction completed: {len(df)} text elements found")
            return df
        except Exception as e:
            logger.error(f"OCR data extraction failed: {e}")
            return pd.DataFrame()


class TableDetector:
    """Detect and extract tables from document images."""
    
    def __init__(self):
        pass
        
    def detect_table_lines(self, image: np.ndarray) -> Tuple[List, List]:
        """Detect horizontal and vertical lines in the image."""
        # Create copies for line detection
        horizontal = image.copy()
        vertical = image.copy()
        
        # Detect horizontal lines
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
        horizontal_lines = cv2.morphologyEx(horizontal, cv2.MORPH_OPEN, horizontal_kernel)
        
        # Detect vertical lines
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
        vertical_lines = cv2.morphologyEx(vertical, cv2.MORPH_OPEN, vertical_kernel)
        
        # Find contours
        h_contours, _ = cv2.findContours(horizontal_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        v_contours, _ = cv2.findContours(vertical_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        return h_contours, v_contours
        
    def extract_table_cells(self, image: np.ndarray, ocr_data: pd.DataFrame) -> List[Dict]:
        """Extract table cells and their contents."""
        h_lines, v_lines = self.detect_table_lines(image)
        
        # Get line coordinates
        horizontal_coords = []
        for contour in h_lines:
            x, y, w, h = cv2.boundingRect(contour)
            if w > 50:  # Filter short lines
                horizontal_coords.append(y)
                
        vertical_coords = []
        for contour in v_lines:
            x, y, w, h = cv2.boundingRect(contour)
            if h > 50:  # Filter short lines
                vertical_coords.append(x)
                
        horizontal_coords = sorted(list(set(horizontal_coords)))
        vertical_coords = sorted(list(set(vertical_coords)))
        
        # Create cell grid
        cells = []
        for i in range(len(horizontal_coords) - 1):
            for j in range(len(vertical_coords) - 1):
                cell_top = horizontal_coords[i]
                cell_bottom = horizontal_coords[i + 1]
                cell_left = vertical_coords[j]
                cell_right = vertical_coords[j + 1]
                
                # Find text within cell boundaries
                cell_text = []
                for _, row in ocr_data.iterrows():
                    text_x = row['left']
                    text_y = row['top']
                    text_w = row['width']
                    text_h = row['height']
                    
                    # Check if text is within cell
                    if (cell_left <= text_x <= cell_right and 
                        cell_top <= text_y <= cell_bottom):
                        cell_text.append(row['text'])
                        
                cells.append({
                    'row': i,
                    'col': j,
                    'text': ' '.join(cell_text),
                    'bounds': (cell_left, cell_top, cell_right, cell_bottom)
                })
                
        logger.info(f"Extracted {len(cells)} table cells")
        return cells


class DataStructurer:
    """Structure extracted data and identify key fields."""
    
    def __init__(self):
        self.field_patterns = {
            'tax_period': [
                r'(?i)(?:податков|звітн)[а-яіїєґ\s]*період[а-яіїєґ\s]*[:\-]?\s*(\d{4})',
                r'(\d{4})\s*року?',
                r'(\d{1,2})\s*квартал',
                r'(\d{4})\s*рок',
                r'квартал[а-яіїєґ\s]*(\d{1,2})'
            ],
            'taxpayer_name': [
                r'(?i)платник[а-яіїєґ\s]*[:\-]?\s*([А-ЯІЇЄҐ][а-яіїєґ\s]{10,50})',
                r'ВАСЛІОГ[А-ЯІЇЄҐ\s]*([А-ЯІЇЄҐ][а-яіїєґ\s]+)',
                r'([А-ЯІЇЄҐ][а-яіїєґ]+\s+[А-ЯІЇЄҐ][а-яіїєґ]+\s+[А-ЯІЇЄҐ][а-яіїєґ]+)',
                r'(?:прізвище|ім\'я)[а-яіїєґ\s]*[:\-]?\s*([А-ЯІЇЄҐ][а-яіїєґ\s]+)'
            ],
            'tax_address': [
                r'(?i)(?:податков|адрес)[а-яіїєґ\s]*[:\-]?\s*([^\n]+)',
                r'(\d{5})[,\s]*([А-ЯІЇЄҐ][а-яіїєґ\s]+(?:область|обл))',
                r'(?:м\.|місто|село|с\.)\s*([А-ЯІЇЄҐ][а-яіїєґ\s]+)',
                r'(?:вул\.|вулиця)\s*([А-ЯІЇЄҐ][а-яіїєґ\s]+)'
            ],
            'kved_code': [
                r'(?i)код[а-яіїєґ\s]*КВЕД[а-яіїєґ\s]*[:\-]?\s*(\d{2}\.?\d{2})',
                r'КВЕД[а-яіїєґ\s]*[:\-]?\s*(\d{2}\.?\d{2})',
                r'(\d{2}\.\d{2})',
                r'(\d{4,5})'
            ],
            'kved_name': [
                r'(?i)назва[а-яіїєґ\s]*КВЕД[а-яіїєґ\s]*[:\-]?\s*([^\n]{10,100})',
                r'(?:розд|торг|опт)[а-яіїєґ\s]*([а-яіїєґ\s]{20,100})',
            ],
            'registration_number': [
                r'(?i)(?:реєстр|номер)[а-яіїєґ\s]*[:\-]?\s*(\d{10})',
                r'(?:РНОКПП|рнокпп)[а-яіїєґ\s]*[:\-]?\s*(\d{10})',
                r'(\d{10})',
                r'(\d{2}\d{2}\d{6})'
            ],
            'phone': [
                r'(?i)телефон[а-яіїєґ\s]*[:\-]?\s*(\d{10})',
                r'(\d{3}\d{3}\d{4})',
                r'(\d{2}\d{8})',
                r'0\d{2}\d{7}'
            ],
            'email': [
                r'([a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,})',
                r'(?i)email[а-яіїєґ\s]*[:\-]?\s*([a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,})'
            ],
            'year': [
                r'(\d{4})\s*рок',
                r'20[12]\d'
            ],
            'quarter': [
                r'(\d{1,2})\s*квартал',
                r'кварт[а-яіїєґ]*[а-яіїєґ\s]*(\d{1,2})'
            ]
        }
        
    def extract_field_value(self, text: str, field_name: str) -> Optional[str]:
        """Extract specific field value using regex patterns."""
        patterns = self.field_patterns.get(field_name, [])
        
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
            if match:
                return match.group(1) if match.groups() else match.group(0)
        return None
        
    def extract_all_fields(self, text: str) -> Dict[str, Any]:
        """Extract all structured fields from text."""
        fields = {}
        
        for field_name in self.field_patterns.keys():
            value = self.extract_field_value(text, field_name)
            if value:
                fields[field_name] = value.strip()
                
        logger.info(f"Extracted {len(fields)} structured fields")
        return fields
        
    def extract_table_data(self, cells: List[Dict]) -> List[Dict]:
        """Structure table data into rows and columns."""
        if not cells:
            return []
            
        # Group cells by row
        rows = {}
        for cell in cells:
            row_idx = cell['row']
            if row_idx not in rows:
                rows[row_idx] = []
            rows[row_idx].append(cell)
            
        # Sort cells in each row by column
        structured_rows = []
        for row_idx in sorted(rows.keys()):
            row_cells = sorted(rows[row_idx], key=lambda x: x['col'])
            row_data = {
                'row_index': row_idx,
                'columns': [cell['text'] for cell in row_cells]
            }
            structured_rows.append(row_data)
            
        logger.info(f"Structured {len(structured_rows)} table rows")
        return structured_rows


class OutputManager:
    """Handle output file generation in multiple formats."""
    
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def save_text(self, text: str, filename: str = "extracted_text.txt") -> str:
        """Save OCR text to file."""
        filepath = self.output_dir / filename
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(text)
        logger.info(f"Saved text to {filepath}")
        return str(filepath)
        
    def save_json(self, data: Dict[str, Any], filename: str = "structured_data.json") -> str:
        """Save structured data to JSON file."""
        filepath = self.output_dir / filename
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info(f"Saved JSON to {filepath}")
        return str(filepath)
        
    def save_csv(self, data: List[Dict], filename: str = "table_data.csv") -> str:
        """Save table data to CSV file."""
        if not data:
            logger.warning("No table data to save")
            return ""
            
        filepath = self.output_dir / filename
        
        # Convert to DataFrame
        max_cols = max(len(row['columns']) for row in data) if data else 0
        rows = []
        for row_data in data:
            row = row_data['columns'] + [''] * (max_cols - len(row_data['columns']))
            rows.append(row)
            
        df = pd.DataFrame(rows)
        df.to_csv(filepath, index=False, encoding='utf-8')
        logger.info(f"Saved CSV to {filepath}")
        return str(filepath)
        
    def save_processed_image(self, image: np.ndarray, filename: str = "processed_image.png") -> str:
        """Save processed image for debugging."""
        filepath = self.output_dir / filename
        cv2.imwrite(str(filepath), image)
        logger.info(f"Saved processed image to {filepath}")
        return str(filepath)


class UkrainianDocumentParser:
    """Main class that orchestrates the document parsing process."""
    
    def __init__(self, output_dir: str = "output"):
        self.preprocessor = DocumentPreprocessor()
        self.ocr_extractor = OCRExtractor()
        self.table_detector = TableDetector()
        self.data_structurer = DataStructurer()
        self.output_manager = OutputManager(output_dir)
        
    def process_document(self, input_path: str) -> Dict[str, Any]:
        """Process a single document through the complete pipeline."""
        logger.info(f"Processing document: {input_path}")
        
        # Step 1: Try original image first (often best for good quality scans)
        original_image = cv2.imread(input_path)
        original_gray = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
        
        logger.info("Testing original image quality...")
        original_text = self.ocr_extractor.extract_text(original_gray)
        original_data = self.ocr_extractor.extract_data_with_boxes(original_gray)
        
        # Step 2: Try preprocessing if original results are poor
        if len(original_text.strip()) < 200:  # Poor OCR results
            logger.info("Original image quality poor, trying preprocessing...")
            processed_image = self.preprocessor.preprocess_image(input_path)
            
            processed_text = self.ocr_extractor.extract_text(processed_image)
            processed_data = self.ocr_extractor.extract_data_with_boxes(processed_image)
            
            # Use whichever produces better results
            if len(processed_text) > len(original_text):
                logger.info("Preprocessing improved results")
                ocr_text = processed_text
                ocr_data = processed_data
                final_image = processed_image
            else:
                logger.info("Original image was better than preprocessed")
                ocr_text = original_text
                ocr_data = original_data
                final_image = original_gray
        else:
            logger.info("Original image quality sufficient, skipping preprocessing")
            ocr_text = original_text
            ocr_data = original_data
            final_image = original_gray
        
        # Save the final processed image for debugging
        self.output_manager.save_processed_image(final_image)
        
        # Step 3: Table detection
        table_cells = self.table_detector.extract_table_cells(final_image, ocr_data)
        
        # Step 4: Data structuring
        structured_fields = self.data_structurer.extract_all_fields(ocr_text)
        structured_tables = self.data_structurer.extract_table_data(table_cells)
        
        # Step 5: Output generation
        text_file = self.output_manager.save_text(ocr_text)
        
        output_data = {
            'document_path': input_path,
            'extracted_fields': structured_fields,
            'tables': structured_tables,
            'processing_stats': {
                'text_length': len(ocr_text),
                'num_tables': len(structured_tables),
                'num_fields': len(structured_fields)
            }
        }
        
        json_file = self.output_manager.save_json(output_data)
        csv_file = self.output_manager.save_csv(structured_tables)
        
        logger.info("Document processing completed successfully")
        
        return {
            'success': True,
            'output_files': {
                'text': text_file,
                'json': json_file,
                'csv': csv_file
            },
            'stats': output_data['processing_stats']
        }


def main():
    """Main entry point for the application."""
    parser = argparse.ArgumentParser(
        description="Ukrainian Document OCR Parser - Extract structured data from scanned documents"
    )
    parser.add_argument(
        '--input', '-i',
        required=True,
        help='Path to input document image (PNG, JPG, TIFF)'
    )
    parser.add_argument(
        '--output', '-o',
        default='output',
        help='Output directory for results (default: output)'
    )
    parser.add_argument(
        '--debug', '-d',
        action='store_true',
        help='Enable debug logging'
    )
    
    args = parser.parse_args()
    
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Validate input file
    if not os.path.exists(args.input):
        logger.error(f"Input file does not exist: {args.input}")
        sys.exit(1)
    
    # Validate input file extension
    valid_extensions = ['.png', '.jpg', '.jpeg', '.tiff', '.tif', '.bmp']
    if not any(args.input.lower().endswith(ext) for ext in valid_extensions):
        logger.error(f"Unsupported file format. Supported: {', '.join(valid_extensions)}")
        sys.exit(1)
    
    try:
        # Initialize parser
        parser = UkrainianDocumentParser(output_dir=args.output)
        
        # Process document
        result = parser.process_document(args.input)
        
        if result['success']:
            print("\n" + "="*60)
            print("DOCUMENT PROCESSING COMPLETED SUCCESSFULLY")
            print("="*60)
            print(f"Input document: {args.input}")
            print(f"Output directory: {args.output}")
            print("\nGenerated files:")
            for file_type, filepath in result['output_files'].items():
                if filepath:
                    print(f"  {file_type.upper()}: {filepath}")
            
            print(f"\nProcessing statistics:")
            stats = result['stats']
            print(f"  Text length: {stats['text_length']} characters")
            print(f"  Tables found: {stats['num_tables']}")
            print(f"  Fields extracted: {stats['num_fields']}")
            print("="*60)
        else:
            logger.error("Document processing failed")
            sys.exit(1)
            
    except KeyboardInterrupt:
        logger.info("Processing interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        if args.debug:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
