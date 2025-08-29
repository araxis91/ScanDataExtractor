#!/usr/bin/env python3
"""
Test script to compare different preprocessing approaches
"""

import cv2
import numpy as np
import pytesseract
from main import DocumentPreprocessor
import matplotlib.pyplot as plt

def test_preprocessing_approaches(image_path):
    """Test different preprocessing approaches and show results."""
    
    print("Testing Preprocessing Approaches")
    print("=" * 40)
    
    # Load original image
    original = cv2.imread(image_path)
    original_gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    
    print(f"Original image size: {original_gray.shape}")
    
    # Test 1: Original image OCR
    print("\n1. Testing original image...")
    original_text = pytesseract.image_to_string(original_gray, config='--oem 3 --psm 3 -l ukr+eng')
    print(f"   Text length: {len(original_text)} characters")
    print(f"   First 100 chars: {original_text[:100].replace(chr(10), ' ')}")
    
    # Test 2: Conservative preprocessing
    print("\n2. Testing conservative preprocessing...")
    preprocessor = DocumentPreprocessor()
    conservative_image = preprocessor.preprocess_image(image_path)
    conservative_text = pytesseract.image_to_string(conservative_image, config='--oem 3 --psm 3 -l ukr+eng')
    print(f"   Text length: {len(conservative_text)} characters")
    print(f"   First 100 chars: {conservative_text[:100].replace(chr(10), ' ')}")
    
    # Test 3: Aggressive preprocessing (old method)
    print("\n3. Testing aggressive preprocessing...")
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    denoised = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Aggressive resize
    scale_factor = 300 / 72  # Assume 72 DPI to 300 DPI
    new_width = int(gray.shape[1] * scale_factor)
    new_height = int(gray.shape[0] * scale_factor)
    resized = cv2.resize(denoised, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
    
    # Aggressive thresholding
    _, binary = cv2.threshold(resized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    aggressive_text = pytesseract.image_to_string(binary, config='--oem 3 --psm 3 -l ukr+eng')
    print(f"   Text length: {len(aggressive_text)} characters")
    print(f"   First 100 chars: {aggressive_text[:100].replace(chr(10), ' ')}")
    
    # Summary
    print("\n" + "=" * 40)
    print("SUMMARY:")
    print(f"Original:      {len(original_text):4d} characters")
    print(f"Conservative:  {len(conservative_text):4d} characters")
    print(f"Aggressive:    {len(aggressive_text):4d} characters")
    print("=" * 40)
    
    # Determine best approach
    results = [
        ("Original", len(original_text), original_text),
        ("Conservative", len(conservative_text), conservative_text),
        ("Aggressive", len(aggressive_text), aggressive_text)
    ]
    
    best = max(results, key=lambda x: len(x[2].strip()))
    print(f"\nBest approach: {best[0]} ({best[1]} characters)")
    
    # Save images for comparison
    cv2.imwrite('comparison_original.png', original_gray)
    cv2.imwrite('comparison_conservative.png', conservative_image)
    cv2.imwrite('comparison_aggressive.png', binary)
    
    print("\nSaved comparison images:")
    print("  - comparison_original.png")
    print("  - comparison_conservative.png") 
    print("  - comparison_aggressive.png")

if __name__ == "__main__":
    import sys
    
    image_path = sys.argv[1] if len(sys.argv) > 1 else "./input/document.png"
    test_preprocessing_approaches(image_path)
