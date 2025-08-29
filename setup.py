#!/usr/bin/env python3
"""
Setup script for Ukrainian Document OCR Parser
"""

import os
import sys
import subprocess
import platform

def check_python_version():
    """Check if Python version is compatible."""
    if sys.version_info < (3, 7):
        print("Error: Python 3.7 or higher is required")
        sys.exit(1)
    print(f"✓ Python {sys.version} detected")

def check_tesseract():
    """Check if Tesseract is installed."""
    try:
        result = subprocess.run(['tesseract', '--version'], 
                              capture_output=True, text=True)
        if result.returncode == 0:
            print("✓ Tesseract OCR is installed")
            return True
    except FileNotFoundError:
        pass
    
    print("✗ Tesseract OCR not found")
    print_tesseract_installation_instructions()
    return False

def check_ukrainian_language():
    """Check if Ukrainian language pack is available."""
    try:
        result = subprocess.run(['tesseract', '--list-langs'], 
                              capture_output=True, text=True)
        if 'ukr' in result.stdout:
            print("✓ Ukrainian language pack is available")
            return True
    except:
        pass
    
    print("✗ Ukrainian language pack not found")
    print("Please install Ukrainian language pack for Tesseract")
    return False

def print_tesseract_installation_instructions():
    """Print platform-specific installation instructions."""
    system = platform.system()
    
    print("\nTesseract Installation Instructions:")
    print("=" * 40)
    
    if system == "Darwin":  # macOS
        print("macOS (using Homebrew):")
        print("  brew install tesseract")
        print("  brew install tesseract-lang")
        
    elif system == "Linux":
        print("Ubuntu/Debian:")
        print("  sudo apt-get update")
        print("  sudo apt-get install tesseract-ocr tesseract-ocr-ukr tesseract-ocr-eng")
        print("\nCentOS/RHEL/Fedora:")
        print("  sudo yum install tesseract tesseract-langpack-ukr tesseract-langpack-eng")
        
    elif system == "Windows":
        print("Windows:")
        print("  Download from: https://github.com/UB-Mannheim/tesseract/wiki")
        print("  Install both Tesseract and Ukrainian language pack")
        
    print("=" * 40)

def install_python_dependencies():
    """Install Python dependencies."""
    print("Installing Python dependencies...")
    try:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'], 
                      check=True)
        print("✓ Python dependencies installed successfully")
        return True
    except subprocess.CalledProcessError:
        print("✗ Failed to install Python dependencies")
        return False

def run_demo():
    """Run the demo to test installation."""
    print("\nRunning demo test...")
    try:
        subprocess.run([sys.executable, 'demo.py'], check=True)
        print("✓ Demo completed successfully")
        return True
    except subprocess.CalledProcessError:
        print("✗ Demo failed")
        return False

def main():
    """Main setup function."""
    print("Ukrainian Document OCR Parser - Setup")
    print("=" * 40)
    
    # Check requirements
    check_python_version()
    
    tesseract_ok = check_tesseract()
    ukrainian_ok = check_ukrainian_language() if tesseract_ok else False
    
    # Install Python dependencies
    deps_ok = install_python_dependencies()
    
    print("\nSetup Summary:")
    print("=" * 20)
    print(f"Python: ✓")
    print(f"Tesseract: {'✓' if tesseract_ok else '✗'}")
    print(f"Ukrainian pack: {'✓' if ukrainian_ok else '✗'}")
    print(f"Dependencies: {'✓' if deps_ok else '✗'}")
    
    if tesseract_ok and ukrainian_ok and deps_ok:
        print("\n🎉 Setup completed successfully!")
        print("\nUsage:")
        print("  python3 main.py --input document.png --output results/")
        print("  python3 demo.py  # Run demo")
        
        # Optional demo run
        response = input("\nRun demo now? (y/n): ")
        if response.lower() == 'y':
            run_demo()
    else:
        print("\n⚠️  Setup incomplete. Please address the issues above.")
        if not tesseract_ok:
            print_tesseract_installation_instructions()

if __name__ == "__main__":
    main()
