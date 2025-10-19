"""
Download InsightFace models for Face Recognition
"""
import os
import sys
import urllib.request
import zipfile
from pathlib import Path
import requests
from tqdm import tqdm

# Model URLs
MODEL_URLS = {
    "buffalo_l": "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
    # Alternative models
    "buffalo_s": "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip"
}

def download_file(url, dest_path):
    """Download file with progress bar"""
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    with open(dest_path, 'wb') as file:
        with tqdm(total=total_size, unit='B', unit_scale=True, desc=dest_path.name) as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                file.write(chunk)
                pbar.update(len(chunk))

def extract_zip(zip_path, extract_to):
    """Extract zip file"""
    print(f"Extracting {zip_path.name}...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    print("Extraction complete!")

def download_models():
    """Download and extract InsightFace models"""
    # Create models directory
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    
    print("=" * 50)
    print("InsightFace Model Downloader")
    print("=" * 50)
    
    # Download buffalo_l model
    model_name = "buffalo_l"
    model_url = MODEL_URLS[model_name]
    
    model_path = models_dir / model_name
    if model_path.exists():
        print(f"Model {model_name} already exists. Skipping download.")
        return
    
    # Download zip file
    zip_path = models_dir / f"{model_name}.zip"
    
    print(f"\nDownloading {model_name} model...")
    print(f"URL: {model_url}")
    
    try:
        download_file(model_url, zip_path)
        
        # Extract model
        extract_zip(zip_path, models_dir)
        
        # Clean up zip file
        zip_path.unlink()
        
        print(f"\n✓ Model {model_name} downloaded successfully!")
        print(f"Location: {model_path}")
        
    except Exception as e:
        print(f"\n✗ Error downloading model: {e}")
        print("\nManual download instructions:")
        print(f"1. Download from: {model_url}")
        print(f"2. Extract to: {models_dir}")
        return False
    
    # Verify model files
    required_files = [
        "det_10g.onnx",  # Detection model
        "w600k_r50.onnx",  # Recognition model
        "2d106det.onnx"  # Alignment model
    ]
    
    print("\nVerifying model files...")
    for file_name in required_files:
        file_path = model_path / file_name
        if file_path.exists():
            print(f"✓ {file_name}")
        else:
            print(f"✗ {file_name} not found!")
    
    print("\nModel download complete!")
    return True

if __name__ == "__main__":
    # Install required packages if not available
    try:
        import requests
        from tqdm import tqdm
    except ImportError:
        print("Installing required packages...")
        os.system(f"{sys.executable} -m pip install requests tqdm")
        import requests
        from tqdm import tqdm
    
    success = download_models()
    
    if success:
        print("\n" + "=" * 50)
        print("Setup complete! You can now run the application.")
        print("Use: python -m uvicorn app.main:app --reload")
        print("=" * 50)
    
    input("\nPress Enter to exit...")