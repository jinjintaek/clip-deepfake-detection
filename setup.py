#!/usr/bin/env python3
"""
Setup script for CLIP-based Deepfake Detection System
Automatically installs dependencies and sets up the environment
"""

import subprocess
import sys
import os
import platform

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"📦 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, 
                              capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed:")
        print(f"   Command: {command}")
        print(f"   Error: {e.stderr}")
        return False

def check_python_version():
    """Check if Python version is compatible"""
    python_version = sys.version_info
    print(f"🐍 Python version: {python_version.major}.{python_version.minor}.{python_version.micro}")
    
    if python_version.major < 3 or (python_version.major == 3 and python_version.minor < 8):
        print("❌ Python 3.8 or higher is required!")
        return False
    
    print("✅ Python version is compatible")
    return True

def detect_system():
    """Detect system information"""
    system = platform.system()
    architecture = platform.machine()
    
    print(f"💻 System: {system} ({architecture})")
    
    # Check for CUDA availability
    try:
        import torch
        cuda_available = torch.cuda.is_available()
        if cuda_available:
            print(f"🔥 CUDA detected: {torch.cuda.get_device_name(0)}")
        else:
            print("💡 CUDA not available - will use CPU")
    except ImportError:
        print("⚠️  PyTorch not installed yet")
    
    return system, architecture

def install_pytorch():
    """Install PyTorch based on system"""
    system, arch = detect_system()
    
    # Default PyTorch installation command
    if system == "Darwin":  # macOS
        if "arm64" in arch.lower():  # Apple Silicon
            pytorch_cmd = "pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu"
        else:  # Intel Mac
            pytorch_cmd = "pip install torch torchvision"
    elif system == "Windows":
        # Check for CUDA on Windows
        pytorch_cmd = "pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118"
    else:  # Linux
        pytorch_cmd = "pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118"
    
    return run_command(pytorch_cmd, "Installing PyTorch")

def install_clip():
    """Install OpenAI CLIP"""
    clip_cmd = "pip install git+https://github.com/openai/CLIP.git"
    return run_command(clip_cmd, "Installing OpenAI CLIP")

def install_other_dependencies():
    """Install other required packages"""
    packages = [
        "gradio>=4.0.0",
        "pillow>=9.0.0",
        "matplotlib>=3.5.0",
        "seaborn>=0.11.0",
        "scikit-learn>=1.0.0",
        "numpy>=1.21.0",
        "pandas>=1.3.0"
    ]
    
    for package in packages:
        cmd = f"pip install {package}"
        if not run_command(cmd, f"Installing {package.split('>=')[0]}"):
            return False
    return True

def create_project_structure():
    """Create necessary directories and files"""
    print("📁 Creating project structure...")
    
    directories = [
        "test_images/real",
        "test_images/fake", 
        "results",
        "sample_images"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"   Created: {directory}/")
    
    # Create a README file
    readme_content = """# CLIP-based Deepfake Detection System

## Quick Start

1. **Web Interface**: 
   ```bash
   python main_demo.py --mode web
   ```

2. **Run Tests**:
   ```bash
   python main_demo.py --mode test
   ```

3. **Batch Processing**:
   ```bash
   python main_demo.py --mode batch --test-dir your_images/
   ```

## Adding Test Images

Place your test images in:
- `test_images/real/` - for authentic photos
- `test_images/fake/` - for AI-generated images

## Project Structure

- `deepfake_detector.py` - Core detection logic
- `gradio_demo.py` - Web interface
- `test_utils.py` - Testing and evaluation tools
- `main_demo.py` - Main execution script
- `setup.py` - This setup script

## Requirements

- Python 3.8+
- PyTorch
- OpenAI CLIP
- Gradio
- Other dependencies (automatically installed)

## Research Context

This is part of an MSc project on "Enhancing Deepfake Detection Robustness through Prompt Engineering and Vision-Language Models" at the University of Liverpool.

Author: Jintaek Uh
Supervisor: Guangliang Cheng
"""
    
    with open("README.md", "w") as f:
        f.write(readme_content)
    
    print("✅ Project structure created")
    return True

def verify_installation():
    """Verify that all components are working"""
    print("🔍 Verifying installation...")
    
    try:
        # Test PyTorch
        import torch
        print(f"   ✅ PyTorch {torch.__version__}")
        
        # Test CLIP
        import clip
        print("   ✅ OpenAI CLIP")
        
        # Test other packages
        import gradio as gr
        print(f"   ✅ Gradio {gr.__version__}")
        
        from PIL import Image
        print("   ✅ Pillow (PIL)")
        
        import matplotlib
        print(f"   ✅ Matplotlib {matplotlib.__version__}")
        
        import sklearn
        print(f"   ✅ Scikit-learn {sklearn.__version__}")
        
        # Test CLIP model loading
        print("   🔄 Testing CLIP model loading...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, preprocess = clip.load("ViT-B/32", device=device)
        print(f"   ✅ CLIP model loaded successfully on {device}")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Verification failed: {e}")
        return False

def download_sample_images():
    """Create sample images for testing"""
    print("🖼️  Creating sample test images...")
    
    try:
        import matplotlib.pyplot as plt
        import numpy as np
        
        # Create sample real images
        for i in range(3):
            fig, ax = plt.subplots(figsize=(4, 4))
            
            # Create natural-looking patterns
            x = np.linspace(0, 4*np.pi, 200)
            y1 = np.sin(x + i) + 0.5 * np.sin(3*x + i)
            y2 = np.cos(x + i) + 0.3 * np.cos(5*x + i)
            
            ax.plot(x, y1, linewidth=2, label='Signal 1')
            ax.plot(x, y2, linewidth=2, label='Signal 2')
            ax.set_title(f"Real Sample {i+1}")
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            plt.savefig(f"test_images/real/real_sample_{i+1}.png", 
                       dpi=150, bbox_inches='tight')
            plt.close()
        
        # Create sample fake images
        for i in range(3):
            fig, ax = plt.subplots(figsize=(4, 4))
            
            # Create artificial-looking patterns
            x = np.linspace(-2, 2, 50)
            y = np.linspace(-2, 2, 50)
            X, Y = np.meshgrid(x, y)
            Z = np.sin(np.sqrt(X**2 + Y**2) * (i+1)) * np.exp(-0.1 * (X**2 + Y**2))
            
            contour = ax.contourf(X, Y, Z, levels=15, cmap='plasma')
            ax.set_title(f"Fake Sample {i+1}")
            plt.colorbar(contour)
            
            plt.savefig(f"test_images/fake/fake_sample_{i+1}.png", 
                       dpi=150, bbox_inches='tight')
            plt.close()
        
        print("   ✅ Sample images created")
        return True
        
    except Exception as e:
        print(f"   ❌ Failed to create sample images: {e}")
        return False

def main():
    """Main setup function"""
    print("🚀 CLIP Deepfake Detection System Setup")
    print("=" * 50)
    print("University of Liverpool - MSc Project")
    print("Author: Jintaek Uh")
    print("")
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Detect system
    detect_system()
    print("")
    
    # Install components
    print("📦 Installing dependencies...")
    print("-" * 30)
    
    steps = [
        (install_pytorch, "PyTorch installation"),
        (install_clip, "CLIP installation"),
        (install_other_dependencies, "Other dependencies"),
        (create_project_structure, "Project structure"),
        (download_sample_images, "Sample images"),
        (verify_installation, "Installation verification")
    ]
    
    for step_func, step_name in steps:
        if not step_func():
            print(f"❌ Setup failed at: {step_name}")
            print("Please check the error messages and try again.")
            sys.exit(1)
        print("")
    
    print("🎉 Setup completed successfully!")
    print("")
    print("Next steps:")
    print("1. Start web interface: python main_demo.py --mode web")
    print("2. Run quick demo: python main_demo.py")
    print("3. Run tests: python main_demo.py --mode test")
    print("")
    print("For more options: python main_demo.py --help")

def quick_install():
    """Quick installation for systems with pip"""
    print("⚡ Quick installation mode")
    
    packages = [
        "torch torchvision",
        "git+https://github.com/openai/CLIP.git",
        "gradio pillow matplotlib seaborn scikit-learn numpy pandas"
    ]
    
    for package in packages:
        cmd = f"pip install {package}"
        if not run_command(cmd, f"Installing {package}"):
            return False
    
    create_project_structure()
    download_sample_images()
    return verify_installation()

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Setup CLIP Deepfake Detection System')
    parser.add_argument('--quick', action='store_true',
                       help='Quick installation mode')
    parser.add_argument('--verify-only', action='store_true',
                       help='Only verify existing installation')
    
    args = parser.parse_args()
    
    try:
        if args.verify_only:
            print("🔍 Verification mode")
            if verify_installation():
                print("✅ All components are working correctly!")
            else:
                print("❌ Some components are not working properly")
                sys.exit(1)
        elif args.quick:
            if quick_install():
                print("✅ Quick installation completed!")
            else:
                print("❌ Quick installation failed")
                sys.exit(1)
        else:
            main()
            
    except KeyboardInterrupt:
        print("\n\n👋 Setup interrupted by user.")
    except Exception as e:
        print(f"\n❌ Setup failed with error: {e}")
        sys.exit(1)