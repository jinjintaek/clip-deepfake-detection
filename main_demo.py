#!/usr/bin/env python3
"""
CLIP-based Deepfake Detection Demo System
MSc Project: Enhancing Deepfake Detection Robustness through Prompt Engineering and Vision-Language Models

Author: Jintaek Uh
University of Liverpool - COMP702
"""

import sys
import os
import argparse
import warnings
warnings.filterwarnings("ignore")

def check_dependencies():
    """Check if required packages are installed"""
    required_packages = [
        'torch', 'clip', 'PIL', 'gradio', 'matplotlib', 
        'seaborn', 'numpy', 'sklearn'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == 'clip':
                import clip
            elif package == 'PIL':
                from PIL import Image
            elif package == 'sklearn':
                import sklearn
            else:
                __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("❌ Missing required packages:")
        for pkg in missing_packages:
            print(f"   - {pkg}")
        print("\n📦 Install with:")
        print("pip install torch torchvision")
        print("pip install git+https://github.com/openai/CLIP.git")
        print("pip install gradio pillow matplotlib seaborn scikit-learn")
        return False
    
    print("✅ All dependencies satisfied!")
    return True

def main():
    """Main function to run the deepfake detection demo"""
    
    print("🕵️ CLIP-based Deepfake Detection System")
    print("=" * 50)
    print("MSc Research Project - University of Liverpool")
    print("Author: Jintaek Uh")
    print("")
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='CLIP Deepfake Detection Demo')
    parser.add_argument('--mode', choices=['web', 'test', 'batch'], default='web',
                       help='Run mode: web interface, testing, or batch processing')
    parser.add_argument('--test-dir', default='test_images',
                       help='Directory containing test images')
    parser.add_argument('--output-dir', default='results',
                       help='Directory to save results')
    parser.add_argument('--port', type=int, default=7860,
                       help='Port for web interface')
    parser.add_argument('--share', action='store_true',
                       help='Create public link for web interface')
    
    args = parser.parse_args()
    
    # Import modules after dependency check
    try:
        # Import the detector classes we created
        from deepfake_detector import CLIPDeepfakeDetector  # The first artifact
        from gradio_demo import WebDeepfakeDetector  # The second artifact  
        from test_utils import DeepfakeTestSuite, create_sample_test_images  # The third artifact
    except ImportError as e:
        print(f"❌ Failed to import modules: {e}")
        print("Make sure all code files are in the same directory")
        sys.exit(1)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    if args.mode == 'web':
        print("🌐 Starting web interface...")
        print(f"   Port: {args.port}")
        print(f"   Public link: {'Yes' if args.share else 'No'}")
        print("")
        
        detector = WebDeepfakeDetector()
        iface = detector.create_interface()
        
        iface.launch(
            share=args.share,
            server_port=args.port,
            server_name="0.0.0.0" if args.share else "127.0.0.1"
        )
    
    elif args.mode == 'test':
        print("🧪 Running test evaluation...")
        print(f"   Test directory: {args.test_dir}")
        print(f"   Results directory: {args.output_dir}")
        print("")
        
        # Initialize detector and test suite
        detector = CLIPDeepfakeDetector()
        test_suite = DeepfakeTestSuite(detector)
        
        # Check if test directory exists
        if not os.path.exists(args.test_dir):
            print(f"📁 Test directory '{args.test_dir}' not found.")
            print("Creating sample test images...")
            test_dir = create_sample_test_images()
            args.test_dir = test_dir
        
        # Load test dataset
        try:
            image_paths, true_labels = test_suite.load_test_dataset(args.test_dir)
            
            if len(image_paths) == 0:
                print("❌ No test images found!")
                print("Please add images to:")
                print(f"   {args.test_dir}/real/  (for real images)")
                print(f"   {args.test_dir}/fake/  (for fake images)")
                sys.exit(1)
            
            print(f"📊 Evaluating {len(image_paths)} images...")
            
            # Run evaluation
            results = test_suite.evaluate_detector(image_paths, true_labels)
            
            # Generate report
            report_path = os.path.join(args.output_dir, "performance_report.txt")
            report = test_suite.create_performance_report(results, report_path)
            print(report)
            
            # Create visualizations
            viz_path = os.path.join(args.output_dir, "performance_visualization.png")
            test_suite.visualize_performance(results, viz_path)
            
            # Export results
            json_path = os.path.join(args.output_dir, "test_results.json")
            test_suite.export_results(results, json_path)
            
            print(f"\n✅ Testing complete! Results saved to: {args.output_dir}")
            
        except Exception as e:
            print(f"❌ Test evaluation failed: {e}")
            sys.exit(1)
    
    elif args.mode == 'batch':
        print("📦 Running batch processing...")
        print(f"   Input directory: {args.test_dir}")
        print(f"   Output directory: {args.output_dir}")
        print("")
        
        detector = CLIPDeepfakeDetector()
        
        # Process all images in test directory
        image_files = []
        for root, dirs, files in os.walk(args.test_dir):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    image_files.append(os.path.join(root, file))
        
        if not image_files:
            print("❌ No images found for batch processing!")
            sys.exit(1)
        
        print(f"Processing {len(image_files)} images...")
        
        # Process each image with all strategies
        batch_results = []
        for i, img_path in enumerate(image_files):
            print(f"Processing {i+1}/{len(image_files)}: {os.path.basename(img_path)}")
            
            img_results = {}
            for strategy in detector.prompt_strategies.keys():
                try:
                    result = detector.detect_single_image(img_path, strategy)
                    img_results[strategy] = result
                except Exception as e:
                    print(f"   Error with {strategy}: {e}")
            
            batch_results.append({
                "image_path": img_path,
                "filename": os.path.basename(img_path),
                "results": img_results
            })
        
        # Save batch results
        import json
        batch_path = os.path.join(args.output_dir, "batch_results.json")
        with open(batch_path, 'w') as f:
            json.dump(batch_results, f, indent=2, default=str)
        
        print(f"✅ Batch processing complete! Results saved to: {batch_path}")

def create_quick_demo():
    """Create a quick demonstration with sample images"""
    print("🚀 Setting up quick demo...")
    
    # Import functions here
    from deepfake_detector import CLIPDeepfakeDetector
    from test_utils import create_sample_test_images

    # Create sample images
    test_dir = create_sample_test_images()
    
    # Initialize detector
    detector = CLIPDeepfakeDetector()
    
    # Quick test with one image from each category
    real_img = os.path.join(test_dir, "real", "real_sample_1.png")
    fake_img = os.path.join(test_dir, "fake", "fake_sample_1.png")
    
    print("\n📸 Quick Demo Results:")
    print("-" * 30)
    
    for img_path, img_type in [(real_img, "Real"), (fake_img, "Fake")]:
        print(f"\n{img_type} Image Test:")
        for strategy in ["basic", "detailed", "forensic"]:
            result = detector.detect_single_image(img_path, strategy)
            if "error" not in result:
                pred = result["prediction"]
                conf = result["confidence"]
                status = "✅" if pred.lower() == img_type.lower() else "❌"
                print(f"  {strategy:>8}: {pred} ({conf:.1%}) {status}")

if __name__ == "__main__":
    try:
        if len(sys.argv) == 1:
            # No arguments provided, run quick demo
            print("No arguments provided. Running quick demonstration...")
            print("Use --help for full options")
            print("")
            create_quick_demo()
            print("\n" + "="*50)
            print("💡 To start web interface: python main_demo.py --mode web")
            print("💡 To run full testing: python main_demo.py --mode test")
            print("💡 For help: python main_demo.py --help")
        else:
            main()
    except KeyboardInterrupt:
        print("\n\n👋 Demo interrupted by user. Goodbye!")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        print("Please check your setup and try again.")
        sys.exit(1)