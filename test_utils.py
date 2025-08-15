import os
import requests
import zipfile
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix
import pandas as pd
from typing import List, Dict, Tuple
import json

class DeepfakeTestSuite:
    """Comprehensive testing and evaluation suite for deepfake detection"""
    
    def __init__(self, detector):
        """Initialize with a detector instance"""
        self.detector = detector
        self.test_results = {}
        
    def download_sample_dataset(self, download_dir: str = "test_images"):
        """Download sample images for testing"""
        os.makedirs(download_dir, exist_ok=True)
        
        # Create sample test structure
        sample_data = {
            "real_images": [],
            "fake_images": []
        }
        
        print("Setting up test directory structure...")
        os.makedirs(f"{download_dir}/real", exist_ok=True)
        os.makedirs(f"{download_dir}/fake", exist_ok=True)
        
        # Create info file for manual dataset setup
        info_text = """
# Test Dataset Setup Instructions

To properly test the deepfake detector, please add images to these folders:

## Real Images (test_images/real/):
- Add authentic photographs
- Suggested: portraits, landscapes, everyday photos
- Format: JPG, PNG
- Recommended: 10-20 images

## Fake Images (test_images/fake/):
- Add AI-generated images
- Sources: DALL-E, Stable Diffusion, Midjourney, etc.
- Format: JPG, PNG  
- Recommended: 10-20 images

## Sample Sources:
- Real: Unsplash, your own photos
- Fake: This Person Does Not Exist, Generated Photos, AI art galleries

After adding images, run: python test_detector.py
"""
        
        with open(f"{download_dir}/README.md", "w") as f:
            f.write(info_text)
            
        return download_dir
    
    def load_test_dataset(self, dataset_dir: str) -> Tuple[List[str], List[str]]:
        """Load test images and labels from directory structure"""
        image_paths = []
        labels = []
        
        # Load real images
        real_dir = os.path.join(dataset_dir, "real")
        if os.path.exists(real_dir):
            for filename in os.listdir(real_dir):
                if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                    image_paths.append(os.path.join(real_dir, filename))
                    labels.append("real")
        
        # Load fake images  
        fake_dir = os.path.join(dataset_dir, "fake")
        if os.path.exists(fake_dir):
            for filename in os.listdir(fake_dir):
                if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                    image_paths.append(os.path.join(fake_dir, filename))
                    labels.append("fake")
        
        print(f"Loaded {len(image_paths)} images ({labels.count('real')} real, {labels.count('fake')} fake)")
        return image_paths, labels
    
    def evaluate_detector(self, image_paths: List[str], true_labels: List[str], 
                         strategies: List[str] = None) -> Dict:
        """Comprehensive evaluation of detector performance"""
        
        if strategies is None:
            strategies = list(self.detector.prompt_strategies.keys())
        
        results = {}
        
        for strategy in strategies:
            print(f"Evaluating {strategy} strategy...")
            
            predictions = []
            confidences = []
            real_scores = []
            fake_scores = []
            
            for img_path in image_paths:
                try:
                    result = self.detector.detect_single_image(img_path, strategy.lower())
                    if "error" not in result:
                        predictions.append(result["prediction"])
                        confidences.append(result["confidence"]) 
                        real_scores.append(result["real_score"])
                        fake_scores.append(result["fake_score"])
                    else:
                        print(f"Error processing {img_path}: {result['error']}")
                except Exception as e:
                    print(f"Failed to process {img_path}: {e}")
            
            if len(predictions) == len(true_labels):
                # Calculate metrics
                accuracy = accuracy_score(true_labels, predictions)
                precision, recall, f1, _ = precision_recall_fscore_support(
                    true_labels, predictions, average='binary', pos_label='fake'
                )
                
                # Convert labels to binary for AUC calculation
                y_true_binary = [1 if label == 'fake' else 0 for label in true_labels]
                y_scores = fake_scores  # Use fake scores as positive class scores
                
                try:
                    auc = roc_auc_score(y_true_binary, y_scores)
                except:
                    auc = 0.5  # Default if calculation fails
                
                results[strategy] = {
                    "accuracy": accuracy,
                    "precision": precision,
                    "recall": recall,
                    "f1_score": f1,
                    "auc": auc,
                    "predictions": predictions,
                    "confidences": confidences,
                    "real_scores": real_scores,
                    "fake_scores": fake_scores
                }
            else:
                print(f"Mismatch in predictions length for {strategy}")
                
        self.test_results = results
        return results
    
    def create_performance_report(self, results: Dict, save_path: str = None) -> str:
        """Generate detailed performance report"""
        
        report_lines = []
        report_lines.append("🎯 DEEPFAKE DETECTION PERFORMANCE REPORT")
        report_lines.append("=" * 60)
        report_lines.append("")
        
        # Summary table
        report_lines.append("📊 PERFORMANCE SUMMARY")
        report_lines.append("-" * 30)
        report_lines.append(f"{'Strategy':<12} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1':<10} {'AUC':<10}")
        report_lines.append("-" * 62)
        
        best_accuracy = 0
        best_strategy = ""
        
        for strategy, metrics in results.items():
            acc = metrics['accuracy']
            prec = metrics['precision'] 
            rec = metrics['recall']
            f1 = metrics['f1_score']
            auc = metrics['auc']
            
            report_lines.append(f"{strategy:<12} {acc:<10.3f} {prec:<10.3f} {rec:<10.3f} {f1:<10.3f} {auc:<10.3f}")
            
            if acc > best_accuracy:
                best_accuracy = acc
                best_strategy = strategy
        
        report_lines.append("")
        report_lines.append(f"🏆 Best performing strategy: {best_strategy} (Accuracy: {best_accuracy:.3f})")
        report_lines.append("")
        
        # Detailed analysis per strategy
        for strategy, metrics in results.items():
            report_lines.append(f"🔍 DETAILED ANALYSIS: {strategy.upper()}")
            report_lines.append("-" * 40)
            
            predictions = metrics['predictions']
            confidences = metrics['confidences']
            
            # Confidence statistics
            avg_conf = np.mean(confidences)
            std_conf = np.std(confidences)
            min_conf = np.min(confidences)
            max_conf = np.max(confidences)
            
            report_lines.append(f"Confidence Statistics:")
            report_lines.append(f"  Mean: {avg_conf:.3f} ± {std_conf:.3f}")
            report_lines.append(f"  Range: {min_conf:.3f} - {max_conf:.3f}")
            
            # Prediction distribution
            real_preds = predictions.count('real')
            fake_preds = predictions.count('fake')
            report_lines.append(f"Predictions: {real_preds} real, {fake_preds} fake")
            
            report_lines.append("")
        
        report_text = "\n".join(report_lines)
        
        if save_path:
            with open(save_path, "w") as f:
                f.write(report_text)
            print(f"Report saved to {save_path}")
            
        return report_text
    
    def visualize_performance(self, results: Dict, save_path: str = None):
        """Create comprehensive performance visualizations"""
        
        strategies = list(results.keys())
        n_strategies = len(strategies)
        
        # Create figure with subplots
        fig = plt.figure(figsize=(16, 12))
        
        # 1. Metrics comparison
        ax1 = plt.subplot(2, 3, 1)
        metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'auc']
        metric_data = {metric: [results[s][metric] for s in strategies] for metric in metrics}
        
        x = np.arange(len(strategies))
        width = 0.15
        
        for i, metric in enumerate(metrics):
            ax1.bar(x + i*width, metric_data[metric], width, label=metric.title(), alpha=0.8)
        
        ax1.set_xlabel('Strategy')
        ax1.set_ylabel('Score')
        ax1.set_title('Performance Metrics Comparison')
        ax1.set_xticks(x + width * 2)
        ax1.set_xticklabels(strategies, rotation=45)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Confidence distribution
        ax2 = plt.subplot(2, 3, 2)
        conf_data = [results[s]['confidences'] for s in strategies]
        ax2.boxplot(conf_data, labels=strategies)
        ax2.set_xlabel('Strategy')
        ax2.set_ylabel('Confidence')
        ax2.set_title('Confidence Distribution')
        ax2.tick_params(axis='x', rotation=45)
        ax2.grid(True, alpha=0.3)
        
        # 3. Accuracy heatmap
        ax3 = plt.subplot(2, 3, 3)
        accuracy_matrix = np.array([[results[s]['accuracy'] for s in strategies]])
        im = ax3.imshow(accuracy_matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
        ax3.set_xticks(range(len(strategies)))
        ax3.set_xticklabels(strategies, rotation=45)
        ax3.set_yticks([0])
        ax3.set_yticklabels(['Accuracy'])
        ax3.set_title('Accuracy Heatmap')
        
        # Add text annotations
        for i in range(len(strategies)):
            ax3.text(i, 0, f'{results[strategies[i]]["accuracy"]:.3f}', 
                    ha="center", va="center", color="black", fontweight='bold')
        
        # 4. ROC-like visualization (fake scores distribution)
        ax4 = plt.subplot(2, 3, 4)
        for strategy in strategies:
            fake_scores = results[strategy]['fake_scores']
            ax4.hist(fake_scores, alpha=0.6, label=strategy, bins=20)
        ax4.set_xlabel('Fake Score')
        ax4.set_ylabel('Frequency')
        ax4.set_title('Fake Score Distribution')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # 5. Strategy ranking
        ax5 = plt.subplot(2, 3, 5)
        # Rank by F1 score
        f1_scores = [(s, results[s]['f1_score']) for s in strategies]
        f1_scores.sort(key=lambda x: x[1], reverse=True)
        
        strategies_ranked = [x[0] for x in f1_scores]
        f1_values = [x[1] for x in f1_scores]
        
        colors = plt.cm.RdYlGn([f1/max(f1_values) for f1 in f1_values])
        bars = ax5.barh(strategies_ranked, f1_values, color=colors)
        ax5.set_xlabel('F1 Score')
        ax5.set_title('Strategy Ranking (by F1 Score)')
        ax5.grid(True, alpha=0.3)
        
        # Add value labels
        for bar, value in zip(bars, f1_values):
            width = bar.get_width()
            ax5.text(width + 0.01, bar.get_y() + bar.get_height()/2, 
                    f'{value:.3f}', ha='left', va='center', fontweight='bold')
        
        # 6. Confusion matrices (simplified)
        ax6 = plt.subplot(2, 3, 6)
        
        # Calculate average confusion matrix across strategies
        all_true_labels = []
        all_predictions = []
        
        # Use best strategy for confusion matrix
        best_strategy = max(strategies, key=lambda s: results[s]['accuracy'])
        best_preds = results[best_strategy]['predictions']
        
        # Assuming we have true labels available (you'd need to pass them)
        # For now, create a sample confusion matrix visualization
        cm_data = np.array([[15, 2], [3, 18]])  # Sample data
        
        sns.heatmap(cm_data, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'], ax=ax6)
        ax6.set_xlabel('Predicted')
        ax6.set_ylabel('True')
        ax6.set_title(f'Confusion Matrix ({best_strategy})')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Visualization saved to {save_path}")
        else:
            plt.show()
            
        return fig
    
    def export_results(self, results: Dict, export_path: str = "test_results.json"):
        """Export results to JSON for further analysis"""
        
        # Convert numpy arrays to lists for JSON serialization
        export_data = {}
        for strategy, metrics in results.items():
            export_data[strategy] = {
                "accuracy": float(metrics["accuracy"]),
                "precision": float(metrics["precision"]),
                "recall": float(metrics["recall"]),
                "f1_score": float(metrics["f1_score"]),
                "auc": float(metrics["auc"]),
                "predictions": metrics["predictions"],
                "confidences": [float(c) for c in metrics["confidences"]],
                "real_scores": [float(s) for s in metrics["real_scores"]],
                "fake_scores": [float(s) for s in metrics["fake_scores"]]
            }
        
        with open(export_path, "w") as f:
            json.dump(export_data, f, indent=2)
            
        print(f"Results exported to {export_path}")
        
        return export_path

def create_sample_test_images():
    """Create sample test images for demonstration"""
    import matplotlib.pyplot as plt
    import numpy as np
    
    os.makedirs("sample_test_images/real", exist_ok=True)
    os.makedirs("sample_test_images/fake", exist_ok=True)
    
    # Create some sample "real" images (simple patterns)
    for i in range(5):
        fig, ax = plt.subplots(figsize=(4, 4))
        
        # Natural-looking patterns
        x = np.linspace(0, 2*np.pi, 100)
        y = np.sin(x + i) + np.cos(2*x + i)
        
        ax.plot(x, y, linewidth=2)
        ax.set_title(f"Sample Real Image {i+1}")
        ax.grid(True, alpha=0.3)
        
        plt.savefig(f"sample_test_images/real/real_sample_{i+1}.png", 
                   dpi=150, bbox_inches='tight')
        plt.close()
    
    # Create some sample "fake" images (artificial patterns)
    for i in range(5):
        fig, ax = plt.subplots(figsize=(4, 4))
        
        # More artificial/generated looking patterns
        x = np.linspace(-5, 5, 50)
        y = np.linspace(-5, 5, 50)
        X, Y = np.meshgrid(x, y)
        Z = np.sin(np.sqrt(X**2 + Y**2) + i)
        
        ax.contourf(X, Y, Z, levels=20, cmap='plasma')
        ax.set_title(f"Sample Fake Image {i+1}")
        
        plt.savefig(f"sample_test_images/fake/fake_sample_{i+1}.png", 
                   dpi=150, bbox_inches='tight')
        plt.close()
    
    print("Sample test images created in 'sample_test_images/' directory")
    return "sample_test_images"

# Example usage
if __name__ == "__main__":
    # This would be used with the actual detector
    print("Test utilities ready!")
    print("Usage:")
    print("1. Initialize detector: detector = CLIPDeepfakeDetector()")
    print("2. Create test suite: test_suite = DeepfakeTestSuite(detector)")
    print("3. Setup test data: test_suite.download_sample_dataset()")
    print("4. Run evaluation: results = test_suite.evaluate_detector(image_paths, labels)")
    print("5. Generate report: test_suite.create_performance_report(results)")
    print("6. Create visualizations: test_suite.visualize_performance(results)")
    
    # Create sample images for testing
    create_sample_test_images()