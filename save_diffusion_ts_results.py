"""
Save comprehensive results for trained Diffusion-TS models across all datasets
"""

import os
import json
import time
import torch
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, List
from datetime import datetime

from config_univariate import config
from data_loader_univariate_fixed import load_and_reshape_aeon_datasets_robust, safe_prepare_dataset
from diffusion_ts_model import DiffusionTSModel, DiffusionTSWrapper
from evaluation_univariate import UnivariateTimeSeriesEvaluator


class DiffusionTSResultSaver:
    """Save comprehensive results for trained Diffusion-TS models"""
    
    def __init__(self, config):
        self.config = config
        self.evaluator = UnivariateTimeSeriesEvaluator(config)
        # FIXED: Models are in results_univariate/diffusion_ts_models
        self.models_dir = os.path.join(config.results_dir, 'diffusion_ts_models')
        self.results_dir = os.path.join(config.results_dir, 'diffusion_ts_results')
        os.makedirs(self.results_dir, exist_ok=True)
        
        print(f"Models directory: {self.models_dir}")
        print(f"Results directory: {self.results_dir}")
        
    def find_trained_models(self) -> Dict[str, List[Dict]]:
        """Find all trained Diffusion-TS models - FIXED pattern matching"""
        if not os.path.exists(self.models_dir):
            print(f"Models directory not found: {self.models_dir}")
            print("Creating directory...")
            os.makedirs(self.models_dir, exist_ok=True)
            return {}
        
        models = {}
        all_files = os.listdir(self.models_dir)
        print(f"\nFound {len(all_files)} files in {self.models_dir}")
        
        # Pattern 1: diffusion_ts_{dataset}_best.pth
        # Pattern 2: diffusion_ts_{dataset}_final.pth
        # Pattern 3: diffusion_ts_{dataset}_run0_best.pth
        # Pattern 4: diffusion_ts_{dataset}_run0_final.pth
        
        for filename in all_files:
            # Check if it's a Diffusion-TS model file
            if not filename.startswith('diffusion_ts_') or not filename.endswith('.pth'):
                continue
            
            if 'best' not in filename and 'final' not in filename:
                continue
                
            print(f"  Found candidate: {filename}")
            
            # Extract dataset name - handle different naming patterns
            # Remove prefix and suffix
            name_part = filename.replace('diffusion_ts_', '').replace('.pth', '')
            
            # Handle different patterns
            if '_best' in name_part:
                name_part = name_part.replace('_best', '')
            elif '_final' in name_part:
                name_part = name_part.replace('_final', '')
            
            # Check for run index
            if '_run' in name_part:
                parts = name_part.split('_run')
                dataset_name = parts[0]
                run_idx = parts[1] if len(parts) > 1 else '0'
            else:
                dataset_name = name_part
                run_idx = '0'
            
            # Clean dataset name (remove any remaining special characters)
            dataset_name = dataset_name.strip()
            
            if dataset_name not in models:
                models[dataset_name] = []
            
            models[dataset_name].append({
                'run_idx': int(run_idx),
                'path': os.path.join(self.models_dir, filename),
                'filename': filename,
                'type': 'best' if 'best' in filename else 'final'
            })
            print(f"    → {dataset_name} (run {run_idx}) - {models[dataset_name][-1]['type']}")
        
        return models
    
    def load_model(self, model_path: str) -> Optional[DiffusionTSWrapper]:
        """Load a trained Diffusion-TS model"""
        try:
            model = DiffusionTSModel(self.config)
            wrapper = DiffusionTSWrapper(model, self.config)
            
            checkpoint = torch.load(model_path, map_location=self.config.device, weights_only=False)
            
            if 'model_state_dict' in checkpoint:
                wrapper.model.load_state_dict(checkpoint['model_state_dict'])
            elif 'state_dict' in checkpoint:
                wrapper.model.load_state_dict(checkpoint['state_dict'])
            else:
                wrapper.model.load_state_dict(checkpoint)
            
            print(f"  ✓ Loaded model from {os.path.basename(model_path)}")
            return wrapper
        except Exception as e:
            print(f"  ✗ Failed to load model: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def generate_samples(self, model: DiffusionTSWrapper, n_samples: int = 100) -> np.ndarray:
        """Generate samples from the model"""
        model.model.eval()
        with torch.no_grad():
            samples = model.generate_samples(n_samples)
        return samples.numpy()
    
    def evaluate_model(self, model: DiffusionTSWrapper, test_loader, dataset_name: str) -> Dict[str, Any]:
        """Evaluate model and compute all metrics"""
        print(f"  Evaluating {dataset_name}...")
        
        # Collect real and generated samples
        real_samples = []
        fake_samples = []
        max_samples = min(1000, len(test_loader.dataset))
        
        model.model.eval()
        with torch.no_grad():
            for batch_idx, batch in enumerate(test_loader):
                real = batch['data'].to(self.config.device)
                real_samples.append(real.cpu())
                
                fake = model.generate_samples(real.size(0))
                fake_samples.append(fake)
                
                if len(real_samples) * self.config.batch_size >= max_samples:
                    break
        
        if not real_samples:
            print("  No real samples collected!")
            return {}
        
        real_tensor = torch.cat(real_samples, dim=0)[:max_samples]
        fake_tensor = torch.cat(fake_samples, dim=0)[:max_samples]
        
        print(f"  Real samples shape: {real_tensor.shape}")
        print(f"  Fake samples shape: {fake_tensor.shape}")
        
        # Compute metrics
        metrics = self.evaluator.compute_all_metrics(real_tensor, fake_tensor)
        
        return metrics
    
    def save_results_for_dataset(self, dataset_name: str, model_info: Dict, 
                                  datasets_info: Dict) -> Optional[Dict]:
        """Save results for a single dataset"""
        print(f"\n{'='*60}")
        print(f"Processing {dataset_name} (Run {model_info['run_idx']})")
        print(f"Model file: {model_info['filename']}")
        print(f"{'='*60}")
        
        # Prepare dataset
        if dataset_name not in datasets_info:
            print(f"  Dataset not found in loaded data")
            print(f"  Available datasets: {list(datasets_info.keys())}")
            return None
        
        try:
            _, _, test_loader, _ = safe_prepare_dataset(datasets_info[dataset_name], self.config)
        except Exception as e:
            print(f"  Failed to prepare dataset: {e}")
            return None
        
        # Load model
        model = self.load_model(model_info['path'])
        if model is None:
            return None
        
        # Load training history from checkpoint if available
        training_history = {'epoch_losses': [], 'val_metrics': []}
        try:
            checkpoint = torch.load(model_info['path'], map_location=self.config.device, weights_only=False)
            if 'training_history' in checkpoint:
                training_history = checkpoint['training_history']
            elif 'training_stats' in checkpoint:
                # Convert training_stats to expected format
                stats = checkpoint['training_stats']
                if 'losses' in stats:
                    for loss in stats['losses']:
                        training_history['epoch_losses'].append({
                            'g_loss': loss,
                            'd_loss': 0.0,
                            'total_g_loss': loss
                        })
        except Exception as e:
            print(f"  Could not load training history: {e}")
        
        # Generate samples
        print(f"  Generating samples...")
        samples = self.generate_samples(model, n_samples=100)
        
        # Evaluate model
        metrics = self.evaluate_model(model, test_loader, dataset_name)
        
        if not metrics:
            print("  No metrics computed!")
            return None
        
        # Compile results
        results = {
            "model_type": "diffusion_ts",
            "dataset": dataset_name,
            "run_idx": model_info['run_idx'],
            "checkpoint_file": model_info['filename'],
            "checkpoint_path": model_info['path'],
            "evaluation_timestamp": datetime.now().isoformat(),
            "final_metrics": metrics,
            "training_history": training_history,
            "sample_statistics": {
                "n_samples_generated": len(samples),
                "sample_shape": list(samples.shape),
                "sample_mean": float(np.mean(samples)),
                "sample_std": float(np.std(samples)),
                "sample_min": float(np.min(samples)),
                "sample_max": float(np.max(samples))
            }
        }
        
        # Save individual JSON result
        json_path = os.path.join(self.results_dir, f"diffusion_ts_{dataset_name}_run{model_info['run_idx']}_results.json")
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2, default=float)
        print(f"  ✓ Results saved to: {json_path}")
        
        # Save generated samples as numpy array
        samples_path = os.path.join(self.results_dir, f"diffusion_ts_{dataset_name}_run{model_info['run_idx']}_samples.npy")
        np.save(samples_path, samples)
        print(f"  ✓ Samples saved to: {samples_path}")
        
        return results
    
    def create_comparison_summary(self, all_results: List[Dict]):
        """Create comparison summary across all datasets"""
        if not all_results:
            print("No results to summarize")
            return
        
        print("\n" + "=" * 80)
        print("CREATING COMPARISON SUMMARY")
        print("=" * 80)
        
        # Create DataFrame with all metrics
        summary_data = []
        for result in all_results:
            row = {
                'dataset': result['dataset'],
                'run_idx': result['run_idx'],
                'checkpoint': result['checkpoint_file']
            }
            # Add all metrics
            for metric_name, metric_value in result['final_metrics'].items():
                row[f'metric_{metric_name}'] = metric_value
            
            # Add sample statistics
            row['sample_mean'] = result['sample_statistics']['sample_mean']
            row['sample_std'] = result['sample_statistics']['sample_std']
            row['sample_range'] = result['sample_statistics']['sample_max'] - result['sample_statistics']['sample_min']
            
            summary_data.append(row)
        
        summary_df = pd.DataFrame(summary_data)
        
        # Save CSV summary
        csv_path = os.path.join(self.results_dir, 'diffusion_ts_all_results.csv')
        summary_df.to_csv(csv_path, index=False)
        print(f"✓ CSV summary saved to: {csv_path}")
        
        # Create metrics summary
        metrics_summary = {}
        for metric_name in summary_df.columns:
            if metric_name.startswith('metric_'):
                clean_name = metric_name.replace('metric_', '')
                values = summary_df[metric_name].dropna().values
                if len(values) > 0:
                    metrics_summary[clean_name] = {
                        'mean': float(np.mean(values)),
                        'std': float(np.std(values)),
                        'min': float(np.min(values)),
                        'max': float(np.max(values))
                    }
        
        # Save metrics summary
        metrics_path = os.path.join(self.results_dir, 'diffusion_ts_metrics_summary.json')
        with open(metrics_path, 'w') as f:
            json.dump(metrics_summary, f, indent=2, default=float)
        print(f"✓ Metrics summary saved to: {metrics_path}")
        
        # Print summary
        print("\n" + "=" * 80)
        print("DIFFUSION-TS PERFORMANCE SUMMARY")
        print("=" * 80)
        print(f"\nTotal datasets evaluated: {len(all_results)}")
        print("\nAverage Metrics Across All Datasets:")
        for metric_name, stats in metrics_summary.items():
            print(f"  {metric_name:30s}: {stats['mean']:.4f} ± {stats['std']:.4f}")
        
        return summary_df
    
    def save_all_results(self):
        """Save results for all trained Diffusion-TS models"""
        print("\n" + "=" * 80)
        print("DIFFUSION-TS RESULTS SAVER")
        print("=" * 80)
        print(f"Looking for models in: {self.models_dir}")
        
        # Find all trained models
        models = self.find_trained_models()
        
        if not models:
            print("\n❌ No trained Diffusion-TS models found!")
            print(f"\nPlease check if models exist in: {self.models_dir}")
            print("\nOr train models first using:")
            print("  python train_diffusion_ts.py")
            return
        
        print(f"\nFound {len(models)} datasets with trained models:")
        for dataset_name, model_list in models.items():
            print(f"  - {dataset_name}: {len(model_list)} run(s)")
        
        # Load datasets
        print("\nLoading datasets...")
        datasets_info = load_and_reshape_aeon_datasets_robust(self.config, use_synthetic_fallback=True)
        
        if not datasets_info:
            print("No datasets loaded!")
            return
        
        print(f"Loaded {len(datasets_info)} datasets")
        
        # Process each dataset
        all_results = []
        
        for dataset_name, model_list in models.items():
            for model_info in model_list:
                result = self.save_results_for_dataset(dataset_name, model_info, datasets_info)
                if result:
                    all_results.append(result)
        
        # Create comparison summary
        if all_results:
            summary_df = self.create_comparison_summary(all_results)
            
            # Save master results file
            master_results = {
                "model": "diffusion_ts",
                "total_datasets": len(all_results),
                "evaluation_time": datetime.now().isoformat(),
                "config": {
                    "seq_len": self.config.seq_len,
                    "latent_dim": self.config.latent_dim,
                    "batch_size": self.config.batch_size
                },
                "results": all_results
            }
            
            master_path = os.path.join(self.results_dir, 'diffusion_ts_master_results.json')
            with open(master_path, 'w') as f:
                json.dump(master_results, f, indent=2, default=float)
            print(f"\n✓ Master results saved to: {master_path}")
        else:
            print("\n❌ No results were saved!")
        
        print("\n" + "=" * 80)
        print("RESULTS SAVING COMPLETE!")
        print("=" * 80)
        print(f"\nAll results saved in: {self.results_dir}")
        print("\nGenerated files:")
        print(f"  - diffusion_ts_*_results.json (individual dataset results)")
        print(f"  - diffusion_ts_all_results.csv (CSV summary)")
        print(f"  - diffusion_ts_metrics_summary.json (metrics summary)")
        print(f"  - diffusion_ts_master_results.json (master results file)")
        print(f"  - diffusion_ts_*_samples.npy (generated samples)")


def save_single_diffusion_ts_model(dataset_name: str, run_idx: int = 0):
    """Save results for a single specific Diffusion-TS model"""
    print("\n" + "=" * 80)
    print(f"SAVING RESULTS FOR SINGLE MODEL: diffusion_ts_{dataset_name}")
    print("=" * 80)
    
    saver = DiffusionTSResultSaver(config)
    
    # Load datasets
    datasets_info = load_and_reshape_aeon_datasets_robust(config, use_synthetic_fallback=True)
    
    if not datasets_info:
        print("No datasets loaded!")
        return
    
    # Find the specific model in the correct directory
    models_dir = os.path.join(config.results_dir, 'diffusion_ts_models')
    
    # Try different naming patterns
    possible_patterns = [
        f'diffusion_ts_{dataset_name}_best.pth',
        f'diffusion_ts_{dataset_name}_final.pth',
        f'diffusion_ts_{dataset_name}_run{run_idx}_best.pth',
        f'diffusion_ts_{dataset_name}_run{run_idx}_final.pth',
    ]
    
    model_path = None
    for pattern in possible_patterns:
        test_path = os.path.join(models_dir, pattern)
        if os.path.exists(test_path):
            model_path = test_path
            print(f"Found model: {pattern}")
            break
    
    if not model_path:
        print(f"❌ Model not found for {dataset_name}")
        print(f"Looking in: {models_dir}")
        print("Tried patterns:", possible_patterns)
        return
    
    model_info = {
        'run_idx': run_idx,
        'path': model_path,
        'filename': os.path.basename(model_path)
    }
    
    result = saver.save_results_for_dataset(dataset_name, model_info, datasets_info)
    
    if result:
        print(f"\n✓ Results saved for {dataset_name}")
        print(f"  JSON: {saver.results_dir}/diffusion_ts_{dataset_name}_run{run_idx}_results.json")
    else:
        print(f"\n❌ Failed to save results for {dataset_name}")


def list_available_models():
    """List all available Diffusion-TS models"""
    print("\n" + "=" * 80)
    print("AVAILABLE DIFFUSION-TS MODELS")
    print("=" * 80)
    
    models_dir = os.path.join(config.results_dir, 'diffusion_ts_models')
    
    if not os.path.exists(models_dir):
        print(f"No models directory found at: {models_dir}")
        return
    
    models_found = []
    for filename in os.listdir(models_dir):
        if filename.startswith('diffusion_ts_') and filename.endswith('.pth'):
            models_found.append(filename)
    
    if models_found:
        print(f"\nFound {len(models_found)} model files:")
        for model in sorted(models_found):
            # Extract dataset name
            name_part = model.replace('diffusion_ts_', '').replace('.pth', '')
            if '_best' in name_part:
                dataset = name_part.replace('_best', '')
                model_type = 'best'
            elif '_final' in name_part:
                dataset = name_part.replace('_final', '')
                model_type = 'final'
            else:
                dataset = name_part
                model_type = 'unknown'
            print(f"  - {dataset} ({model_type}): {model}")
    else:
        print("No model files found!")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Save Diffusion-TS results')
    parser.add_argument('--dataset', type=str, default='all',
                       help='Specific dataset name or "all" for all datasets')
    parser.add_argument('--run', type=int, default=0,
                       help='Run index (default: 0)')
    parser.add_argument('--list', action='store_true',
                       help='List all available models')
    
    args = parser.parse_args()
    
    if args.list:
        list_available_models()
    elif args.dataset == 'all':
        # Save results for all trained models
        saver = DiffusionTSResultSaver(config)
        saver.save_all_results()
    else:
        # Save results for specific dataset
        save_single_diffusion_ts_model(args.dataset, args.run)