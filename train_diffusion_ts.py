"""
train_diffusion_ts.py – Train Diffusion‑TS on all 15 univariate datasets
"""
import os
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm

from config_univariate import config
from data_loader_univariate_fixed import load_and_reshape_aeon_datasets_robust, safe_prepare_dataset
from diffusion_ts_model import DiffusionTSModel, DiffusionTSWrapper
from evaluation_univariate import UnivariateTimeSeriesEvaluator


def train_diffusion_ts_on_dataset(dataset_name: str, datasets: dict, output_dir: str):
    """Train a single Diffusion‑TS model on one dataset."""
    print(f"\n{'='*60}\nTraining Diffusion‑TS on {dataset_name}\n{'='*60}")

    # Prepare data loaders
    dataset_info = datasets[dataset_name]
    train_loader, val_loader, _, scaler = safe_prepare_dataset(dataset_info, config)

    # Create model
    model = DiffusionTSModel(config)
    wrapper = DiffusionTSWrapper(model, config)

    # Training loop
    best_loss = float('inf')
    patience_counter = 0
    epochs = config.epochs

    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch in train_loader:
            real_data = batch['data'].to(config.device)
            loss, _ = wrapper.model(real_data)

            wrapper.optimizer.zero_grad()
            loss.backward()
            wrapper.optimizer.step()
            epoch_loss += loss.item()

        epoch_loss /= len(train_loader)
        wrapper.training_stats['losses'].append(epoch_loss)

        # Validate every 10 epochs
        if (epoch + 1) % 10 == 0:
            val_loss = 0.0
            for batch in val_loader:
                real_data = batch['data'].to(config.device)
                with torch.no_grad():
                    loss, _ = wrapper.model(real_data)
                    val_loss += loss.item()
            val_loss /= len(val_loader)

            print(f"Epoch {epoch+1:3d}/{epochs} | Train Loss: {epoch_loss:.6f} | Val Loss: {val_loss:.6f}")

            # Save best model
            if val_loss < best_loss:
                best_loss = val_loss
                patience_counter = 0
                os.makedirs(output_dir, exist_ok=True)
                torch.save(wrapper.model.state_dict(),
                           os.path.join(output_dir, f'diffusion_ts_{dataset_name}_best.pth'))
            else:
                patience_counter += 1

        # Early stopping
        if patience_counter >= config.patience:
            print(f"Early stopping after {epoch+1} epochs.")
            break

    # Final model evaluation
    evaluator = UnivariateTimeSeriesEvaluator(config)
    wrapper.model.eval()
    real_samples = []
    fake_samples = []

    with torch.no_grad():
        # collect a few real and generated samples for evaluation
        for batch in val_loader:
            real = batch['data'][:50].to(config.device)
            real_samples.append(real.cpu())
            fake = wrapper.generate_samples(real.size(0))
            fake_samples.append(fake)
            if len(real_samples) * config.batch_size >= 500:
                break

    real_tensor = torch.cat(real_samples, dim=0)
    fake_tensor = torch.cat(fake_samples, dim=0)

    metrics = evaluator.compute_all_metrics(real_tensor, fake_tensor)
    print(f"\nFinal metrics on {dataset_name}:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    return wrapper


def main():
    print("Loading datasets with robust fallback...")
    datasets = load_and_reshape_aeon_datasets_robust(config, use_synthetic_fallback=True)

    output_root = os.path.join(config.results_dir, 'diffusion_ts_models')
    os.makedirs(output_root, exist_ok=True)

    results_summary = []

    for dataset_name in config.dataset_names:
        if dataset_name not in datasets:
            print(f"Skipping {dataset_name} – not loaded.")
            continue

        train_diffusion_ts_on_dataset(dataset_name, datasets, output_root)

        # Record that the model was trained (optional)
        results_summary.append({
            'dataset': dataset_name,
            'status': 'trained',
            'model_dir': output_root
        })

    # Save a summary CSV
    pd.DataFrame(results_summary).to_csv(os.path.join(output_root, 'training_summary.csv'), index=False)
    print(f"\nAll models saved in {output_root}")


if __name__ == "__main__":
    main()