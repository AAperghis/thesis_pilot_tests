"""Training script for Latent Stochastic Differential Equation (SDE) models.

This module provides training routines for latent SDEs applied to dynamic positioning
(DP) vessel behavior forecasting. The implementation uses variational inference with
adjoint methods for efficient gradient computation through stochastic differential equations.

Most of the code is based on latent_sde_lorentz.py:
https://github.com/google-research/torchsde/blob/master/examples/latent_sde_lorenz.py

Based on approach from:
    Li, X., Wong, T.-K. L., Chen, R. T. Q., & Duvenaud, D. (2020).
    Scalable Gradients for Stochastic Differential Equations.
    Proceedings of the 23rd International Conference on Artificial Intelligence and Statistics, 108.
    https://doi.org/10.48550/arXiv.2001.01328

Typical usage:
    python src/latentSDE/train_latentSDE.py
"""

import datetime
import logging
import os
import tempfile
from pathlib import Path
from typing import Optional

import mlflow
import mlflow.pytorch
import numpy as np
import torch
import tqdm
from torch import Tensor
from torch import optim
from torch.utils.data import DataLoader

import torchsde

from src.data_handling import find_parquet_files
from src.dataloader import ParquetDataset, prep_batch
from src.latentSDE.model_latentSDE import LatentSDE
from src.latentSDE.utils import LinearScheduler

logger = logging.getLogger(__name__)

def train(
    batch_size: int = 50,
    latent_size: int = 4,
    context_size: int = 64,
    hidden_size: int = 128,
    lr_init: float = 5e-3,
    lr_gamma: float = 0.997,
    num_epochs: int = 5000,
    kl_anneal_iters: int = 1000,
    pause_every: int = 1,
    noise_std: float = 0.1,
    method: str = "euler",
) -> None:
    """Train a Latent SDE model on dynamic positioning vessel data.

    Trains a latent stochastic differential equation model using variational inference.
    The model learns to encode time series observations into a latent representation and
    decode latent trajectories back to observation space. Training uses ELBO optimization
    with KL annealing and gradient clipping for stability.

    All training metrics and model checkpoints are logged to MLflow for experiment tracking.

    Args:
        batch_size: Number of trajectories per training batch.
        latent_size: Dimensionality of the latent state space.
        context_size: Dimensionality of the context representation from the encoder.
        hidden_size: Number of hidden units in drift/diffusion networks.
        lr_init: Initial learning rate for Adam optimizer.
        lr_gamma: Exponential decay factor for learning rate scheduling.
        num_epochs: Total number of training epochs.
        kl_anneal_iters: Number of iterations to linearly anneal KL weight from 0 to 1.
        pause_every: Frequency (in epochs) to save model checkpoints.
        noise_std: Standard deviation of observation noise (currently unused).
        method: SDE integration method, e.g., 'euler', 'milstein', 'srk'.

    Raises:
        Exception: If training fails due to numerical instability or data issues.

    Note:
        The function loads data from 'data/3dof' directory and expects parquet files
        with metadata matching end_time=10800, timestep=0.05, and seed<1.
    """

    files = find_parquet_files(Path(r"data/3dof"),
                               lambda m: m["end_time"] == 10800 and m["timestep"] == 0.05 and m["seed"] < 1)
    
    sample_length = 5000
    feats = [
        'pos_eta_x',
        'pos_eta_y',
        'pos_eta_mz',
        'pos_nu_x',
        'pos_nu_y',
        'pos_nu_mz',
        'rpm_bow_fore',
        'rpm_bow_aft',
        'rpm_stern_fore',
        'rpm_stern_aft',
        'rpm_fixed_ps',
        'rpm_fixed_sb',
    ]

    dataset = ParquetDataset(files, 
                             columns=feats,
                             sample_length=sample_length,
                             standardise=True)

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, pin_memory=True, num_workers=0)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Running on {device}")

    latent_sde = LatentSDE(
        data_size=12,
        latent_size=latent_size,
        context_size=context_size,
        hidden_size=hidden_size,
        ).to(device)
    
    # Initialize posterior drift (f_net) from prior drift (h_net) with zero context influence
    # This encourages the model to start with a strong prior and gradually learn from data
    with torch.no_grad():
        # Copy latent weights from h_net, zero out context weights
        latent_sde.f_net[0].weight[:, :latent_size] = latent_sde.h_net[0].weight.clone()
        latent_sde.f_net[0].weight[:, latent_size:] = 0.0
        latent_sde.f_net[0].bias[:] = latent_sde.h_net[0].bias.clone()
        
        # Copy subsequent layers from h_net
        for layer_idx in [2, 4]:
            latent_sde.f_net[layer_idx].weight[:] = latent_sde.h_net[layer_idx].weight.clone()
            latent_sde.f_net[layer_idx].bias[:] = latent_sde.h_net[layer_idx].bias.clone()

    # Initialize observation noise to moderate level (log_sigma=0 -> sigma=1)
    with torch.no_grad():
        latent_sde.log_sigma.fill_(0.0)

    optimizer = optim.Adam(params=latent_sde.parameters(), lr=lr_init)  
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer=optimizer, gamma=lr_gamma)
    kl_scheduler = LinearScheduler(iters=kl_anneal_iters)

    dt = 0.05

    mlflow.set_experiment("latentSDE")

    with mlflow.start_run(run_name=f"latentsde_bs{batch_size}_lr{lr_init}"):
        mlflow.log_params({
            "model_type": "LatentSDE",
            "batch_size": batch_size,
            "latent_size": latent_size,
            "context_size": context_size,
            "hidden_size": hidden_size,
            "lr_init": lr_init,
            "lr_gamma": lr_gamma,
            "num_epochs": num_epochs,
            "kl_anneal_iters": kl_anneal_iters,
            "noise_std": noise_std,
            "method": method,
            "sample_length": sample_length,
            "dt": dt,
            "n_files": len(files),
        })

        global_step = 0

        try:
            for epoch in tqdm.trange(0, num_epochs):
                epoch_losses = []
                for i, batch in enumerate(dataloader):
                    ts, xs = prep_batch(batch, device)
                    # Skip batches with inconsistent size (can occur at dataset boundaries)
                    if xs.shape != (sample_length, batch_size, len(feats)):
                        logger.warning("Skipping batch - Inconsistent size")
                        continue

                    # Create Brownian motion for SDE integration (extra dimension for adjoint)
                    bm = torchsde.BrownianInterval(t0=ts[0], t1=ts[-1], size=(batch_size, latent_size + 1), dt=dt, device=device)
                    latent_sde.zero_grad()

                    # Forward pass: returns log-likelihood and KL divergence
                    log_pxs, log_ratio = latent_sde(xs, ts, method=method, dt=dt, bm=bm)
                    # ELBO loss: maximize likelihood, minimize KL (with annealing)
                    loss = -log_pxs + log_ratio * kl_scheduler.val

                    mlflow.log_metric("batch_loss", loss.item(), step=global_step)
                    epoch_losses.append(loss.item())
                    global_step += 1

                    if not torch.isfinite(loss):
                        logger.warning(f"Non-finite loss at epoch {epoch}, batch {i}. Skipping update.")
                        optimizer.zero_grad()
                        continue

                    loss.backward()
                    # Clip gradients to prevent explosion during SDE adjoint backprop
                    torch.nn.utils.clip_grad_norm_(latent_sde.parameters(), max_norm=1.0)
                    optimizer.step()

                # Update learning rate and KL annealing weight
                scheduler.step()
                kl_scheduler.step()

                mean_train_loss = np.mean(epoch_losses) if epoch_losses else float('nan')
                lr_now = optimizer.param_groups[0]['lr']

                mlflow.log_metrics({
                    "epoch_train_loss": mean_train_loss,
                    "learning_rate": lr_now,
                    "kl_weight": kl_scheduler.val,
                }, step=epoch)

                logger.info(f"Epoch {epoch:06d} | lr: {lr_now:.5f} | mean_loss: {mean_train_loss:.4f}")
                
                # Save checkpoint for model recovery and evaluation
                if epoch % pause_every == 0:
                    with tempfile.TemporaryDirectory() as tmpdir:
                        path = os.path.join(tmpdir, f"checkpoint_epoch_{epoch}.pth")
                        torch.save({
                            "epoch": epoch,
                            "model_state_dict": latent_sde.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "scheduler_state_dict": scheduler.state_dict(),
                        }, path)
                        mlflow.log_artifact(path, artifact_path="checkpoints")
                
        except Exception as e:
            logger.error(f"Training failed: {e}")
            raise

def test_sample(
    batch_size: int = 50,
    latent_size: int = 4,
    context_size: int = 64,
    hidden_size: int = 128,
    ts: Optional[Tensor] = None,
    bm: Optional[torchsde.BaseBrownian] = None,
) -> Tensor:
    """Generate sample trajectories from an untrained Latent SDE model.

    Creates a fresh model instance with random initialization and samples trajectories
    from the prior distribution. Useful for testing model architecture and integration
    stability before training.

    Args:
        batch_size: Number of trajectories to sample in parallel.
        latent_size: Dimensionality of the latent state space.
        context_size: Dimensionality of the context representation.
        hidden_size: Number of hidden units in drift/diffusion networks.
        ts: Time points at which to evaluate trajectories. If None, uses default
            range [0, 10800] with 0.02s timestep.
        bm: Brownian motion object for SDE integration. If None, creates a new
            BrownianInterval with default parameters.

    Returns:
        Sampled trajectories tensor of shape (len(ts), batch_size, data_size).

    Note:
        This function creates a new model on each call and does not load any
        trained weights. It's intended for architecture testing only.
    """
    logger = logging.getLogger("train")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Running on {device}")

    latent_sde = LatentSDE(
        data_size=12,
        latent_size=latent_size,
        context_size=context_size,
        hidden_size=hidden_size,
        ).to(device)
    
    # Use default time grid if not provided (3 hours at 50 Hz)
    if ts is None:
        ts = np.arange(0, 10800, 0.02)
        ts = torch.from_numpy(ts).to(device)
    
    # Create Brownian motion for stochastic integration
    if bm is None:
        bm = torchsde.BrownianInterval(0, 10800, size=(batch_size, latent_size), dt=0.02, device=device)

    logger.info(f"Starting sampling - {datetime.datetime.now().strftime('%d/%m/%Y, %H:%M:%S')}")
    sample = latent_sde.sample(batch_size=batch_size, ts=ts, bm=bm)
    logger.info(f"Finished sampling - {datetime.datetime.now().strftime('%d/%m/%Y, %H:%M:%S')}")
    return sample

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    try:
        train(batch_size=25)
    except KeyboardInterrupt:
        logger.warning(f"Run interrupted {datetime.datetime.now().strftime('%d/%m/%Y, %H:%M:%S')}")