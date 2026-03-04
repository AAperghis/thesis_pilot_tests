# Efficient Probabilistic Forecasting of Dynamic Positioning Behaviour

This project complements the MSc thesis literature review on *"Efficient probabilistic forecasting of dynamic positioning behaviour"*. It provides the pilot test implementations of machine learning models for probabilistic forecasting, including Deep Operator Networks (DeepONet) and Latent Stochastic Differential Equations (Latent SDE).

## Project Overview

The codebase implements and compares different neural network architectures for forecasting dynamic systems subject to stochastic loading. The models are trained using PyTorch and integrated with MLflow for experiment tracking and visualization.

### Key Components

- **Data Generation**: `mainLoop.py` generates synthetic training data
- **Models**:
  - **DeepONet** (`src/deepOnet/`): Deep Operator Networks for fast inference
  - **Latent SDE** (`src/latentSDE/`): Latent Stochastic Differential Equation models for probabilistic forecasting
  - **Guidance Control** (`src/model/`): Control and dynamics simulation modules

## Installation

This project uses [uv](https://docs.astral.sh/uv/) for Python dependency management.

1. **Clone/navigate to the repository**:
   ```bash
   cd thesis_pilot_tests
   ```

2. **Install dependencies**:
   ```bash
   uv sync
   ```

## Workflow

Follow these steps to run the project:

### 1. Generate Training Data
Run the main loop to generate training data:
```bash
uv run python main.py
```
or directly:
```bash
python src/mainLoop.py
```

This will create the dataset used for model training.

### 2. Train Models

Train the DeepONet model:
```bash
uv run python src/deepOnet/train_deepOnet.py
```

Train the Latent SDE model:
```bash
uv run python src/latentSDE/train_latentSDE.py
```

### 3. View Results with MLflow

To view training metrics, model parameters, and experiment results in the MLflow UI:
```bash
uv run mlflow ui
```

Then open your browser to `http://localhost:5000` to explore the experiment tracking dashboard.

## Project Structure

```
.
├── main.py                          # Entry point
├── pyproject.toml                   # Project dependencies (uv)
├── README.md                        # This file
├── src/
│   ├── data_handling.py             # Data processing utilities
│   ├── dataloader.py                # PyTorch data loaders
│   ├── mainLoop.py                  # Training data generation
│   ├── utils.py                     # General utilities
│   ├── deepOnet/
│   │   ├── model_deepOnet.py        # DeepONet architecture
│   │   ├── train_deepOnet.py        # DeepONet training script
│   │   └── utils.py                 # DeepONet-specific utilities
│   ├── latentSDE/
│   │   ├── model_latentSDE.py       # Latent SDE architecture
│   │   ├── train_latentSDE.py       # Latent SDE training script
│   │   └── utils.py                 # Latent SDE-specific utilities
│   └── model/
│       ├── actuator.py              # Actuator dynamics
│       ├── control.py               # Control systems
│       ├── gnc.py                   # Guidance, navigation, control
│       ├── guidance.py              # Guidance algorithms
│       ├── ornstein_uhlenbeck.py    # Stochastic process utilities
│       └── supply.py                # Supply/power management
```

## Dependencies

Key dependencies managed by uv:
- **PyTorch** (torch, torchvision): Deep learning framework
- **torchsde**: Stochastic differential equation solver for PyTorch
- **MLflow**: Experiment tracking and model management
- **NumPy, Pandas**: Data manipulation
- **tqdm**: Progress bars
- **PyArrow**: Data serialization

See `pyproject.toml` for complete version specifications.

## Notes

- All training scripts automatically log metrics and parameters to MLflow
- Models are trained on GPU if available (configured via PyTorch)
- Training data is generated fresh each run by `mainLoop.py`
- Experiment results persist and can be compared in the MLflow UI

## License

See [LICENSE](LICENSE) for details.
