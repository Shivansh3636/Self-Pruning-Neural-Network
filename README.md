# Self-Pruning Neural Network

This repository implements a self-pruning neural network for image classification using the CIFAR-10 dataset. The project demonstrates how neural networks can be pruned during training to reduce model size and improve efficiency without significant loss in accuracy.

## Features
- Trainable neural network with pruning capability
- Pruning integrated into the training loop
- Evaluation on CIFAR-10 dataset
- Model checkpointing and result logging

## Project Structure

```
model.py                # Defines the neural network architecture
prunable_nn.py          # Implements pruning logic and prunable network
train_prunable.py       # Training script with pruning
requirements.txt        # Python dependencies

data/
  cifar-10-batches-py/  # CIFAR-10 dataset files
outputs/
  best_model.pt         # Saved best model
  lambda_sweep_results.csv # Results from hyperparameter sweep
  REPORT.md             # Project report
Self-Pruning-Neural-Network/ # (Optional) Additional code or resources
```

## Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Shivansh3636/Self-Pruning-Neural-Network.git
   cd Self-Pruning-Neural-Network
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download CIFAR-10 dataset:**
   - Download the CIFAR-10 Python version from [here](https://www.cs.toronto.edu/~kriz/cifar.html) and extract it into the `data/cifar-10-batches-py/` directory.

## Usage

### Training the Prunable Neural Network

```bash
python train_prunable.py
```

- The script will train the model, apply pruning, and save the best model to `outputs/best_model.pt`.
- Training logs and results will be saved in the `outputs/` directory.

## Results
- The best model and pruning results are stored in the `outputs/` folder.
- For detailed results and analysis, see `outputs/REPORT.md`.

## Requirements
See `requirements.txt` for all dependencies. Main requirements include:
- torch
- torchvision
- numpy
- (others as listed in requirements.txt)

## License
This project is for educational and research purposes. See the repository for license details.

## Acknowledgements
- CIFAR-10 dataset: [https://www.cs.toronto.edu/~kriz/cifar.html](https://www.cs.toronto.edu/~kriz/cifar.html)
- PyTorch: [https://pytorch.org/](https://pytorch.org/)
