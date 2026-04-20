"""Self-pruning neural network for CIFAR-10.

This single script contains the custom PrunableLinear layer, an MLP classifier,
the L1 sparsity regularizer over sigmoid gates, training/evaluation code, and
report/plot generation for a lambda sweep.
"""

import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms


class PrunableLinear(nn.Module):
    """A linear layer whose weights are multiplied by learnable sigmoid gates."""

    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        self.gate_scores = nn.Parameter(torch.empty(out_features, in_features))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
        nn.init.uniform_(self.bias, -bound, bound)

        # sigmoid(1) ~= 0.73, so training starts mostly open while
        # still leaving room for the sparsity loss to push gates downward.
        nn.init.constant_(self.gate_scores, 1.0)

    def gates(self):
        return torch.sigmoid(self.gate_scores)

    def forward(self, x):
        pruned_weight = self.weight * self.gates()
        return F.linear(x, pruned_weight, self.bias)


class PrunableMLP(nn.Module):
    """A small feed-forward CIFAR-10 classifier built only from PrunableLinear."""

    def __init__(
        self, input_dim=3 * 32 * 32, hidden_dims=None, num_classes=10, dropout=0.2
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [1024, 512, 256]
        dims = [input_dim] + list(hidden_dims) + [num_classes]
        self.layers = nn.ModuleList(
            [PrunableLinear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)]
        )
        self.norms = nn.ModuleList([nn.BatchNorm1d(dim) for dim in hidden_dims])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = torch.flatten(x, 1)
        for index, layer in enumerate(self.layers):
            x = layer(x)
            if index < len(self.layers) - 1:
                x = self.norms[index](x)
                x = F.relu(x)
                x = self.dropout(x)
        return x

    def gate_tensors(self):
        return [layer.gates() for layer in self.layers]

    def sparsity_loss(self):
        # L1 norm of all non-negative sigmoid gates, exactly as requested.
        return sum(gates.sum() for gates in self.gate_tensors())

    def all_gates_detached(self):
        return torch.cat([g.detach().cpu().flatten() for g in self.gate_tensors()])


def build_loaders(data_dir, batch_size, num_workers):
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )
    test_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )

    train_set = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=train_transform
    )
    test_set = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=test_transform
    )
    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    test_loader = torch.utils.data.DataLoader(
        test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return train_loader, test_loader


def train_one_epoch(model, loader, optimizer, criterion, lambda_value, device):
    model.train()
    total_loss = 0.0
    total_classification_loss = 0.0
    total_sparsity_loss = 0.0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        classification_loss = criterion(logits, targets)
        sparsity_loss = model.sparsity_loss()
        sparsity_penalty = lambda_value * sparsity_loss
        loss = classification_loss + sparsity_penalty
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        total_classification_loss += classification_loss.item() * batch_size
        total_sparsity_loss += sparsity_penalty.item() * batch_size

    dataset_size = len(loader.dataset)
    return {
        "loss": total_loss / dataset_size,
        "classification_loss": total_classification_loss / dataset_size,
        "sparsity_loss": total_sparsity_loss / dataset_size,
    }


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        predictions = model(inputs).argmax(dim=1)
        correct += (predictions == targets).sum().item()
        total += targets.numel()
    return 100.0 * correct / total


@torch.no_grad()
def compute_sparsity(model, threshold):
    gates = model.all_gates_detached()
    pruned = (gates < threshold).sum().item()
    return 100.0 * pruned / gates.numel(), gates


@torch.no_grad()
def summarize_gates(gates):
    return {
        "min": gates.min().item(),
        "median": gates.median().item(),
        "mean": gates.mean().item(),
        "below_1e_2": 100.0 * (gates < 1e-2).sum().item() / gates.numel(),
        "below_5e_2": 100.0 * (gates < 5e-2).sum().item() / gates.numel(),
    }


def make_optimizer(model, args):
    gate_params = []
    base_params = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.endswith("gate_scores"):
            gate_params.append(parameter)
        else:
            base_params.append(parameter)

    return optim.AdamW(
        [
            {
                "params": base_params,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
            },
            {
                "params": gate_params,
                "lr": args.lr * args.gate_lr_multiplier,
                "weight_decay": 0.0,
            },
        ]
    )


def train_for_lambda(lambda_value, args, train_loader, test_loader, device):
    model = PrunableMLP(hidden_dims=args.hidden_dims, dropout=args.dropout).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = make_optimizer(model, args)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    for epoch in range(1, args.epochs + 1):
        metrics = train_one_epoch(
            model, train_loader, optimizer, criterion, lambda_value, device
        )
        accuracy = evaluate(model, test_loader, device)
        sparsity, _ = compute_sparsity(model, args.threshold)
        print(
            f"lambda={lambda_value:g} epoch={epoch:03d}/{args.epochs} "
            f"loss={metrics['loss']:.4f} cls={metrics['classification_loss']:.4f} "
            f"gate_penalty={metrics['sparsity_loss']:.4f} "
            f"test_acc={accuracy:.2f}% sparsity={sparsity:.2f}%"
        )
        scheduler.step()

    accuracy = evaluate(model, test_loader, device)
    sparsity, gates = compute_sparsity(model, args.threshold)
    gate_summary = summarize_gates(gates)
    return {
        "lambda": lambda_value,
        "accuracy": accuracy,
        "sparsity": sparsity,
        "gate_summary": gate_summary,
        "gates": gates,
        "model": model,
    }


def save_gate_plot(gates, output_path):
    plt.figure(figsize=(8, 4.5))
    plt.hist(gates.numpy(), bins=80, color="#2563eb", edgecolor="white", linewidth=0.25)
    plt.xlabel("Final sigmoid gate value")
    plt.ylabel("Number of weights")
    plt.title("Distribution of Final Gate Values")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_results_csv(results, output_path):
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "lambda",
                "test_accuracy_percent",
                "sparsity_percent",
                "gate_min",
                "gate_median",
                "gate_mean",
                "gates_below_0_05_percent",
            ],
        )
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "lambda": result["lambda"],
                    "test_accuracy_percent": f"{result['accuracy']:.4f}",
                    "sparsity_percent": f"{result['sparsity']:.4f}",
                    "gate_min": f"{result['gate_summary']['min']:.6f}",
                    "gate_median": f"{result['gate_summary']['median']:.6f}",
                    "gate_mean": f"{result['gate_summary']['mean']:.6f}",
                    "gates_below_0_05_percent": f"{result['gate_summary']['below_5e_2']:.4f}",
                }
            )


def save_markdown_report(results, best_result, plot_path, output_path):
    rows = "\n".join(
        f"| {result['lambda']:g} | {result['accuracy']:.2f} | {result['sparsity']:.2f} |"
        for result in results
    )
    output_path.write_text(
        "# Self-Pruning Neural Network: Report\n\n"
        "## Why L1 on Sigmoid Gates Encourages Sparsity\n\n"
        "Each connection is multiplied by a gate in `[0, 1]`. The L1 term adds a "
        "constant downward pressure on every active gate, so a connection must "
        "earn its cost by reducing the classification loss. Unhelpful gates are "
        "therefore pushed close to zero, and the final pruning threshold converts "
        "those near-zero gates into removed connections for reporting or deployment. "
        "Because the gates are sigmoid values, they approach zero smoothly; the "
        "reported sparsity uses the requested threshold rather than requiring "
        "floating-point values to become literally zero.\n\n"
        "## Results\n\n"
        "| Lambda | Test Accuracy (%) | Sparsity Level (%) |\n"
        "|---:|---:|---:|\n"
        f"{rows}\n\n"
        "The lambda sweep shows the expected trade-off: larger values place more "
        "pressure on gates, usually increasing sparsity while risking lower "
        "classification accuracy. The reported sparsity uses `gate < 1e-2`; "
        "the CSV also includes gate summary statistics for debugging.\n\n"
        "## Gate Value Distribution\n\n"
        f"Selected model for the plot: lambda `{best_result['lambda']:g}` with "
        f"{best_result['accuracy']:.2f}% accuracy and "
        f"{best_result['sparsity']:.2f}% sparsity.\n\n"
        f"![Gate Distribution]({plot_path.name})\n",
        encoding="utf-8",
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument("--output-dir", type=Path, default=Path("./outputs"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gate-lr-multiplier", type=float, default=10.0)
    parser.add_argument("--threshold", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--lambdas",
        type=float,
        nargs="+",
        default=[1e-6, 1e-5, 5e-5],
        help="Lambda values for classification_loss + lambda * sum(sigmoid(gate_scores)).",
    )
    parser.add_argument("--hidden-dims", type=int, nargs="+", default=[1024, 512, 256])
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Using device: {device}")

    train_loader, test_loader = build_loaders(
        args.data_dir, args.batch_size, args.num_workers
    )

    results = []
    for lambda_value in args.lambdas:
        print(f"\nTraining with lambda={lambda_value:g}")
        results.append(
            train_for_lambda(lambda_value, args, train_loader, test_loader, device)
        )

    sparse_results = [result for result in results if result["sparsity"] > 0.0]
    best_result = max(sparse_results or results, key=lambda item: item["accuracy"])
    plot_path = args.output_dir / "gate_distribution.png"
    csv_path = args.output_dir / "lambda_sweep_results.csv"
    report_path = args.output_dir / "REPORT.md"
    model_path = args.output_dir / "best_model.pt"

    save_gate_plot(best_result["gates"], plot_path)
    save_results_csv(results, csv_path)
    save_markdown_report(results, best_result, plot_path, report_path)
    torch.save(best_result["model"].state_dict(), model_path)

    print("\nResults:")
    print("| Lambda | Test Accuracy (%) | Sparsity Level (%) |")
    print("|---:|---:|---:|")
    for result in results:
        print(f"| {result['lambda']:g} | {result['accuracy']:.2f} | {result['sparsity']:.2f} |")
    print(f"\nSaved report to {report_path}")
    print(f"Saved gate plot to {plot_path}")
    print(f"Saved best model to {model_path}")


if __name__ == "__main__":
    main()
