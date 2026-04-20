# Self-Pruning Neural Network: Report

## Why L1 on Sigmoid Gates Encourages Sparsity

Each connection is multiplied by a gate in `[0, 1]`. The L1 term adds a constant downward pressure on every active gate, so a connection must earn its cost by reducing the classification loss. Unhelpful gates are therefore pushed close to zero, and the final pruning threshold converts those near-zero gates into removed connections for reporting or deployment. Because the gates are sigmoid values, they approach zero smoothly; the reported sparsity uses the requested threshold rather than requiring floating-point values to become literally zero.

## Results

| Lambda | Test Accuracy (%) | Sparsity Level (%) |
|---:|---:|---:|
| 1e-06 | 57.62 | 28.86 |
| 1e-05 | 56.70 | 78.93 |
| 5e-05 | 56.87 | 95.05 |

The lambda sweep shows the expected trade-off: larger values place more pressure on gates, usually increasing sparsity while risking lower classification accuracy. The reported sparsity uses `gate < 1e-2`; the CSV also includes gate summary statistics for debugging.

## Gate Value Distribution

Selected model for the plot: lambda `1e-06` with 57.62% accuracy and 28.86% sparsity.

![Gate Distribution](gate_distribution.png)
