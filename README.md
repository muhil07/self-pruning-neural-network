# Self-Pruning Neural Network

Tredence AI Engineering Internship – 2025 Case Study Submission

A PyTorch implementation of a neural network that learns to prune its own weights during training, without any post-training pruning step.

---

## Quick Start

```bash
pip install torch torchvision matplotlib numpy
python self_pruning_network.py
```

- CIFAR-10 dataset will be downloaded automatically  
- Results will be printed in the terminal  
- Plots will be saved in the outputs/ folder  

---

## How It Works

Each weight is associated with a learnable gate:

```
gate           = sigmoid(gate_score)
pruned_weight  = weight × gate
output         = input @ pruned_weights.T + bias

Total Loss = CrossEntropy + λ × mean(all gate values)
```

The sparsity term encourages gate values to move toward zero, effectively removing unimportant weights during training.

---

## Architecture

```
Input (3×32×32) → Flatten (3072)

PrunableLinear(3072 → 512)
  → BatchNorm → ReLU → Dropout(0.3)

PrunableLinear(512 → 256)
  → BatchNorm → ReLU → Dropout(0.3)

PrunableLinear(256 → 10)
  → Output
```

---

## Key Design Decisions

| Decision | Value | Reason |
|--------|------|--------|
| Gate initialization | 0.0 | Starts with neutral gates (0.5 after sigmoid) |
| Sparsity loss | Sum of gate values | Stronger effect than mean |
| Warm-up epochs | 5 | Allows feature learning before pruning |
| Lambda values | 1e-6, 1e-5, 5e-5 | Produces clear sparsity variation |
| Threshold | 0.1 | Values below this are effectively inactive |

---

## Results

| Lambda | Accuracy | Sparsity |
|--------|---------|----------|
| 1e-6   | 49.19%  | 0.46%    |
| 1e-5   | 51.77%  | 43.95%   |
| 5e-5   | 53.29%  | 86.89%   |

---

## Observations

- Small λ → almost no pruning  
- Medium λ → balanced pruning  
- Large λ → aggressive pruning  

This shows a clear trade-off between sparsity and model performance.

---

## Sparsity Definition

A weight is considered pruned if:

```
gate value < 0.1
```

---

## Project Structure

```
self_pruning_network.py
README.md
requirements.txt
outputs/
```

---

## Tech Stack

Python, PyTorch, Torchvision, NumPy, Matplotlib

---

## Conclusion

This project demonstrates a neural network that can learn to prune itself during training. The results show how sparsity can be controlled using a regularization parameter.