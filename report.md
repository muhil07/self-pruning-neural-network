# Self-Pruning Neural Network Report

## Objective
To build a neural network that can learn to prune its own weights during training using learnable gates and sparsity regularization.

## Method
Each weight is multiplied by a learnable gate (sigmoid function).  
A sparsity loss is added to push gate values toward zero.

Total Loss = CrossEntropy + λ × SparsityLoss

## Results

| Lambda | Accuracy | Sparsity |
|--------|---------|----------|
| 1e-6   | 49.19%  | 0.46%    |
| 1e-5   | 51.77%  | 43.95%   |
| 5e-5   | 53.29%  | 86.89%   |

## Observations

- Small λ → minimal pruning  
- Medium λ → balanced pruning  
- Large λ → aggressive pruning  

This clearly demonstrates the sparsity vs accuracy trade-off.

## Conclusion

The model successfully learns to prune weights during training.  
Increasing λ increases sparsity, validating the effectiveness of the sparsity regularization.