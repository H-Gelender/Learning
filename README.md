# Learning
learning repo for diffrent models and basic deep learning stuff. 

## Backpropagation

Run `uv sync --group notebooks`, then open the [backpropagation notebook](retropropagation/retropropagation.ipynb) with the project's `.venv` kernel. It compares manual NumPy gradients with PyTorch autograd and trains both implementations on AND and XOR.

Run the standalone XOR examples from the repository root.

```sh
uv run python -m retropropagation.numpy_backprop
uv run python -m retropropagation.pytorch_backprop
```
