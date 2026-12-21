"""The same sigmoid network trained with PyTorch autograd and SGD."""

import torch
from torch import nn


class TorchNetwork(nn.Module):
    """A fully connected network with a sigmoid after every linear layer."""

    def __init__(self, architecture):
        super().__init__()
        if len(architecture) < 2 or any(width < 1 for width in architecture):
            raise ValueError("An architecture needs positive input and output widths.")

        self.layers = nn.ModuleList(
            nn.Linear(num_input, num_output)
            for num_input, num_output in zip(architecture, architecture[1:])
        )

    def forward(self, x):
        for layer in self.layers:
            x = torch.sigmoid(layer(x))
        return x


def half_squared_error(prediction, target):
    """Match the manual network's half-sum of squared errors."""
    if prediction.shape != target.shape:
        raise ValueError(f"Expected a target with shape {tuple(prediction.shape)}.")
    return 0.5 * (prediction - target).square().sum()


def train(network, inputs, targets, *, epochs, learning_rate):
    """Train from input and target tensors, with one SGD step per observation."""
    optimizer = torch.optim.SGD(network.parameters(), lr=learning_rate)
    network.train()

    history = []
    for _ in range(epochs):
        total_loss = 0.0
        for x, y in zip(inputs, targets, strict=True):
            # PyTorch accumulates gradients across backward calls.
            optimizer.zero_grad()
            loss = half_squared_error(network(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        history.append(total_loss / len(inputs))
    return history


if __name__ == "__main__":
    torch.manual_seed(0)
    inputs = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    targets = torch.tensor([[0.0], [1.0], [1.0], [0.0]])
    network = TorchNetwork([2, 2, 1])
    history = train(network, inputs, targets, epochs=10_000, learning_rate=0.5)

    print(f"Mean loss: {history[0]:.6f} -> {history[-1]:.6f}")
    with torch.no_grad():
        for x, prediction, y in zip(inputs, network(inputs), targets):
            print(
                f"Input: {x.int().tolist()} | Prediction: {prediction.item():.4f} | "
                f"Target: {y.item():.0f}"
            )
