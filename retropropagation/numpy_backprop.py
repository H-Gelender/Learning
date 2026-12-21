"""Manual backpropagation for fully connected sigmoid networks."""

import numpy as np


class Neuron:
    """A sigmoid neuron that processes one observation at a time."""

    def __init__(self, num_input):
        self.num_input = num_input
        self.w = np.random.random(num_input)
        self.b = np.random.random()

        self.x = None
        self.z = None
        self.a = None
        self.y = None
        self.loss = None
        self.delta = None
        self.grad_w = None
        self.grad_b = None
        self.grad_x = None

    def activation(self, z):
        # Evaluate the sigmoid without directly computing exp(-z).
        return np.exp(-np.logaddexp(0.0, -z))

    def forward(self, x):
        x = np.asarray(x, dtype=float)
        if x.shape != (self.num_input,):
            raise ValueError(f"Expected a vector with {self.num_input} inputs.")

        self.z = np.dot(self.w, x) + self.b
        self.a = self.activation(self.z)
        self.x = x.copy()
        self.y = self.loss = None
        self.delta = self.grad_w = self.grad_b = self.grad_x = None
        return self.a

    def compute_loss(self, y):
        if self.a is None:
            raise RuntimeError("Call forward before compute_loss.")

        self.y = float(y)
        self.loss = 0.5 * (self.a - self.y) ** 2
        self.delta = self.grad_w = self.grad_b = self.grad_x = None
        return self.loss

    def loss_derivate(self):
        return self.a - self.y

    def activation_derivate(self):
        return self.a * (1 - self.a)

    def derivate_weight(self):
        return self.x

    def derivate_bias(self):
        return 1

    def derivate_input(self):
        return self.w

    def backward(self, dl_da):
        """Compute parameter gradients and return the input gradient."""
        if self.a is None:
            raise RuntimeError("Call forward before backward.")

        self.delta = dl_da * self.activation_derivate()
        self.grad_w = self.delta * self.derivate_weight()
        self.grad_b = self.delta * self.derivate_bias()
        self.grad_x = self.delta * self.derivate_input()
        return self.grad_x

    def update(self, learning_rate):
        if self.grad_w is None:
            raise RuntimeError("Call backward before update.")

        self.w = np.asarray(self.w, dtype=float)
        self.w -= learning_rate * self.grad_w
        self.b -= learning_rate * self.grad_b


class Layer:
    """A group of sigmoid neurons that share the same inputs."""

    def __init__(self, num_input, num_output):
        self.num_input = num_input
        self.num_output = num_output
        self.neurons_outputs = [Neuron(num_input) for _ in range(num_output)]
        self.outputs = []

    def forward(self, x):
        self.outputs = [neuron.forward(x) for neuron in self.neurons_outputs]
        return self.outputs

    def backward(self, dl_da):
        # Each input contributes to every neuron in the layer.
        grad_x = np.zeros(self.num_input)
        for neuron, gradient in zip(self.neurons_outputs, dl_da, strict=True):
            grad_x += neuron.backward(gradient)
        return grad_x

    def update(self, learning_rate):
        for neuron in self.neurons_outputs:
            neuron.update(learning_rate)


class Network:
    """A sequence of sigmoid layers with an explicit backward pass."""

    def __init__(self, architecture):
        if len(architecture) < 2 or any(width < 1 for width in architecture):
            raise ValueError("An architecture needs positive input and output widths.")

        self.architecture = architecture
        self.layers = []
        self.build_network()
        self.output = None
        self.y = None
        self.loss = None

    def build_network(self):
        self.layers = [
            Layer(num_input, num_output)
            for num_input, num_output in zip(self.architecture, self.architecture[1:])
        ]

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)

        self.output = np.asarray(x)
        self.y = self.loss = None
        return self.output

    def compute_loss(self, y):
        if self.output is None:
            raise RuntimeError("Call forward before compute_loss.")

        target = np.atleast_1d(np.asarray(y, dtype=float))
        if target.shape != self.output.shape:
            raise ValueError(f"Expected a target with shape {self.output.shape}.")

        self.y = target
        self.loss = 0.5 * np.sum((self.output - self.y) ** 2)
        return self.loss

    def loss_derivate(self):
        return self.output - self.y

    def backward(self, dl_da):
        for layer in reversed(self.layers):
            dl_da = layer.backward(dl_da)
        return dl_da

    def update(self, learning_rate):
        for layer in self.layers:
            layer.update(learning_rate)


def train(network, inputs, targets, *, epochs, learning_rate):
    """Run one SGD update per observation and return the mean loss per epoch."""
    history = []
    for _ in range(epochs):
        total_loss = 0.0
        for x, y in zip(inputs, targets, strict=True):
            network.forward(x)
            total_loss += network.compute_loss(y)
            network.backward(network.loss_derivate())
            network.update(learning_rate)
        history.append(total_loss / len(inputs))
    return history


if __name__ == "__main__":
    np.random.seed(0)
    inputs = [[0, 0], [0, 1], [1, 0], [1, 1]]
    targets = [0, 1, 1, 0]
    network = Network([2, 2, 1])
    history = train(network, inputs, targets, epochs=10_000, learning_rate=0.5)

    print(f"Mean loss: {history[0]:.6f} -> {history[-1]:.6f}")
    for x, y in zip(inputs, targets):
        print(f"Input: {x} | Prediction: {network.forward(x).item():.4f} | Target: {y}")
