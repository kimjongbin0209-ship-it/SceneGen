"""A small NumPy MLP trained with soft BCE and Smooth L1 supervision."""

from dataclasses import dataclass

import numpy as np

from .planner import FEATURES


GAIN_WEIGHT = 0.25
SMOOTH_L1_BETA = 0.10
HIDDEN_WIDTH = 48


def probabilities(logits):
    return np.exp(-np.logaddexp(0, -logits))


def loss_and_gradient(logits, labels):
    predictions = probabilities(logits)
    bce = np.logaddexp(0, logits[:, 0]) - labels[:, 0] * logits[:, 0]
    difference = predictions[:, 1] - labels[:, 1]
    magnitude = np.abs(difference)
    smooth_l1 = np.where(magnitude < SMOOTH_L1_BETA, 0.5 * difference**2 / SMOOTH_L1_BETA,
                         magnitude - 0.5 * SMOOTH_L1_BETA)
    gradient = predictions - labels
    gradient[:, 1] = np.clip(difference / SMOOTH_L1_BETA, -1, 1) * predictions[:, 1] * (1 - predictions[:, 1])
    return float((bce + smooth_l1).mean()), gradient / len(labels)


@dataclass(frozen=True)
class PoseModel:
    mean: np.ndarray
    scale: np.ndarray
    weights: tuple
    biases: tuple

    def forward(self, features):
        values = [(features - self.mean) / self.scale]
        for weights, bias in list(zip(self.weights, self.biases))[:-1]:
            values.append(np.maximum(values[-1] @ weights + bias, 0))
        return values[-1] @ self.weights[-1] + self.biases[-1], values

    def scores(self, features):
        logits, _ = self.forward(features)
        log_pass = -np.logaddexp(0, -logits[:, 0])
        return (log_pass + GAIN_WEIGHT * probabilities(logits[:, 1]))[:, None]

    def save(self, path):
        named = {f"w{i}": weight for i, weight in enumerate(self.weights)}
        named.update({f"b{i}": bias for i, bias in enumerate(self.biases)})
        np.savez_compressed(path, features=np.asarray(FEATURES), mean=self.mean, scale=self.scale, **named)

    @classmethod
    def load(cls, path):
        with np.load(path) as data:
            if tuple(data["features"]) != FEATURES:
                raise ValueError("The pose model uses a different map feature schema.")
            return cls(data["mean"], data["scale"], tuple(data[f"w{i}"] for i in range(3)),
                       tuple(data[f"b{i}"] for i in range(3)))


def train_model(train, validation, seed, epochs):
    x, y = train
    valid_x, valid_y = validation
    rng = np.random.default_rng(seed)
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    scale = np.where(std > 1e-6, std, 1.0)
    sizes = (len(FEATURES), HIDDEN_WIDTH, HIDDEN_WIDTH, 2)
    weights = tuple(rng.normal(0, np.sqrt(2 / first), (first, second))
                    for first, second in zip(sizes, sizes[1:]))
    biases = tuple(np.zeros(size) for size in sizes[1:])
    model = PoseModel(mean, scale, weights, biases)
    parameters = weights + biases
    momentum = [np.zeros_like(value) for value in parameters]
    variance = [np.zeros_like(value) for value in parameters]
    updates = 0
    best_loss = np.inf
    best_parameters = None
    best_epoch = 0
    history = []
    for epoch in range(1, epochs + 1):
        for batch in np.array_split(rng.permutation(len(x)), max(1, (len(x) + 63) // 64)):
            logits, activations = model.forward(x[batch])
            _, derivative = loss_and_gradient(logits, y[batch])
            weight_gradients, bias_gradients = [], []
            for layer in reversed(range(len(weights))):
                weight_gradients.append(activations[layer].T @ derivative)
                bias_gradients.append(derivative.sum(axis=0))
                if layer:
                    derivative = (derivative @ weights[layer].T) * (activations[layer] > 0)
            gradients = list(reversed(weight_gradients)) + list(reversed(bias_gradients))
            updates += 1
            for parameter, velocity, second_moment, gradient in zip(parameters, momentum, variance, gradients):
                velocity *= 0.9
                velocity += 0.1 * gradient
                second_moment *= 0.999
                second_moment += 0.001 * gradient**2
                estimate = velocity / (1 - 0.9**updates)
                spread = np.sqrt(second_moment / (1 - 0.999**updates))
                parameter -= 0.002 * estimate / (spread + 1e-8)
        train_loss, _ = loss_and_gradient(model.forward(x)[0], y)
        valid_loss, _ = loss_and_gradient(model.forward(valid_x)[0], valid_y)
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": valid_loss})
        if valid_loss < best_loss:
            best_loss, best_epoch = valid_loss, epoch
            best_parameters = tuple(value.copy() for value in parameters)
    best = PoseModel(mean, scale, best_parameters[:len(weights)], best_parameters[len(weights):])
    predictions = probabilities(best.forward(valid_x)[0])
    return best, {
        "best_epoch": best_epoch,
        "validation_loss": best_loss,
        "validation_pass_brier": float(np.mean((predictions[:, 0] - valid_y[:, 0])**2)),
        "validation_gain_mae": float(np.mean(np.abs(predictions[:, 1] - valid_y[:, 1]))),
        "history": history,
    }
