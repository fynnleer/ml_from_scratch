from dataclasses import dataclass, field

import numpy as np


@dataclass
class Perceptron:
    learning_rate: float
    max_epochs: int = 100
    _bias: float = field(init=False, default=0)
    _weights: np.ndarray | None = field(init=False, default=None)
    _epochs: int = field(init=False, default=0)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        if self._weights is None:
            self._weights = np.zeros(X.shape[1], dtype=np.float64)

        for _ in range(self.max_epochs):
            errors: int = 0

            for row, t in zip(X, y):
                error = t - self.predict(row)

                if error != 0:
                    errors += 1
                    self._bias += self.learning_rate * error
                    self._weights += self.learning_rate * error * row

            self._epochs += 1
            if errors == 0:
                break

    def predict(self, X: np.ndarray) -> np.ndarray:
        pred: np.ndarray = (X @ self._weights) + self._bias
        return np.where(pred > 0, 1, 0)


def main() -> None:
    X: np.ndarray = np.array(
        [
            [0, 0],
            [0, 1],
            [1, 0],
            [1, 1],
        ],
        dtype=float,
    )

    y_and = np.array([0, 0, 0, 1])
    y_or = np.array([0, 1, 1, 1])
    y_xor = np.array([0, 1, 1, 0])

    values: dict[str, np.ndarray] = {"AND": y_and, "OR": y_or, "XOR": y_xor}

    for operation, y in values.items():
        p: Perceptron = Perceptron(learning_rate=0.1)
        p.fit(X, y)

        print(f"{f' {operation} ':-^30}")
        print(f"Gewichte: {p._weights}")
        print(f"Bias: {p._bias}")
        print(f"Epochen: {p._epochs}")
        print(f"{'':-^30}")
        print()
        print()


if __name__ == "__main__":
    main()
