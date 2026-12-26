from dataclasses import dataclass, field

import numpy as np

from base import Model


@dataclass
class LinearRegression(Model):
    learning_rate: float = 1e-3
    tolerance: float = 1e-6
    max_epochs: int = 10_000_000
    _epochs: int = field(init=False, default=0)
    _weight: float = field(init=False, default=0)
    _bias: float = field(init=False, default=0)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """

        E = (y - y_pred)^2

        E = (y - (w * x + b))^2

        E = (y - w * x - b)^2

        E(w,b) = (y - w * x - b)^2


        ## Nach w ableiten
        dE/dw = 2(y-w*x-b) * -x

        dE/dw = -2 * x * (y-w*x-b)

        dE/dw = -2 * x * (y-y_pred)


        ## Nach b ableiten
        dE/db = 2(y-w*x-b) * -1

        dE/db = -2(y-w*x-b)

        dE/db = -2(y-y_pred)

        """

        n: int = y.size
        for _ in range(self.max_epochs):
            y_pred: np.ndarray = self.predict(X)

            self._epochs += 1

            dEdw: float = (-2 / n) * np.sum(X * (y - y_pred))
            dEdb: float = (-2 / n) * np.sum(y - y_pred)

            weight_neu: float = self._weight - self.learning_rate * dEdw
            bias_neu: float = self._bias - self.learning_rate * dEdb

            if (
                np.abs(self._weight - weight_neu) < self.tolerance
                and np.abs(self._bias - bias_neu) < self.tolerance
            ):
                break

            self._weight = weight_neu
            self._bias = bias_neu

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._weight * X + self._bias


def main() -> None:
    model: LinearRegression = LinearRegression()

    X: np.ndarray = np.array([1, 2, 3, 4, 5, 6, 7, 8])

    y: np.ndarray = np.array([4, 6, 8, 10, 12, 14, 16, 18])

    model.fit(X, y)

    print(f"{model._weight} * x + {model._bias}")
    print(f"{model._epochs}")


if __name__ == "__main__":
    main()
