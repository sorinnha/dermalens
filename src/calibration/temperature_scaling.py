from typing import Iterable


class TemperatureScaler:
    def __init__(self) -> None:
        import torch

        self.temperature = torch.nn.Parameter(torch.ones(1))

    def fit(self, logits, targets, max_iter: int = 100, learning_rate: float = 0.01) -> float:
        import torch

        logits = torch.as_tensor(logits, dtype=torch.float32)
        targets = torch.as_tensor(targets, dtype=torch.long)
        optimizer = torch.optim.LBFGS([self.temperature], lr=learning_rate, max_iter=max_iter)
        criterion = torch.nn.CrossEntropyLoss()

        def closure():
            optimizer.zero_grad()
            loss = criterion(logits / self.temperature.clamp(min=1e-3), targets)
            loss.backward()
            return loss

        optimizer.step(closure)
        value = float(self.temperature.detach().clamp(min=1e-3).item())
        self.temperature.data.fill_(value)
        return value

    def calibrate(self, logits):
        import torch

        logits = torch.as_tensor(logits, dtype=torch.float32)
        return torch.softmax(logits / self.temperature.clamp(min=1e-3), dim=1).numpy()
