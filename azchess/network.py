"""The trainable FP32 reference. No inference-only transforms or weight copies."""

from dataclasses import dataclass

import torch
from torch import nn

from .chess_state import PLANES


@dataclass(frozen=True)
class ModelConfig:
    channels: int = 128
    blocks: int = 8


def conv_bn(inputs: int, outputs: int, kernel: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(outputs),
    )


class ResidualBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.branch = nn.Sequential(conv_bn(width, width, 3), nn.ReLU(), conv_bn(width, width, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x + self.branch(x))


class ChessNet(nn.Module):
    """Return policy logits in plane-major order and value for the side to move."""

    def __init__(self, config: ModelConfig = ModelConfig()):
        super().__init__()
        self.config = config
        width = config.channels
        self.stem = nn.Sequential(conv_bn(PLANES, width, 3), nn.ReLU())
        self.tower = nn.Sequential(*(ResidualBlock(width) for _ in range(config.blocks)))
        self.policy = nn.Sequential(
            conv_bn(width, 32, 1),
            nn.ReLU(),
            nn.Conv2d(32, 73, 1),
            nn.Flatten(),
        )
        self.value = nn.Sequential(
            conv_bn(width, 8, 1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(8 * 64, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.tower(self.stem(x))
        return self.policy(h), self.value(h).squeeze(1)


def configure_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Install a CUDA build of PyTorch or use --device cpu.")
    # Keep both cuBLAS and cuDNN on IEEE FP32, including on Blackwell.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch.device(name)
