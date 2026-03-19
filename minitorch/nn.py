from typing import Tuple
import math

from .autodiff import Context
from .tensor import Tensor
from .tensor_functions import Function, Conv2d as Conv2dFunction, rand, tensor, zeros
from .module import Module, Parameter


def tile(input: Tensor, kernel: Tuple[int, int]) -> Tuple[Tensor, int, int]:
    """
    Reshape an image tensor for 2D pooling

    Args:
        input: batch x channel x height x width
        kernel: height x width of pooling

    Returns:
        Tensor of size batch x channel x new_height x new_width x (kernel_height * kernel_width)
        as well as the new_height and new_width value.
    """

    batch, channel, height, width = input.shape
    kh, kw = kernel
    assert height % kh == 0
    assert width % kw == 0
    new_width = width // kw
    new_height = height // kh

    x = input.contiguous().view(batch, channel, new_height, kh, new_width, kw)
    x = x.permute(0, 1, 2, 4, 3, 5).contiguous()
    x = x.view(batch, channel, new_height, new_width, kh * kw)
    return x, new_height, new_width


class Max(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor, dim: Tensor) -> Tensor:
        out = input.f.max_reduce(input, int(dim.item()))
        ctx.save_for_backward(input, out)
        return out

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tuple[Tensor, float]:
        input, out = ctx.saved_values
        return (out == input) * grad_output, 0.0


def max(input: Tensor, dim: int) -> Tensor:
    return Max.apply(input, input._ensure_tensor(dim))


class Linear(Module):
    def __init__(self, in_size: int, out_size: int):
        super().__init__()
        self.weights = Parameter(rand((in_size, out_size)))
        self.bias = Parameter(rand((out_size,)))
        self.out_size = out_size

    def forward(self, x: Tensor) -> Tensor:
        batch = x.shape[0]
        x_flat = x.contiguous().view(batch, x.size // batch)
        return x_flat @ self.weights.value + self.bias.value


class Conv2d(Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kh: int,
        kw: int,
        stride: Tuple[int, int] | int = 1,
        padding: Tuple[int, int] | int = 0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kh = kh
        self.kw = kw
        self.stride = stride if isinstance(stride, tuple) else (stride, stride)
        self.padding = padding if isinstance(padding, tuple) else (padding, padding)

        fan_in = in_channels * kh * kw
        fan_out = out_channels * kh * kw
        scale = math.sqrt(2.0 / (fan_in + fan_out))
        self.weight = Parameter(rand((out_channels, in_channels, kh, kw)) * scale)
        self.bias = Parameter(zeros((out_channels,)))

    def forward(self, x: Tensor) -> Tensor:
        stride = tensor(list(self.stride), backend=x.backend)
        padding = tensor(list(self.padding), backend=x.backend)
        return Conv2dFunction.apply(x, self.weight.value, self.bias.value, stride, padding)


class MaxPool2d(Module):
    def __init__(self, kernel: Tuple[int, int] | int):
        super().__init__()
        self.kernel = kernel if isinstance(kernel, tuple) else (kernel, kernel)

    def forward(self, x: Tensor) -> Tensor:
        tiles, new_h, new_w = tile(x, self.kernel)
        pooled = max(tiles, dim=4)
        batch, channel = x.shape[0], x.shape[1]
        return pooled.view(batch, channel, new_h, new_w)


class Flatten(Module):
    def forward(self, x: Tensor) -> Tensor:
        batch = x.shape[0]
        feat_dim = 1
        for dim in x.shape[1:]:
            feat_dim *= dim
        return x.contiguous().view(batch, feat_dim)


class Sequential(Module):
    def __init__(self, *modules: Module):
        super().__init__()
        self.layers = modules
        for i, module in enumerate(modules):
            setattr(self, f"layer_{i}", module)

    def forward(self, x: Tensor) -> Tensor:
        for module in self.layers:
            x = module(x)
        return x


class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.relu()


class CrossEntropyLoss(Module):
    def forward(self, predictions: Tensor, targets: Tensor) -> Tensor:
        dim = 1
        max_val = max(predictions, dim=dim)
        shifted = predictions - max_val
        log_sum_exp = shifted.exp().sum(dim=dim).log()
        log_probs = shifted - log_sum_exp
        return -(targets * log_probs).sum(dim=dim).mean()
