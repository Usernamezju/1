from typing import Tuple
import math

from . import operators
from .autodiff import Context
from .tensor import Tensor
from .tensor_functions import Function, rand, tensor
from .module import Module, Parameter
import numpy as np

# ==============================================================================
# Part 1: Basic functions
# ==============================================================================

def tile(input: Tensor, kernel: Tuple[int, int]) -> Tuple[Tensor, int, int]:
    """
    Reshape an image tensor for 2D pooling

    Args:
        input: batch x channel x height x width
        kernel: height x width of pooling

    Returns:
        Tensor of size batch x channel x new_height x new_width x (kernel_height * kernel_width) as well as the new_height and new_width value.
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
        "Forward of max should be max reduction"
        out = input.f.max_reduce(input, int(dim.item()))
        ctx.save_for_backward(input, out)
        return out

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tuple[Tensor, float]:
        "Backward of max should be argmax (see above)"
        input, out = ctx.saved_values
        return (out == input) * grad_output, 0.0

        
def max(input: Tensor, dim: int) -> Tensor:
    return Max.apply(input, input._ensure_tensor(dim))

# Begin Task 2.3

# ==============================================================================
# Part 2: Modules (Neural Network Layers)
# ==============================================================================

class Linear(Module):
    """
    A fully connected linear layer.
    Args:
        in_size: size of each input sample
        out_size: size of each output sample
    """
    def __init__(self, in_size: int, out_size: int):
        super().__init__()
        # TODO:
        # 1. Initialize self.weights to be a random parameter of (in_size, out_size).
        # 2. Initialize self.bias to be a random parameter of (out_size,).
        # 3. Set self.out_size to be out_size.
        raise NotImplementedError("Linear init not implemented")
    

    def forward(self, x: Tensor) -> Tensor:

        batch, in_size = x.shape
        # Ensure 2D input: (batch, in_size)
        x_flat = x.contiguous().view(batch, in_size)

        # TODO:
        raise NotImplementedError("Linear forward not implemented")


class Conv2d(Module):
    """
    A 2D convolutional layer.
    Args:
        in_channels: number of channels in the input image
        out_channels: number of channels produced by the convolution
        kh: kernel height
        kw: kernel width
    """

    def __init__(self, in_channels: int, out_channels: int, kh: int, kw: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kh = kh
        self.kw = kw

        # TODO:
        # Initialize parameters with Xavier initialization.
        # weight: (out_channels, in_channels, kh, kw)
        # bias: (out_channels,)
        raise NotImplementedError("Conv2d init not implemented")

    def forward(self, x: Tensor) -> Tensor:
        # TODO:
        # compute conv2d with x and weight
        # add bias
        raise NotImplementedError("Conv2d forward not implemented")


class MaxPool2d(Module):
    """
    A 2D max pooling layer.
    Args:
        kernel: (height, width) of the pooling kernel
    """
    def __init__(self, kernel: Tuple[int, int]):
        super().__init__()
        self.kernel = kernel

    def forward(self, x: Tensor) -> Tensor:
        # TODO:
        # 1. Tile input into patches
        # tiles shape: (batch, channel, new_h, new_w, kh * kw)
        # 2. Max over last dimension
        # 3. Reshape back to image shape
        raise NotImplementedError("MaxPool2d forward not implemented")


class Flatten(Module):
    """
    Flattens a multidimensional tensor into a 2D matrix.
    Assumes the first dimension is the batch size (N).
    e.g., (N, C, H, W) -> (N, C * H * W)
    """
    def forward(self, x: Tensor) -> Tensor:

        # 1. Batch size
        batch = x.shape[0]
        # 2. Flatten remaining dimensions
        feat_dim = int(np.prod(x.shape[1:]))
        # 3. Reshape
        return x.contiguous().view(batch, feat_dim)


class Sequential(Module):
    """
    A sequential container of modules.

    Modules will be added to it in the order they are passed in the constructor.
    The forward pass of Sequential should simply pass the input through each module in order.
    """
    def __init__(self, *modules: Module):
        super().__init__()
        # TODO: Save the provided modules in an attribute, e.g., self.modules = modules
        raise NotImplementedError("Sequential init not implemented")

    def forward(self, x: Tensor) -> Tensor:
        # TODO: Pass input x through each module in self.modules sequentially.
        raise NotImplementedError("Sequential forward not implemented")
        


# ==============================================================================
# Part 3: Activation Function
# ==============================================================================

class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        # TODO: ReLU
        raise NotImplementedError("ReLU forward not implemented")

# ==============================================================================
# Part 4: Loss Function
# ==============================================================================

class CrossEntropyLoss(Module):
    def forward(self, predictions: Tensor, targets: Tensor) -> Tensor:
        # Cross-entropy for one-hot targets using log-softmax for numerical stability.
        # predictions: (batch, num_classes) logits
        # targets: same shape, one-hot encoded.
        dim = 1  # class dimension
        # TODO:
        # Log-softmax along class dimension, probably shift by max for numerical stability
       
        # Cross entropy: -mean(sum(targets * log_probs, dim))
        
        raise NotImplementedError("CrossEntropyLoss forward not implemented")

# End Task 2.3

