from typing import Tuple
import math

from . import operators
from .autodiff import Context
from .tensor import Tensor
from .tensor_functions import Function,Conv2d, rand, tensor,zeros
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
        self.weights = Parameter(rand((in_size, out_size)))
        # 2. Initialize self.bias to be a random parameter of (out_size,).
        self.bias = Parameter(rand((out_size,)))
        # 3. Set self.out_size to be out_size.
        self.out_size = out_size
       

    def forward(self, x: Tensor) -> Tensor:

        batch, in_size = x.shape
        # Ensure 2D input: (batch, in_size)
        x_flat = x.contiguous().view(batch, in_size)
        # TODO:
        # 计算输出
        # out = x_flat @ self.weights + self.bias
        #如果直接拿Parameter算，会因为类型不匹配导致前向传播报错。
        out = x_flat @ self.weights.value + self.bias.value
        return out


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
        # 使用Xavier初始化参数，防止数值过大
        
        fan_in = in_channels * kh * kw
        fan_out = out_channels * kh * kw
        scale = math.sqrt(2.0 / (fan_in + fan_out))
        self.weight = Parameter(rand((out_channels, in_channels, kh, kw)) * scale)
        # 用元组是为了和rand()定义一致，防止参数过多
        # 让张量先创建，再乘以标量，而不是在创建时直接乘。
        self.bias = Parameter(zeros(out_channels,)) #将偏置初始化为0,我自己导入了tensor_functions中的zeros函数
        # weight: (out_channels, in_channels, kh, kw)
        # bias: (out_channels,)
        

    def forward(self, x: Tensor) -> Tensor:
        # TODO:
        # compute conv2d with x and weight
        # .apply自动求导
        # 把stride，padding转成Tensor，进入计算图
        stride = tensor(list(self.stride), backend=x.backend)
        padding = tensor(list(self.padding), backend=x.backend)
        return Conv2d.apply(x, self.weight.value, self.bias.value, stride, padding)
        #这里用.apply()方法，但是我们发现Conv2d.apply()中貌似没有过这个方法，.apply来自于Function这个父类
        # 后面两个参数是hard code的步长和padding
        # .value是因为Parameter是对Tensor的包装，.apply()需要原始 Tensor
        
        # add bias
        
        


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
        tiles ,new_h, new_w = tile(x, self.kernel)
        # 2. Max over last dimension
        pooled = max(tiles,dim=4)
        # 3. Reshape back to image shape
        batch, channel = x.shape[0], x.shape[1]
        return pooled.view(batch, channel, new_h, new_w) 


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
        self.modules = modules
        for i, m in enumerate(modules):
            setattr(self, f"layer_{i}", m)
        

    def forward(self, x: Tensor) -> Tensor:
        # TODO: Pass input x through each module in self.modules sequentially.
        for m in self.modules:
            x = m(x)
        return x
        


# ==============================================================================
# Part 3: Activation Function
# ==============================================================================

class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        # TODO: ReLU
        return x.relu() # 不需要再用.apply大开自动求导，relu里面已经封装了.apply()
    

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
        max_val = max(predictions, dim=dim)
        shifted = predictions - max_val
        log_sum_exp = shifted.exp().sum(dim=dim).log()
        log_probs = shifted - log_sum_exp
        return -(targets * log_probs).sum(dim=dim).mean()
        
        
        # Cross entropy: -mean(sum(targets * log_probs, dim))
        
        

# End Task 2.3

