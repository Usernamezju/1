from typing import Sequence

from .module import Parameter
import math

class Optimizer:
    def __init__(self, parameters: Sequence[Parameter]):
        self.parameters = parameters

# Begin Task 2.4
class SGD(Optimizer):
    def __init__(self, parameters: Sequence[Parameter], lr: float = 1.0):
        super().__init__(parameters)
        self.lr = lr

    def zero_grad(self) -> None:
        """
        Zero out the gradients of all parameters.
        This method iterates through all parameters and clears their gradient
        information by setting both the 'derivative' and 'grad' attributes to None.
        This is typically called before a backward pass to ensure gradients from
        previous iterations do not accumulate.
        Returns:
            None
        """
        # TODO: implement the logic above
        # 参数梯度清零
        def zero_grad(self) -> None:
            for param in self.parameters:
                # None没有梯度，则跳过
                if param.value is None:
                    continue
                param.value.derivative = None
                param.value.grad = None
        
        

    def step(self) -> None:
        """
        Perform a single optimization step to update model parameters.

        This method iterates through all parameters and, for each parameter with a
        valid gradient, subtracts the learning-rate–scaled gradient from the
        current parameter value. Both scalar parameters (with `derivative`) and
        tensor parameters (with `grad`) are supported.
        """
        # TODO: implement the logic above
        for param in self.parameters:
            # 判断值是否存在，如果值为None，它就没有derivative属性
            if param.value is None:
                continue
            if param.value.derivative is not None:
                param.value = param.value - self.lr * param.value.derivative
            if param.value.grad is not None:
                param.value = param.value - self.lr * param.value.grad
            
            
        raise NotImplementedError("SGD step not implemented")
    
    def _print(self) -> None:
        for param in self.parameters:
            if param.value is None:
                continue
            print(param.value.shape)
            print(param.value.grad)
