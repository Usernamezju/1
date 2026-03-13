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
        raise NotImplementedError("SGD zero_graad not implemented")

    def step(self) -> None:
        """
        Perform a single optimization step to update model parameters.

        This method iterates through all parameters and, for each parameter with a
        valid gradient, subtracts the learning-rate–scaled gradient from the
        current parameter value. Both scalar parameters (with `derivative`) and
        tensor parameters (with `grad`) are supported.
        """
        # TODO: implement the logic above
        raise NotImplementedError("SGD step not implemented")
    
    def _print(self) -> None:
        for param in self.parameters:
            if param.value is None:
                continue
            print(param.value.shape)
            print(param.value.grad)
