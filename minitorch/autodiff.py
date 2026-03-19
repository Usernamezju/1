from dataclasses import dataclass
from typing import Any, Iterable, List, Tuple

from typing_extensions import Protocol


def central_difference(f: Any, *vals: Any, arg: int = 0, epsilon: float = 1e-6) -> Any:
    r"""
    Computes an approximation to the derivative of `f` with respect to one arg.

    See :doc:`derivative` or https://en.wikipedia.org/wiki/Finite_difference for more details.

    Args:
        f : arbitrary function from n-scalar args to one value
        *vals : n-float values $x_0 \ldots x_{n-1}$
        arg : the number $i$ of the arg to compute the derivative
        epsilon : a small constant

    Returns:
        An approximation of $f'_i(x_0, \ldots, x_{n-1})$
    """
    vals1 = [v for v in vals]
    vals2 = [v for v in vals]
    vals1[arg] = vals1[arg] + epsilon
    vals2[arg] = vals2[arg] - epsilon
    delta = f(*vals1) - f(*vals2)
    return delta / (2 * epsilon)


variable_count = 1


class Variable(Protocol):
    def accumulate_derivative(self, x: Any) -> None:
        """
        Accumulates the derivative (gradient) for this Variable.

        Args:
            x (Any): The gradient value to be accumulated.
        """
        pass

    @property
    def unique_id(self) -> int:
        """
        Returns:
            int: The unique identifier of this Variable.
        """
        pass

    def is_leaf(self) -> bool:
        """
        Returns whether this Variable is a leaf node in the computation graph.

        Returns:
            bool: True if this Variable is a leaf node, False otherwise.
        """
        pass

    def is_constant(self) -> bool:
        """
        Returns whether this Variable represents a constant value.

        Returns:
            bool: True if this Variable is constant, False otherwise.
        """
        pass

    @property
    def parents(self) -> Iterable["Variable"]:
        """
        Returns the parent Variables of this Variable in the computation graph.

        Returns:
            Iterable[Variable]: The parent Variables of this Variable.
        """
        pass

    def chain_rule(self, d_output: Any) -> Iterable[Tuple["Variable", Any]]:
        """
        Implements the chain rule to compute the gradient contributions of this Variable.

        Args:
            d_output (Any): The gradient of the output with respect to the Variable.

        Returns:
            Iterable[Tuple[Variable, Any]]: An iterable of tuples, where each tuple
                contains a parent Variable and the corresponding gradient contribution.
        """
        pass


def topological_sort(variable: Variable) -> Iterable[Variable]:
    """
    Computes the topological order of the computation graph.

    Args:
        variable: The right-most variable

    Returns:
        Non-constant Variables in topological order starting from the right.
    """
    # BEGIN Task1.2
    # TODO:
    # 1. Ensure that you visit the computation graph in a post-order depth-first search.
    # 2. When the children nodes of the current node are already visited, the current node can then be visited.
    all_nodes = {}  #用字典查找的更快 
    in_degree = {} 

    def collect(var):
        # 已访问过或是常量就跳过
        if  var.unique_id in all_nodes or var.is_constant(): #这里是否var和var.unique_id都可以？
            return
        # 把当前节点存入all_nodes和in_degree
        all_nodes[var.unique_id] = var
        in_degree[var.unique_id] = 0
        
        # 如果不是叶节点，递归收集父节点
        if not var.is_leaf(): 
            for parent in var.parents:
                collect(parent) 

    collect(variable)

    # 统计每个节点的入度
    for var in all_nodes.values(): #为什么要.values()?
        if not var.is_leaf():
            for parent in var.parents: 

                if parent.unique_id in in_degree:
                    in_degree[parent.unique_id] += 1

    # Kahn算法
    # 入度为0的节点作为起点
    queue = [uid for uid, deg in in_degree.items() if deg == 0]
    order = []
    idx = 0  

    while idx < len(queue):
        uid = queue[idx]
        idx +=1  

        var = all_nodes[uid]
        order.append(var)  # 加入到序列中

        if not var.is_leaf():
            for parent in var.parents: 
                if parent.unique_id in in_degree:
                    in_degree[parent.unique_id] -= 1
                    # 入度为0说明所有子节点都处理完了
                    if in_degree[parent.unique_id] == 0:
                        queue.append(parent.unique_id)

    return order  
    # END Task1.2
    


def backpropagate(variable: Variable, deriv: Any) -> None:
    """
    Runs backpropagation on the computation graph in order to
    compute derivatives for the leave nodes.

    Args:
        variable: The right-most variable
        deriv  : Its derivative that we want to propagate backward to the leaves.

    No return. Should write its results to the derivative values of each leaf through `accumulate_derivative`.

    Hints:
        
    """
    # BEGIN Task1.2
    # Map from variable id to accumulated derivative tensor / value.
    grads: dict[int, Any] = {}
    # Initialize gradient at the output node.
    grads[variable.unique_id] = deriv
    # TODO: 
    # 1. Traverse nodes in topological order
    # 2. If the node is a leaf, the derivative should be accumulated
    # 3. Otherwise, the derivative should be propagated via chain rule
     # 排序
    for var in topological_sort(variable): 
        
        # 当前节点的梯度
        d = grads[var.unique_id]
        
        # 如果是叶节点
        if var.is_leaf(): 
            var.accumulate_derivative(d) 
        
        # 如果是非叶节点
        else:
            for parent, grad in var.chain_rule(d):  
                # 父节点是常量则跳过
                if parent.is_constant(): 
                    continue
                # 累加梯度
                if parent.unique_id in grads:  # 判断是否已有梯度
                    grads[parent.unique_id] += grad   # 累加
                else:
                    grads[parent.unique_id] = grad     # 赋值
                    #如何保证安全：先判断需要累加的梯度在字典中是否存在
    # END Task1.2


@dataclass
class Context:
    """
    Context class is used by `Function` to store information during the forward pass.
    """

    no_grad: bool = False
    saved_values: Tuple[Any, ...] = ()

    def save_for_backward(self, *values: Any) -> None:
        "Store the given `values` if they need to be used during backpropagation."
        if self.no_grad:
            return
        self.saved_values = values

    @property
    def saved_tensors(self) -> Tuple[Any, ...]:
        return self.saved_values
