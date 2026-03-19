"""
完整的端到端训练循环
五步走：1. 取数据 2. 前向传播 3. 清零梯度 4. 反向传播 5. 优化器步进
"""

from minitorch import Tensor
from minitorch.datasets import MNISTDataset
from minitorch import MNISTIterator
from minitorch.optim import SGD
import time


class SimpleNetwork:
    """简单的神经网络模型"""
    def __init__(self, input_size=784, hidden_size=128, output_size=10):
        self.W1 = Tensor.random(input_size, hidden_size, requires_grad=True)
        self.b1 = Tensor.zeros(hidden_size, requires_grad=True)
        self.W2 = Tensor.random(hidden_size, output_size, requires_grad=True)
        self.b2 = Tensor.zeros(output_size, requires_grad=True)
        
    def forward(self, x):
        # 第一层：线性变换 + ReLU
        h = x.matmul(self.W1)
        h = h + self.b1
        h = h.relu()
        
        # 第二层：线性变换
        out = h.matmul(self.W2)
        out = out + self.b2
        return out
    
    def parameters(self):
        return [self.W1, self.b1, self.W2, self.b2]


def train_epoch(model, train_iterator, optimizer, num_batches=100):
    """
    训练一个epoch
    
    Args:
        model: 神经网络模型
        train_iterator: 数据迭代器
        optimizer: 优化器
        num_batches: 训练的batch数量
    
    Returns:
        平均loss
    """
    total_loss = 0.0
    batch_count = 0
    
    for batch_idx in range(num_batches):
        # 第1步：取数据（Batch）
        batch_data = train_iterator.next()
        if batch_data is None:
            break
        
        images, labels = batch_data
        images = Tensor(images)
        labels = Tensor(labels)
        
        # 第2步：前向传播（Forward Pass）
        predictions = model.forward(images)
        
        # 计算loss（这里用简单的MSE loss作为示例）
        loss = ((predictions - labels) ** 2).sum() / len(labels)
        
        # 第3步：清零梯度（Zero Grad）
        optimizer.zero_grad()
        
        # 第4步：反向传播（Backward Pass）
        loss.backward()
        
        # 第5步：优化器步进（Optimizer Step）
        optimizer.step()
        
        total_loss += loss.data
        batch_count += 1
        
        if batch_idx % 10 == 0:
            print(f"Batch {batch_idx}, Loss: {loss.data:.4f}")
    
    return total_loss / batch_count if batch_count > 0 else 0.0


def evaluate(model, val_iterator, num_batches=100):
    """
    评估模型
    
    Args:
        model: 神经网络模型
        val_iterator: 验证数据迭代器
        num_batches: 评估的batch数量
    
    Returns:
        平均loss和准确率
    """
    total_loss = 0.0
    correct = 0
    total = 0
    batch_count = 0
    
    for batch_idx in range(num_batches):
        batch_data = val_iterator.next()
        if batch_data is None:
            break
        
        images, labels = batch_data
        images = Tensor(images)
        labels = Tensor(labels)
        
        # 前向传播
        predictions = model.forward(images)
        loss = ((predictions - labels) ** 2).sum() / len(labels)
        
        total_loss += loss.data
        batch_count += 1
        total += len(labels)
    
    return total_loss / batch_count if batch_count > 0 else 0.0


def main():
    """主训练循环"""
    # 超参数
    learning_rate = 0.01
    num_epochs = 5
    batch_size = 64
    
    # 初始化模型和优化器
    model = SimpleNetwork(input_size=784, hidden_size=128, output_size=10)
    optimizer = SGD(model.parameters(), lr=learning_rate)
    
    # 加载数据（需要根据实际路径修改）
    # train_data = MNISTDataset(train=True)
    # train_iterator = MNISTIterator(train_data, batch_size=batch_size)
    
    print("开始训练...")
    start_time = time.time()
    
    # 训练循环
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        
        # 训练
        # train_loss = train_epoch(model, train_iterator, optimizer, num_batches=100)
        # print(f"Train Loss: {train_loss:.4f}")
        
        # 验证
        # val_loss = evaluate(model, val_iterator, num_batches=20)
        # print(f"Val Loss: {val_loss:.4f}")
    
    elapsed_time = time.time() - start_time
    print(f"\n训练完成！总耗时：{elapsed_time:.2f}秒")


if __name__ == "__main__":
    main()