"""
完整的端到端训练循环（使用 minitorch 内置组件）
五步走：1. 取数据 2. 前向传播 3. 清零梯度 4. 反向传播 5. 优化器步进
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import time

from minitorch import Tensor
from minitorch.MNISTIterator import load_mnist, MNISTIterator
from minitorch.nn import Sequential, Linear, ReLU, CrossEntropyLoss
from minitorch.optim import SGD

# ========== 超参数（可直接修改）==========
LEARNING_RATE = 0.01
EPOCHS = 5
BATCH_SIZE = 64
HIDDEN_SIZE = 128
INPUT_SIZE = 28 * 28
OUTPUT_SIZE = 10
TRAIN_BATCHES = 100          # 每个 epoch 训练多少个 batch
VAL_BATCHES = 20             # 每个 epoch 验证多少个 batch
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
# ========================================

# 构建模型：两层全连接网络，使用 Sequential 容器
model = Sequential(
    Linear(INPUT_SIZE, HIDDEN_SIZE),
    ReLU(),
    Linear(HIDDEN_SIZE, OUTPUT_SIZE)
)

# 优化器和损失函数
optimizer = SGD(model.parameters(), lr=LEARNING_RATE)
loss_fn = CrossEntropyLoss()

# 加载 MNIST 数据
train_images, train_labels = load_mnist(data_dir=DATA_DIR, kind="train")
val_images, val_labels = load_mnist(data_dir=DATA_DIR, kind="test")

train_loader = MNISTIterator(train_images, train_labels, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = MNISTIterator(val_images,   val_labels,   batch_size=BATCH_SIZE, shuffle=False)

def train_epoch(model, loader, optimizer, loss_fn, num_batches):
    """训练一个 epoch，返回平均 loss"""
    total_loss = 0.0
    batch_count = 0

    for batch_idx, (images, labels) in enumerate(loader):
        if batch_idx >= num_batches:
            break

        # 1. 取数据（已是 Tensor 格式，无需再包装）
        # 2. 前向传播
        predictions = model(images)
        loss = loss_fn(predictions, labels)

        # 3. 清零梯度
        optimizer.zero_grad()

        # 4. 反向传播
        loss.backward()

        # 5. 优化器步进
        optimizer.step()

        loss_value = loss.item()
        total_loss += loss_value
        batch_count += 1

        if batch_idx % 10 == 0:
            print(f"  Batch {batch_idx}, Loss: {loss_value:.4f}")

    return total_loss / batch_count if batch_count > 0 else 0.0

def evaluate(model, loader, loss_fn, num_batches):
    """在验证集上计算平均 loss 和准确率"""
    total_loss = 0.0
    correct = 0
    total = 0
    batch_count = 0

    for batch_idx, (images, labels) in enumerate(loader):
        if batch_idx >= num_batches:
            break

        predictions = model(images)
        loss = loss_fn(predictions, labels)
        total_loss += loss.item()
        batch_count += 1

        # 计算准确率
        pred_np = predictions.to_numpy()
        label_np = labels.to_numpy()
        pred_class = pred_np.argmax(axis=1)
        true_class = label_np.argmax(axis=1)
        correct += (pred_class == true_class).sum()
        total += labels.shape[0]

    avg_loss = total_loss / batch_count if batch_count > 0 else 0.0
    accuracy = correct / total if total > 0 else 0.0
    return avg_loss, accuracy

# 主训练循环
print("开始训练...")
start_total = time.time()

for epoch in range(1, EPOCHS + 1):
    print(f"\nEpoch {epoch}/{EPOCHS}")
    epoch_start = time.time()

    train_loss = train_epoch(model, train_loader, optimizer, loss_fn, TRAIN_BATCHES)
    val_loss, val_acc = evaluate(model, val_loader, loss_fn, VAL_BATCHES)

    epoch_time = time.time() - epoch_start
    print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4%} | Time: {epoch_time:.2f}s")

total_time = time.time() - start_total
print(f"\n训练完成！总耗时：{total_time:.2f} 秒")