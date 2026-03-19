import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from minitorch.MNISTIterator import MNISTIterator, load_mnist
from minitorch.optim import SGD
from minitorch import CrossEntropyLoss
from model import MNISTModel

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
import time


def train_epoch(model, train_iterator, optimizer, loss_fn):
    total_loss = 0.0
    batch_count = 0
    
    for images, labels in train_iterator:
        predictions = model(images)
        loss = loss_fn(predictions, labels)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        batch_count += 1
        
        if batch_count % 10 == 0:
            print(f"Batch {batch_count}, Loss: {loss.item():.4f}")
    
    return total_loss / batch_count if batch_count > 0 else 0.0


def main():
    learning_rate = 0.01
    num_epochs = 5
    batch_size = 64
    
    model = MNISTModel()
    optimizer = SGD(model.parameters(), lr=learning_rate)
    loss_fn = CrossEntropyLoss()
    
    train_images, train_labels = load_mnist(data_dir=DATA_DIR, kind="train")
    train_iterator = MNISTIterator(train_images, train_labels, batch_size=batch_size)
    
    print("开始训练...")
    start_time = time.time()
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        model.train()
        train_loss = train_epoch(model, train_iterator, optimizer, loss_fn)
        print(f"Train Loss: {train_loss:.4f}")
    
    elapsed_time = time.time() - start_time
    print(f"训练完成！总耗时：{elapsed_time:.2f}秒")


if __name__ == "__main__":
    main()