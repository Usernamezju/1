from minitorch import Conv2d, Linear, ReLU, MaxPool2d, Flatten, Sequential, Module


class MNISTModel(Module):
    # 继承Module，自动管理子模块和参数
    def __init__(self):
        super().__init__()
        # 参数定义
        self.input_h = 28  # 输入高度
        self.input_w = 28  # 输入宽度
        self.in_channels = 1  # 输入通道数
        self.conv1_filters = 32  # Conv1滤波器数
        self.conv1_kh = 5  # Conv1核高度
        self.conv1_kw = 5  # Conv1核宽度
        self.conv2_filters = 64  # Conv2滤波器数
        self.conv2_kh = 5  # Conv2核高度
        self.conv2_kw = 5  # Conv2核宽度
        self.pool_kernel_size = 2  # 池化核大小
        self.fc1_units = 128  # FC1隐藏单元数
        self.num_classes = 10  # 输出类数
        
        self.flatten_size = self._calculate_flatten_size() # 计算展平层大小，便于构建FC层
        
        self.model = Sequential(
            Conv2d(self.in_channels, self.conv1_filters, self.conv1_kh, self.conv1_kw),
            ReLU(),
            MaxPool2d(self.pool_kernel_size),
            Conv2d(self.conv1_filters, self.conv2_filters, self.conv2_kh, self.conv2_kw),
            ReLU(),
            MaxPool2d(self.pool_kernel_size),
            Flatten(),
            Linear(self.flatten_size, self.fc1_units),
            ReLU(),
            Linear(self.fc1_units, self.num_classes)
        )
    
    def _calculate_flatten_size(self):
        h, w = self.input_h, self.input_w
        h = h - self.conv1_kh + 1
        w = w - self.conv1_kw + 1
        h = h // self.pool_kernel_size
        w = w // self.pool_kernel_size
        h = h - self.conv2_kh + 1
        w = w - self.conv2_kw + 1
        h = h // self.pool_kernel_size
        w = w // self.pool_kernel_size
        return h * w * self.conv2_filters
    
    def forward(self, x):
        return self.model(x)