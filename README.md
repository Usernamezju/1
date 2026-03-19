
# Code files layout
```
Assignment_I/
├── minitorch/              # Core MiniTorch Python framework source code
├── project/                # Your code
├── src/                    # CUDA C++ source files
├── tensor_tests/           # Integration tests for tensor operations
├── compile_cuda.sh         # Shell script to compile CUDA kernels
├── requirements.txt        # Python dependencies
└── README.md               # This file
```
# Setup
## Environment
We highly recommend setting up a virtual environment to manage dependencies.( `uv`, `conda` .etc)

To install dependencies, run  
`pip install -r requirements.txt`

> NOTE: If you add extra dependencies, add them to requirements.txt!

## CUDA
To compile and run the CUDA kernels, ensure you have the CUDA Toolkit installed and accessible in your path.

Verify your CUDA installation:  
`nvcc --version`

# Usage
## compile_cuda.sh

Before running any tests or projects involving GPU acceleration, you must compile the CUDA source code into a shared library. We provide a shell script to handle directory creation and compilation flags automatically.

Use `nvcc` to compile source files ( `Assignment_I/src/EXAMPLE.cu` ) into shared objects ( `Assignment_I/minitorch/cuda_kernels/EXAMPLE.so` )

On Linux/macOS/WSL (Strongly recommended):  
```bash
chmod +x compile_cuda.sh
./compile_cuda.sh
```

## tensor tests
Testing implementation of tensor operations.

Run in folder Assignment_I/tensor_tests/  
`python3 -m pytest`

# assignment_i
# 1
# 1
