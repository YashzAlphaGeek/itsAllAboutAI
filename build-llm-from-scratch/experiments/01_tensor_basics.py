
import torch

print("===================================")
print("  FIRST PYTORCH TENSOR EXPERIMENT")
print("===================================")

# 1. Create a scalar (0D tensor)
scalar = torch.tensor(5)

# 2. Create a vector (1D tensor)
vector = torch.tensor([1, 2, 3, 4])

# 3. Create a matrix (2D tensor)
matrix = torch.tensor([
    [1, 2],
    [3, 4]
])

# 4. Create a 3D tensor
tensor_3d = torch.tensor([
    [[1, 2], [3, 4]],
    [[5, 6], [7, 8]]
])

print("\nScalar:")
print(scalar)

print("\nVector:")
print(vector)

print("\nMatrix:")
print(matrix)

print("\n3D Tensor:")
print(tensor_3d)

# 5. Inspect tensor properties
print("\n--- Tensor Properties ---")

print("Matrix shape:", matrix.shape)
print("Matrix dimensions:", matrix.ndim)
print("Matrix data type:", matrix.dtype)

# 6. Matrix multiplication
a = torch.tensor([
    [1, 2],
    [3, 4]
], dtype=torch.float32)

b = torch.tensor([
    [5, 6],
    [7, 8]
], dtype=torch.float32)

result = torch.matmul(a, b)

print("\n--- Matrix Multiplication ---")
print(result)

# 7. Create a tensor on the GPU
if torch.cuda.is_available():
    gpu_tensor = torch.tensor(
        [1, 2, 3, 4],
        device="cuda"
    )

    print("\n--- GPU Experiment ---")
    print("GPU:", torch.cuda.get_device_name(0))
    print("Tensor:", gpu_tensor)
    print("Device:", gpu_tensor.device)

else:
    print("CUDA GPU not available.")
