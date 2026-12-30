
import torch

print("===== TENSOR OPERATIONS =====")

# 1. Create two matrices
a = torch.tensor([
    [1, 2],
    [3, 4]
], dtype=torch.float32)

b = torch.tensor([
    [5, 6],
    [7, 8]
], dtype=torch.float32)

# 2. Element-wise addition
print("\nAddition:")
print(a + b)

# 3. Element-wise multiplication
print("\nElement-wise multiplication:")
print(a * b)

# 4. Matrix multiplication
print("\nMatrix multiplication:")
print(torch.matmul(a, b))

# 5. Move tensors to GPU
if torch.cuda.is_available():
    a_gpu = a.to("cuda")
    b_gpu = b.to("cuda")

    # Perform computation on GPU
    result_gpu = torch.matmul(a_gpu, b_gpu)

    print("\nGPU computation:")
    print(result_gpu)

    print("\nGPU device:", result_gpu.device)

    # Move result back to CPU
    result_cpu = result_gpu.cpu()

    print("\nResult moved back to CPU:")
    print(result_cpu)

# 6. Check tensor shapes
print("\nTensor shapes:")
print("A:", a.shape)
print("B:", b.shape)
print("Result:", torch.matmul(a, b).shape)
