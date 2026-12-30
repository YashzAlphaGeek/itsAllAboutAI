
import torch

# ==================================================
# Experiment 06: Understanding PyTorch Autograd
# Target equation: y = 4x + 3
# ==================================================

# STEP 1: Training data

x_train = torch.tensor([1, 2, 3, 4, 5], dtype=torch.float32)
y_train = torch.tensor([7, 11, 15, 19, 23], dtype=torch.float32)


# STEP 2: Initialise parameters

torch.manual_seed(42)

weight = torch.randn(1, requires_grad=True)
bias = torch.randn(1, requires_grad=True)

print("Initial weight:", weight.item())
print("Initial bias:", bias.item())


# STEP 3: Forward propagation

predictions = weight * x_train + bias

print("\nPredictions:", predictions.detach().tolist())


# STEP 4: Calculate loss

loss = torch.mean((predictions - y_train) ** 2)

print("\nLoss:", loss.item())


# STEP 5: Calculate gradients manually

errors = predictions.detach() - y_train

N = len(x_train)

manual_weight_gradient = (2 / N) * torch.sum(errors * x_train)

manual_bias_gradient = (2 / N) * torch.sum(errors)


# STEP 6: Calculate gradients using PyTorch

loss.backward()

autograd_weight_gradient = weight.grad.item()
autograd_bias_gradient = bias.grad.item()


# STEP 7: Compare both methods

print("\n========== GRADIENT COMPARISON ==========")

print("\nWeight gradient:")
print("Manual calculation:", manual_weight_gradient.item())
print("PyTorch Autograd:", autograd_weight_gradient)

print("\nBias gradient:")
print("Manual calculation:", manual_bias_gradient.item())
print("PyTorch Autograd:", autograd_bias_gradient)


# STEP 8: Verify results

print("\n========== VERIFICATION ==========")

print(
    "Weight gradients match:",
    torch.allclose(
        manual_weight_gradient,
        weight.grad.detach()
    )
)

print(
    "Bias gradients match:",
    torch.allclose(
        manual_bias_gradient,
        bias.grad.detach()
    )
)
