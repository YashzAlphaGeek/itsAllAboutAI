
import torch

# ==================================================
# Experiment 05: Manual Backpropagation
# Target equation: y = 4x + 3
# ==================================================

# STEP 1: Training data

x_train = torch.tensor([1, 2, 3, 4, 5], dtype=torch.float32)
y_train = torch.tensor([7, 11, 15, 19, 23], dtype=torch.float32)

# STEP 2: Initial parameters

torch.manual_seed(42)

weight = torch.randn(1)
bias = torch.randn(1)

learning_rate = 0.03

print("Initial weight:", weight.item())
print("Initial bias:", bias.item())


# STEP 3: Forward propagation

predictions = weight * x_train + bias

print("\nPredictions:", predictions.tolist())
print("Actual values:", y_train.tolist())


# STEP 4: Calculate errors

errors = predictions - y_train

print("\nErrors:", errors.tolist())


# STEP 5: Calculate loss

loss = torch.mean(errors ** 2)

print("\nLoss:", loss.item())


# STEP 6: Calculate gradients manually

N = len(x_train)

weight_gradient = (2 / N) * torch.sum(errors * x_train)

bias_gradient = (2 / N) * torch.sum(errors)

print("\nWeight gradient:", weight_gradient.item())
print("Bias gradient:", bias_gradient.item())


# STEP 7: Update weight and bias

new_weight = weight - learning_rate * weight_gradient
new_bias = bias - learning_rate * bias_gradient

print("\nUpdated weight:", new_weight.item())
print("Updated bias:", new_bias.item())


# STEP 8: Make a new prediction

test_input = torch.tensor(6.0)

new_prediction = new_weight * test_input + new_bias

print("\n========== RESULT ==========")
print("Test input:", test_input.item())
print("New prediction:", new_prediction.item())
print("Expected output:", 27.0)
