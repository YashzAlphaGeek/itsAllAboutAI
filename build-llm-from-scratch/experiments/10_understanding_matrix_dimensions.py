
import torch

# ==================================================
# Experiment 10: Understanding Matrix Dimensions
# Architecture: 2 inputs -> 4 hidden neurons -> 1 output
# ==================================================

# STEP 1: Training data

x_train = torch.tensor([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=torch.float32)

y_train = torch.tensor([
    [0],
    [1],
    [1],
    [0]
], dtype=torch.float32)


# STEP 2: Initialise parameters

torch.manual_seed(42)

weights_hidden = (
    torch.randn(2, 4) * 0.5
).requires_grad_()

bias_hidden = torch.zeros(1, 4, requires_grad=True)

weights_output = (
    torch.randn(4, 1) * 0.5
).requires_grad_()

bias_output = torch.zeros(1, 1, requires_grad=True)


# STEP 3: Train the network

learning_rate = 1.0

for epoch in range(10000):

    weights_hidden.grad = None
    bias_hidden.grad = None
    weights_output.grad = None
    bias_output.grad = None

    # Forward propagation
    hidden_input = x_train @ weights_hidden + bias_hidden
    hidden_output = torch.tanh(hidden_input)

    output_input = hidden_output @ weights_output + bias_output
    predictions = torch.sigmoid(output_input)

    # Loss
    loss = torch.mean((predictions - y_train) ** 2)

    # Backpropagation
    loss.backward()

    # Update parameters
    with torch.no_grad():
        weights_hidden -= learning_rate * weights_hidden.grad
        bias_hidden -= learning_rate * bias_hidden.grad

        weights_output -= learning_rate * weights_output.grad
        bias_output -= learning_rate * bias_output.grad


# STEP 4: Inspect matrix dimensions

print("\n========== INPUT DATA ==========")
print("Input data:\n", x_train)
print("Input shape:", x_train.shape)

print("\n========== HIDDEN LAYER ==========")
print("Hidden weights:\n", weights_hidden)
print("Hidden weights shape:", weights_hidden.shape)

print("Hidden bias shape:", bias_hidden.shape)

print("Hidden input shape:", hidden_input.shape)
print("Hidden output shape:", hidden_output.shape)

print("\n========== OUTPUT LAYER ==========")
print("Output weights:\n", weights_output)
print("Output weights shape:", weights_output.shape)

print("Output bias shape:", bias_output.shape)

print("Output input shape:", output_input.shape)
print("Predictions shape:", predictions.shape)

print("\n========== FINAL PREDICTIONS ==========")

with torch.no_grad():
    print(torch.sigmoid(
        torch.tanh(x_train @ weights_hidden + bias_hidden)
        @ weights_output + bias_output
    ))
