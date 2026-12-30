
import torch

# ==================================================
# Experiment 08: Multiple Neurons and Hidden Layer
# Goal: Learn the XOR problem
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


# STEP 2: Initialise network parameters

torch.manual_seed(42)

# Input layer -> Hidden layer
weights_hidden = (
    torch.randn(2, 4) * 0.5
).requires_grad_()

bias_hidden = torch.zeros(1, 4, requires_grad=True)

# Hidden layer -> Output layer
weights_output = (
    torch.randn(4, 1) * 0.5
).requires_grad_()

bias_output = torch.zeros(1, 1, requires_grad=True)


# STEP 3: Define learning rate

learning_rate = 1.0


# STEP 4: Training

for epoch in range(1, 10001):

    # Clear previous gradients
    weights_hidden.grad = None
    bias_hidden.grad = None
    weights_output.grad = None
    bias_output.grad = None

    # FORWARD PROPAGATION

    # Input -> Hidden layer
    hidden_input = x_train @ weights_hidden + bias_hidden

    hidden_output = torch.tanh(hidden_input)

    # Hidden layer -> Output layer
    output_input = hidden_output @ weights_output + bias_output

    predictions = torch.sigmoid(output_input)

    # LOSS CALCULATION
    loss = torch.mean((predictions - y_train) ** 2)

    # BACKPROPAGATION
    loss.backward()

    # GRADIENT DESCENT
    with torch.no_grad():

        weights_hidden -= learning_rate * weights_hidden.grad
        bias_hidden -= learning_rate * bias_hidden.grad

        weights_output -= learning_rate * weights_output.grad
        bias_output -= learning_rate * bias_output.grad

    if epoch % 2000 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.8f}")


# STEP 5: Test the trained network

with torch.no_grad():

    hidden_output = torch.tanh(
        x_train @ weights_hidden + bias_hidden
    )

    predictions = torch.sigmoid(
        hidden_output @ weights_output + bias_output
    )

print("\n========== XOR PREDICTIONS ==========")

for i in range(len(x_train)):

    print(
        f"Input: {x_train[i].tolist()} | "
        f"Prediction: {predictions[i].item():.4f} | "
        f"Expected: {y_train[i].item():.0f}"
    )
