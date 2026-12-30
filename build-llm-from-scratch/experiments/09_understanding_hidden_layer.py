
import torch

# ==================================================
# Experiment 09: Understanding Hidden Layer Activations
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


# STEP 2: Initialise network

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

for epoch in range(1, 10001):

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


# STEP 4: Inspect hidden layer

with torch.no_grad():

    hidden_input = x_train @ weights_hidden + bias_hidden

    hidden_output = torch.tanh(hidden_input)

    output_input = hidden_output @ weights_output + bias_output

    predictions = torch.sigmoid(output_input)


print("\n========== HIDDEN LAYER ANALYSIS ==========")

for i in range(len(x_train)):

    print("\nInput:", x_train[i].tolist())

    print("Hidden layer input:", hidden_input[i].tolist())

    print("Hidden layer output:", hidden_output[i].tolist())

    print("Final prediction:", predictions[i].item())

    print("Expected output:", y_train[i].item())


# STEP 5: Display learned parameters

print("\n========== LEARNED PARAMETERS ==========")

print("Hidden weights:\n", weights_hidden)
print("Hidden bias:\n", bias_hidden)

print("Output weights:\n", weights_output)
print("Output bias:\n", bias_output)
