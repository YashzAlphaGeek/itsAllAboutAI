
import torch

# ==================================================
# Experiment 11: Manually Tracing Forward Propagation
# XOR Neural Network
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

for epoch in range(10000):

    weights_hidden.grad = None
    bias_hidden.grad = None
    weights_output.grad = None
    bias_output.grad = None

    hidden_input = x_train @ weights_hidden + bias_hidden
    hidden_output = torch.tanh(hidden_input)

    output_input = hidden_output @ weights_output + bias_output
    predictions = torch.sigmoid(output_input)

    loss = torch.mean((predictions - y_train) ** 2)

    loss.backward()

    with torch.no_grad():

        weights_hidden -= learning_rate * weights_hidden.grad
        bias_hidden -= learning_rate * bias_hidden.grad

        weights_output -= learning_rate * weights_output.grad
        bias_output -= learning_rate * bias_output.grad


# STEP 4: Select one input

selected_input = torch.tensor([0.0, 1.0])

print("\n========== STEP 1: INPUT ==========")
print("Input:", selected_input.tolist())


# STEP 5: Hidden layer calculation

with torch.no_grad():

    hidden_input = selected_input @ weights_hidden + bias_hidden

    print("\n========== STEP 2: HIDDEN INPUT ==========")

    for i in range(4):
        print(
            f"Neuron {i + 1}:",
            hidden_input[0, i].item()
        )

    # Apply tanh
    hidden_output = torch.tanh(hidden_input)

    print("\n========== STEP 3: HIDDEN ACTIVATIONS ==========")

    for i in range(4):
        print(
            f"Neuron {i + 1}:",
            hidden_output[0, i].item()
        )


# STEP 6: Output layer calculation

with torch.no_grad():

    output_input = hidden_output @ weights_output + bias_output

    print("\n========== STEP 4: OUTPUT INPUT ==========")
    print("Weighted sum:", output_input.item())

    prediction = torch.sigmoid(output_input)

    print("\n========== STEP 5: FINAL PREDICTION ==========")
    print("Prediction:", prediction.item())
    print("Expected:", 1.0)

    print(
        "Classification:",
        1 if prediction.item() >= 0.5 else 0
    )
