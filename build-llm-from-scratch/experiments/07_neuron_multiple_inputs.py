
import torch

# ==================================================
# Experiment 07: Neuron with Multiple Inputs
# Target equation: y = 2*x1 + 3*x2 + 1
# ==================================================


# STEP 1: Prepare training data

# Each row represents [x1, x2]
x_train = torch.tensor([
    [1, 1],
    [2, 1],
    [1, 2],
    [2, 2],
    [3, 1],
    [1, 3]
], dtype=torch.float32)

# Expected outputs
y_train = torch.tensor(
    [6, 8, 9, 11, 10, 12],
    dtype=torch.float32
)


# STEP 2: Initialise weights and bias

torch.manual_seed(42)

weights = torch.randn(2, requires_grad=True)
bias = torch.randn(1, requires_grad=True)

print("Initial weights:", weights.detach().tolist())
print("Initial bias:", bias.item())


# STEP 3: Define learning rate

learning_rate = 0.05


# STEP 4: Training process

for epoch in range(1, 2001):

    # Clear previous gradients
    weights.grad = None
    bias.grad = None

    # FORWARD PROPAGATION
    predictions = x_train @ weights + bias

    # LOSS CALCULATION
    loss = torch.mean((predictions - y_train) ** 2)

    # BACKPROPAGATION
    loss.backward()

    # Display first learning step
    if epoch == 1:
        print("\n========== FIRST LEARNING STEP ==========")

        print("Predictions:", predictions.detach().tolist())
        print("Actual values:", y_train.tolist())
        print("Loss:", loss.item())

        print("Weight gradients:", weights.grad.tolist())
        print("Bias gradient:", bias.grad.item())

    # GRADIENT DESCENT
    with torch.no_grad():
        weights -= learning_rate * weights.grad
        bias -= learning_rate * bias.grad

    if epoch % 500 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.8f}")


# STEP 5: Test the trained neuron

test_input = torch.tensor([4, 2], dtype=torch.float32)

with torch.no_grad():
    prediction = test_input @ weights + bias


print("\n========== FINAL RESULTS ==========")

print("Learned weight 1:", weights[0].item())
print("Learned weight 2:", weights[1].item())
print("Learned bias:", bias.item())

print("\nTest input:", test_input.tolist())
print("Predicted output:", prediction.item())
print("Expected output:", 15.0)
