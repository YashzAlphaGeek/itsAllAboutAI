
import torch

# ============================================================
# Experiment 04: Understanding Backpropagation
# Goal: Teach a neuron to learn the equation y = 4x + 3
# ============================================================


# STEP 1: Prepare training data

# Input values
x_train = torch.tensor([1, 2, 3, 4, 5], dtype=torch.float32)

# Expected output values (y = 4x + 3)
y_train = torch.tensor([7, 11, 15, 19, 23], dtype=torch.float32)


# STEP 2: Initialise weight and bias

torch.manual_seed(42)

weight = torch.randn(1, requires_grad=True)
bias = torch.randn(1, requires_grad=True)

print("Initial weight:", weight.item())
print("Initial bias:", bias.item())


# STEP 3: Define learning rate

learning_rate = 0.03


# STEP 4: Training process

for epoch in range(1, 1001):

    # Clear gradients from the previous iteration
    weight.grad = None
    bias.grad = None

    # --------------------------------------------------------
    # A. FORWARD PROPAGATION
    # Neuron makes predictions
    # --------------------------------------------------------

    predictions = weight * x_train + bias

    # --------------------------------------------------------
    # B. LOSS CALCULATION
    # Measure the difference between prediction and actual value
    # --------------------------------------------------------

    loss = torch.mean((predictions - y_train) ** 2)

    # --------------------------------------------------------
    # C. BACKPROPAGATION
    # Calculate gradients for weight and bias
    # --------------------------------------------------------

    loss.backward()

    # Display details of the first learning step
    if epoch == 1:
        print("\n========== FIRST LEARNING STEP ==========")

        print("\nInput values:", x_train.tolist())
        print("Actual values:", y_train.tolist())
        print("Predictions:", predictions.detach().tolist())

        print("\nLoss:", loss.item())

        print("\nWeight gradient:", weight.grad.item())
        print("Bias gradient:", bias.grad.item())

    # --------------------------------------------------------
    # D. GRADIENT DESCENT
    # Update weight and bias using calculated gradients
    # --------------------------------------------------------

    with torch.no_grad():

        weight -= learning_rate * weight.grad
        bias -= learning_rate * bias.grad

    # Display training progress
    if epoch % 200 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.8f}")


# STEP 5: Test the trained neuron

test_input = torch.tensor(6.0)

with torch.no_grad():
    prediction = weight * test_input + bias


print("\n========== FINAL RESULTS ==========")

print("Learned weight:", weight.item())
print("Learned bias:", bias.item())

print("\nTest input:", test_input.item())
print("Predicted output:", prediction.item())
print("Expected output:", 27.0)
