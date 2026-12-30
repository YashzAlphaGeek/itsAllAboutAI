
import torch

# 1. Prepare training data
# Target equation: y = 4x + 3

x_train = torch.tensor([1, 2, 3, 4, 5], dtype=torch.float32)
y_train = torch.tensor([7, 11, 15, 19, 23], dtype=torch.float32)

# 2. Initialise weight and bias randomly
torch.manual_seed(42)

weight = torch.randn(1, requires_grad=True)
bias = torch.randn(1, requires_grad=True)

print("Initial weight:", weight.item())
print("Initial bias:", bias.item())

# 3. Define learning rate
learning_rate = 0.03

# 4. Training process
for epoch in range(1, 1001):

    # Clear previous gradients
    weight.grad = None
    bias.grad = None

    # FORWARD PROPAGATION
    predictions = weight * x_train + bias

    # Calculate loss
    loss = torch.mean((predictions - y_train) ** 2)

    # BACKPROPAGATION
    loss.backward()

    # Display the first learning step
    if epoch == 1:
        print("\n--- First Learning Step ---")
        print("Predictions:", predictions.detach().tolist())
        print("Actual values:", y_train.tolist())
        print("Loss:", loss.item())
        print("Weight gradient:", weight.grad.item())
        print("Bias gradient:", bias.grad.item())

    # GRADIENT DESCENT
    with torch.no_grad():
        weight -= learning_rate * weight.grad
        bias -= learning_rate * bias.grad

    if epoch % 200 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.8f}")

# 5. Test the trained model
test_input = torch.tensor(6.0)

with torch.no_grad():
    prediction = weight * test_input + bias

print("\n--- Final Results ---")
print("Learned weight:", weight.item())
print("Learned bias:", bias.item())

print("\nTest input:", test_input.item())
print("Predicted output:", prediction.item())
print("Expected output:", 27.0)
