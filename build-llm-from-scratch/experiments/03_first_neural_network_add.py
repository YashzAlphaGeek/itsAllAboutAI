
import torch
import torch.nn as nn

# Reproducibility
torch.manual_seed(42)

# Training data
x = torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]])
y = torch.tensor([[3.0], [5.0], [7.0], [9.0], [11.0]])

# Simple neural network: one input, one output
model = nn.Linear(1, 1)

# Loss function and optimizer
loss_function = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

print("Initial weight:", model.weight.item())
print("Initial bias:", model.bias.item())

# Training
for epoch in range(1000):

    # Forward propagation
    predictions = model(x)

    # Calculate prediction error
    loss = loss_function(predictions, y)

    # Reset old gradients
    optimizer.zero_grad()

    # Backpropagation
    loss.backward()

    # Update weights and bias
    optimizer.step()

    if (epoch + 1) % 200 == 0:
        print(f"Epoch {epoch + 1}, Loss: {loss.item():.6f}")

# Final learned parameters
print("\nFinal weight:", model.weight.item())
print("Final bias:", model.bias.item())

# Test the trained model
test_input = torch.tensor([[6.0]])

with torch.no_grad():
    prediction = model(test_input)
print("\ny = 2x+1")
print("\nInput:", test_input.item())
print("Predicted output:", prediction.item())
print("Expected output:", 13.0)
