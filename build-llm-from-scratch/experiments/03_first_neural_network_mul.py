import torch
import torch.nn as nn

torch.manual_seed(42)

# 1. Training examples - y = 3 * x
x = torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]])
y = torch.tensor([[3.0], [6.0], [9.0], [12.0], [15.0]])

# 2. Create the model
model = nn.Linear(1, 1)

# 3. Loss and optimizer
loss_function = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

# 4. Train the model
for epoch in range(1000):

    predictions = model(x)

    loss = loss_function(predictions, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 200 == 0:
        print(f"Epoch {epoch + 1}, Loss: {loss.item():.6f}")

# 5. Test the trained model
test_input = torch.tensor([[6.0]])

with torch.no_grad():
    prediction = model(test_input)

print("\nTest Input:", test_input.item())
print("\nPrediction:", prediction.item())
print("Expected:", 18.0)
print("\ny = 3 * x")
print("\nLearned weight:", model.weight.item())
print("Learned bias:", model.bias.item())