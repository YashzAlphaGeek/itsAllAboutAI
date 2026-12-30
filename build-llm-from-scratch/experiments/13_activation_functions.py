
import torch

# Values to test
values = torch.tensor(
    [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
)

print("INPUT VALUES:")
print(values)

# ==========================================
# SIGMOID
# ==========================================

sigmoid_output = torch.sigmoid(values)

print("\n========== SIGMOID ==========")
print(sigmoid_output)

# ==========================================
# TANH
# ==========================================

tanh_output = torch.tanh(values)

print("\n========== TANH ==========")
print(tanh_output)

# ==========================================
# RELU
# ==========================================

relu_output = torch.relu(values)

print("\n========== RELU ==========")
print(relu_output)

# ==========================================
# COMPARE GRADIENTS
# ==========================================

print("\n========== ACTIVATION GRADIENTS ==========")

for name, activation in [
    ("Sigmoid", torch.sigmoid),
    ("Tanh", torch.tanh),
    ("ReLU", torch.relu)
]:
    x = torch.tensor(
        [ -2.0, -1.0, 0.0, 1.0, 2.0 ],
        requires_grad=True
    )

    output = activation(x)

    # Sum lets us calculate each output's gradient
    output.sum().backward()

    print(f"\n{name}")
    print("Output:", output.detach())
    print("Gradient:", x.grad)
