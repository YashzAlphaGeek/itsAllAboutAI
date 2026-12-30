
import torch

# ==========================================
# STEP 1: INPUT AND EXPECTED OUTPUT
# ==========================================

x = torch.tensor(1.0)
target = torch.tensor(1.0)

# ==========================================
# STEP 2: INITIAL PARAMETERS
# ==========================================

w1 = torch.tensor(0.5, requires_grad=True)
b1 = torch.tensor(0.0, requires_grad=True)

w2 = torch.tensor(0.8, requires_grad=True)
b2 = torch.tensor(0.0, requires_grad=True)

# ==========================================
# STEP 3: FORWARD PROPAGATION
# ==========================================

# Hidden layer
z1 = w1 * x + b1
a1 = torch.sigmoid(z1)

# Output layer
z2 = w2 * a1 + b2
prediction = torch.sigmoid(z2)

# Loss
loss = (prediction - target) ** 2

print("========== FORWARD PROPAGATION ==========")

print("Input:", x.item())
print("Hidden weighted sum:", z1.item())
print("Hidden activation:", a1.item())

print("Output weighted sum:", z2.item())
print("Final prediction:", prediction.item())
print("Expected output:", target.item())
print("Loss:", loss.item())

# ==========================================
# STEP 4: BACKPROPAGATION USING AUTOGRAD
# ==========================================

loss.backward()

print("\n========== AUTOGRAD GRADIENTS ==========")

print("Output weight gradient:", w2.grad.item())
print("Output bias gradient:", b2.grad.item())

print("Hidden weight gradient:", w1.grad.item())
print("Hidden bias gradient:", b1.grad.item())

# ==========================================
# STEP 5: MANUAL CHAIN RULE
# ==========================================

# Derivative of loss with respect to prediction
d_loss_d_prediction = 2 * (prediction.item() - target.item())

# Sigmoid derivative at output
output_sigmoid_derivative = (
    prediction.item() * (1 - prediction.item())
)

# Gradient arriving at output weighted sum
delta2 = d_loss_d_prediction * output_sigmoid_derivative

# Output layer gradients
manual_w2_gradient = delta2 * a1.item()
manual_b2_gradient = delta2

# Gradient travelling backwards into hidden activation
d_loss_d_a1 = delta2 * w2.item()

# Sigmoid derivative at hidden layer
hidden_sigmoid_derivative = (
    a1.item() * (1 - a1.item())
)

# Gradient arriving at hidden weighted sum
delta1 = d_loss_d_a1 * hidden_sigmoid_derivative

# Hidden layer gradients
manual_w1_gradient = delta1 * x.item()
manual_b1_gradient = delta1

print("\n========== MANUAL CHAIN RULE ==========")

print("Loss gradient:", d_loss_d_prediction)
print("Output delta:", delta2)
print("Gradient passed to hidden activation:", d_loss_d_a1)
print("Hidden delta:", delta1)

print("\nManual output weight gradient:", manual_w2_gradient)
print("Manual output bias gradient:", manual_b2_gradient)

print("Manual hidden weight gradient:", manual_w1_gradient)
print("Manual hidden bias gradient:", manual_b1_gradient)

# ==========================================
# STEP 6: VERIFY THE RESULTS
# ==========================================

print("\n========== GRADIENT VERIFICATION ==========")

print(
    "Output weight matches:",
    torch.isclose(
        w2.grad,
        torch.tensor(manual_w2_gradient)
    ).item()
)

print(
    "Hidden weight matches:",
    torch.isclose(
        w1.grad,
        torch.tensor(manual_w1_gradient)
    ).item()
)
