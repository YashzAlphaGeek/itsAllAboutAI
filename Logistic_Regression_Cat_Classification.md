# Logistic Regression and 2-Layer Neural Network for Classification

Logistic regression model and a 2-layer neural network from scratch in **Python** using **NumPy**, designed to classify images (e.g., cats vs non-cats). The exercises cover fundamental concepts in deep learning, including forward and backward propagation, gradient descent, vectorization, and activation functions.

---

## Table of Contents

* [Project Overview](#project-overview)
* [Key Equations](#key-equations)
* [Functionality](#functionality)
* [Data Preprocessing](#data-preprocessing)
* [Implementation Details](#implementation-details)
* [How to Use](#how-to-use)
* [Results](#results)

---

## Project Overview

The goal of this project is to train a classifier that predicts whether a given image contains a cat (1) or not (0).
We implemented **logistic regression** first, then extended to a **2-layer neural network**:

* Input layer (`n_x`): number of features (flattened image pixels)
* Hidden layer (`n_h`): 4 neurons, tanh activation
* Output layer (`n_y`): 1 neuron, sigmoid activation

The model is trained using **gradient descent** with vectorized operations for efficiency.

---

## Key Equations

### 1. Sigmoid Activation

Maps any real value to [0,1], used for probability prediction:

```
σ(z) = 1 / (1 + e^(-z))
```

### 2. Forward Propagation (Logistic Regression)

```
A = σ(W^T X + b)
```

### 3. Cost Function (Logistic Loss / Cross-Entropy)

```
J(W, b) = -(1/m) Σ [y(i) log A(i) + (1 - y(i)) log (1 - A(i))]
```

### 4. Gradients (Derivatives w.r.t Parameters)

```
dW = (1/m) X (A - Y)^T
db = (1/m) Σ (A - Y)
```

### 5. Gradient Descent Update

```
W := W - α * dW
b := b - α * db
```

Where α is the learning rate.

---

## Functionality

* `sigmoid(z)` – Computes the sigmoid of a scalar, vector, or matrix
* `sigmoid_derivative(x)` – Computes the gradient of the sigmoid function
* `image2vector(image)` – Flattens a 3D image array into a 2D column vector
* `normalize_rows(x)` – Normalizes rows of a matrix to unit length
* `softmax(x)` – Computes softmax probabilities for multi-class vectors
* `L1(yhat, y)` and `L2(yhat, y)` – Compute L1 and L2 loss
* `initialize_with_zeros(dim)` – Initialize weights and bias to zeros
* `propagate(w, b, X, Y)` – Forward and backward propagation for logistic regression
* `optimize(w, b, X, Y)` – Performs gradient descent for multiple iterations
* `predict(w, b, X)` – Predicts labels using learned parameters
* `model(X_train, Y_train, X_test, Y_test)` – Full pipeline for logistic regression
* `layer_sizes(X, Y)` – Returns input, hidden, and output layer sizes
* `initialize_parameters(n_x, n_h, n_y)` – Random initialization for 2-layer network
* `forward_propagation(X, parameters)` – Computes activations for a 2-layer network
* `compute_cost(A2, Y)` – Cross-entropy cost function for 2-layer network
* `backward_propagation(parameters, cache, X, Y)` – Computes gradients for a 2-layer network
* `update_parameters(parameters, grads, learning_rate)` – Updates weights and biases
* `nn_model(X, Y, n_h, num_iterations)` – Full 2-layer neural network model
* `predict(parameters, X)` – Predicts outputs from the 2-layer network

---

## Data Preprocessing

1. **Flatten Images:**  Each image of shape `(num_px, num_px, 3)` is flattened to `(num_px*num_px*3, 1)`.
2. **Normalize Features:** Pixel values are scaled to `[0, 1]`: `X = X / 255`
3. **Training/Test Split:** Data is divided into training and test sets.

---

## Implementation Details

* Vectorized operations are used for efficient computation.
* Forward propagation calculates predictions.
* Cost function evaluates model performance.
* Backward propagation computes gradients.
* Gradient descent updates parameters.
* Predictions are obtained by thresholding sigmoid outputs at 0.5.
* Accuracy is computed as: `Accuracy = 100 - mean(|Y_pred - Y_true|) * 100`

---

## How to Use

```python
# Train logistic regression model
d = model(X_train, Y_train, X_test, Y_test,
          num_iterations=2000,
          learning_rate=0.005,
          print_cost=True)

# View test accuracy
print("Test Accuracy: {} %".format(
    100 - np.mean(np.abs(d["Y_prediction_test"] - Y_test)) * 100))

# Predict new images
Y_new_pred = predict(d["w"], d["b"], X_new)
```

For 2-layer neural network:

```python
# Train 2-layer neural network
parameters = nn_model(X_train, Y_train, n_h=4, num_iterations=10000, print_cost=True)

# Predict training and test sets
predictions_train = predict(parameters, X_train)
predictions_test = predict(parameters, X_test)
```

---