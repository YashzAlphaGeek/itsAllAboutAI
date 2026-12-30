# Learning Roadmap and Progress
## From Simple Equations to a Small GPT-Style Language Model

**Project:** `01-LLM-From-Scratch`  
**Purpose:** Record the learning path, completed experiments, current position, and next steps.  
**Last updated:** December 2026

---

## 1. Why This Learning Roadmap Exists

The project objective is to build a small GPT-style language model from scratch using Python and PyTorch.

The original plan includes tokenization, embeddings, Transformer architecture, training, inference, and evaluation. Before implementing those components, we need to understand the neural-network mechanics that make them work.

We therefore began with a simple equation and progressively built up the concepts.

**Core learning principle: Understand each component by implementing it, observing its output, and tracing the mathematics.**

This document connects the original project plan to the experiments completed so far.

## 2. The Learning Journey So Far

### Step 1 — One equation and one input

We started with:

$$
y = 2x + 1
$$

The objective was to make a model learn the relationship rather than explicitly provide the correct parameters.

We introduced the general neuron equation:

$$
\hat{y} = wx + b
$$

Where:

- $x$: input
- $w$: weight
- $b$: bias
- $\hat{y}$: prediction

For $y = 2x + 1$, the expected learned parameters are weight 2 and bias 1. We also tried $y = 3x$, where the expected weight is 3 and bias is 0.

**Key learning:** A simple neuron uses a weight and bias to transform an input into a prediction.

### Step 2 — Forward propagation

The neuron multiplies the input by its weight, adds its bias, and produces a prediction:

$$
\hat{y} = wx + b
$$

This calculation is called forward propagation.

### Step 3 — Loss

A prediction must be compared with the expected answer.

For one example, we used squared error:

$$
\text{Loss} = (\hat{y} - y)^2
$$

For a batch of examples, we used mean squared error:

$$
\text{MSE} = \frac{1}{N} \sum_{i=1}^{N} (\hat{y}_i - y_i)^2
$$

**Key learning:** Changing a weight or bias changes the prediction. The difference between prediction and actual output determines the loss.

### Step 4 — Backpropagation, gradients, and gradient descent

Backpropagation calculates how the loss changes with respect to model parameters:

$$
\frac{\partial \text{Loss}}{\partial w} \qquad \frac{\partial \text{Loss}}{\partial b}
$$

These derivatives are gradients.

Gradient descent uses the gradients to update parameters:

$$
w_{new} = w_{old} - lr \cdot \frac{\partial \text{Loss}}{\partial w}
$$

$$
b_{new} = b_{old} - lr \cdot \frac{\partial \text{Loss}}{\partial b}
$$

Where $lr$ is the learning rate.

**Important distinction:**

- Backpropagation calculates gradients.
- Gradient descent uses gradients to update parameters.

### Step 5 — Manual gradients and PyTorch Autograd

We calculated gradients manually for a simple linear neuron and compared the results with PyTorch.

The important PyTorch operation was:

```python
loss.backward()
```

We verified that the manual weight and bias gradients matched the gradients calculated by PyTorch Autograd.

**Key learning:** Autograd tracks mathematical operations and calculates derivatives automatically.

### Step 6 — Two inputs and one neuron

We expanded from one input:

$$
y = 2x + 1
$$

to two inputs:

$$
y = 2x_1 + 3x_2 + 1
$$

The general form became:

$$
\hat{y} = w_1 x_1 + w_2 x_2 + b
$$

The neuron now has two weights and one bias.

**Key learning:** Each input feature has its own weight, and the neuron combines their weighted contributions.

### Step 7 — Multiple neurons and a hidden layer

We introduced the XOR problem:

| Input 1 | Input 2 | Expected output |
|---|---|---|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

A single linear neuron cannot learn this relationship.

We introduced a network with:

- 2 input features
- 4 hidden neurons
- 1 output neuron

We used `tanh` in the hidden layer and `sigmoid` in the output layer. The network successfully learned the XOR mapping.

**Key learning:** Multiple neurons and nonlinear activation functions allow a network to learn relationships that a single linear neuron cannot represent.

### Step 8 — Understanding hidden-layer activations

The hidden layer first calculates:

$$
H_{input} = X W_h + b_h
$$

Then applies tanh:

$$
H_{output} = \tanh(H_{input})
$$

For input `[0, 1]`, the hidden activations were approximately:

```text
[-0.9992, 0.7392, 0.9682, 0.7545]
```

The output layer combines these values to produce the final prediction.

**Key learning:** A hidden layer transforms the original input into learned intermediate representations. Individual hidden neurons should not automatically be interpreted as having simple human-readable roles.

### Step 9 — Matrix dimensions

We inspected the shapes of the tensors used by the XOR network.

| Component | Shape | Meaning |
|---|---|---|
| Input data | (4, 2) | 4 examples, 2 features |
| Hidden weights | (2, 4) | 2 inputs, 4 hidden neurons |
| Hidden bias | (1, 4) | 4 hidden biases |
| Hidden output | (4, 4) | 4 examples, 4 activations |
| Output weights | (4, 1) | 4 hidden neurons, 1 output |
| Output bias | (1, 1) | 1 output bias |
| Predictions | (4, 1) | 4 predictions |

The matrix multiplications are:

$$
(4 \times 2)(2 \times 4) = (4 \times 4)
$$

$$
(4 \times 4)(4 \times 1) = (4 \times 1)
$$

**Key learning:** Matrix dimensions describe how information moves between layers and how multiple examples can be processed together.

### Step 10 — Manually tracing forward propagation

We selected one XOR input:

```text
[0.0, 1.0]
```

We traced it through the complete trained network.

**Hidden-layer weighted sums:**

```text
Neuron 1: -3.9065
Neuron 2:  0.9487
Neuron 3:  2.0634
Neuron 4:  0.9834
```

**Hidden-layer activations after tanh:**

```text
Neuron 1: -0.9992
Neuron 2:  0.7392
Neuron 3:  0.9682
Neuron 4:  0.7545
```

**Output-layer weighted sum:**

```text
5.0445
```

**Final sigmoid prediction:**

```text
Prediction: 0.993596673
Expected: 1.0
Classification: 1
```

**Key learning:** We can now follow the numerical flow from input, through the hidden layer, to the final prediction.

## 3. Experiment Tracking

| Experiment | Topic | Status |
|---|---|---|
| 03 | First neural network: $y = 2x + 1$ | Complete |
| 03 variant | Learning $y = 3x$ | Complete |
| 04 | Backpropagation fundamentals | Complete |
| 05 | Manual gradient calculations | Complete |
| 06 | PyTorch Autograd verification | Complete |
| 07 | Multiple inputs, one neuron | Complete |
| 08 | XOR with a hidden layer | Complete |
| 09 | Hidden-layer activations | Complete |
| 10 | Matrix dimensions | Complete |
| 11 | Manual forward-propagation trace | Complete |
| 12 | Backpropagation through multiple layers | Complete |
| 13 | Activation functions: sigmoid, tanh, ReLU | Complete |
| 14 | Embeddings | Next |

Experiment scripts live under [`experiments/`](../experiments/). Experiment numbers should remain consistent with the scripts and notes in the repository. If numbering changes, update this table and the README together.

## 4. Where We Are in the Original Project Plan

The original project phases remain valid. The learning experiments have helped us make progress through parts of Phase 3 before beginning Phase 2 implementation.

### Phase 1 — Foundations and Environment

- [x] Create project workspace.
- [x] Create Python virtual environment.
- [x] Verify Python and pip.
- [x] Run initial PyTorch experiments on CPU.
- [x] Verify installed PyTorch version and CUDA availability.
- [x] Verify GPU computation where supported.

Experiments 01 and 02 both probe `torch.cuda.is_available()` and, when a GPU is present, run tensor operations on CUDA. A GPU is still not required for the current learning experiments — CPU remains sufficient for understanding the concepts.

### Phase 2 — Dataset and Tokenization

Not started yet:

- [ ] Understand text datasets and corpus preparation.
- [ ] Prepare a small training corpus.
- [ ] Understand character-level and subword tokenization.
- [ ] Implement a simple tokenizer.
- [ ] Convert text into token IDs.
- [ ] Prepare training and validation sequences.
- [ ] Understand context windows and input-target pairs.

### Phase 3 — Neural Network Foundations

**Current phase — In progress**

Completed:

- [x] Neuron, weights, and biases.
- [x] Forward propagation.
- [x] Loss calculation.
- [x] Gradients and gradient descent.
- [x] Backpropagation for a simple neuron.
- [x] Manual gradients and PyTorch Autograd.
- [x] Multiple inputs and weights.
- [x] Multiple neurons and hidden layers.
- [x] Nonlinear activation functions through XOR.
- [x] Matrix dimensions.
- [x] Manual forward-propagation trace.
- [x] Backpropagation through multiple layers and the chain rule.
- [x] Compare sigmoid, tanh, and ReLU.

Remaining:

- [ ] Understand embeddings.
- [ ] Understand logits, softmax, and probabilities.
- [ ] Understand cross-entropy loss.
- [ ] Build a simple next-token prediction model.

## 5. Revised Next Steps

Experiments 12 (multi-layer backpropagation) and 13 (sigmoid vs tanh vs ReLU) are now complete. The next experiments move us from generic neural-network mechanics toward language-model primitives.

### Experiment 14 — Embeddings

Understand how discrete items such as words or tokens can be represented as learned numerical vectors. This is a key bridge between ordinary neural networks and language models.

### Experiment 15 — Logits, softmax, and probabilities

Understand how a model produces scores for possible next tokens and converts those scores into a probability distribution.

### Experiment 16 — Cross-entropy loss and next-token prediction

Train a tiny model to pick the next token from a small vocabulary using cross-entropy loss over logits.

After these experiments, we can begin the text dataset and tokenization implementation in Phase 2.

## 6. Connection to the GPT-Style Model

| Current foundation | Where it is used in a language model |
|---|---|
| Inputs and tensors | Token IDs and batches |
| Weights and biases | Trainable model parameters |
| Matrix multiplication | Attention and feed-forward layers |
| Forward propagation | Processing a sequence |
| Loss functions | Measuring next-token prediction error |
| Backpropagation | Learning model parameters |
| Gradients and optimizers | Updating Transformer weights |
| Hidden representations | Embeddings and Transformer activations |
| Activation functions | Nonlinear transformations |

The Transformer introduces additional mechanisms, especially attention, positional information, residual connections, and normalization. We will learn these after the foundations are clear.

## 7. Complete Learning and Implementation Path

```mermaid
flowchart TD
    A["Simple equation: y = wx + b"] --> B["Weights and biases"]
    B --> C["Forward propagation"]
    C --> D["Loss calculation"]
    D --> E["Backpropagation and gradients"]
    E --> F["Multiple inputs and neurons"]
    F --> G["Hidden layers and activations"]
    G --> H["Backpropagation through multiple layers"]
    H --> I["Embeddings, logits and probabilities"]
    I --> J["Text datasets and tokenization"]
    J --> K["Next-token prediction"]
    K --> L["Self-attention and causal masking"]
    L --> M["Multi-head attention"]
    M --> N["Transformer blocks"]
    N --> O["GPT-style model training"]
    O --> P["Text generation and evaluation"]
```

## 8. Development Principles

1. Introduce one major concept at a time.
2. Explain the mathematics before relying on library abstractions.
3. Use small examples that can be manually traced.
4. Run each experiment and inspect actual terminal output.
5. Keep experiments reproducible with fixed random seeds.
6. Distinguish what the model calculates from what the optimizer updates.
7. Avoid jumping into a complete Transformer before understanding its components.
8. Keep the original objective: train a small language model from randomly initialized weights.
9. Document completed experiments and update the project README as milestones change.

## 9. Current Position and Next Milestone

**Current position:** We have traced forward propagation through a 2-layer network, implemented multi-layer backpropagation with PyTorch Autograd, and compared sigmoid, tanh, and ReLU on the same inputs (both outputs and gradients).

**Next milestone:** Experiment 14 — Embeddings as learned vector representations.

**After that:** Logits, softmax, cross-entropy loss, and a first next-token prediction model.

**Long-term goal:** Build, train, understand, and evaluate a small GPT-style language model from scratch using Python and PyTorch.

The destination has not changed. We are strengthening the foundations needed to reach it.
