# Building a Small Language Model from Scratch

## Project Overview

This project explores how Large Language Models (LLMs) work internally by building a small GPT-style language model from scratch using Python and PyTorch.

We will implement the fundamental components ourselves, train a model using our own dataset, and evaluate its performance.

**Core principle: Understand the technology by building it.**

Our learning approach is incremental: understand neural-network foundations first, then connect them to text processing, tokenization, next-token prediction, and Transformer architecture.

## Project Objectives

- Understand neural networks and language-model foundations.
- Implement a tokenizer and text-processing pipeline.
- Build a decoder-only Transformer architecture.
- Train a model from randomly initialized weights.
- Understand attention and next-token prediction.
- Implement text generation and inference.
- Measure training time, loss, memory use, and computational cost.
- Document experiments, results, and improvements.

## Intended Project Structure

```text
01-LLM-From-Scratch/
├── data/                 # Training and validation datasets
├── tokenizer/            # Tokenizer implementation
├── model/                # Neural network, Transformer and GPT architecture
├── training/             # Training loops and optimization
├── inference/            # Text generation and inference
├── experiments/          # Numbered experiment scripts (01_tensor_basics.py ... 13_activation_functions.py)
├── checkpoints/          # Saved model checkpoints
├── tests/                # Unit and integration tests
├── docs/                 # Learning notes and technical documentation
├── .venv/                # Python virtual environment (not committed)
├── .gitignore
└── README.md
```

The structure will evolve as implementation progresses. Keep the virtual environment, checkpoints, and private or large datasets out of Git. Commit small public example datasets deliberately.

## Current Project Status

**Current phase: Neural Network Foundations — in progress**

We have moved beyond environment setup and are learning the mathematics and mechanics required for language-model implementation.

### Completed experiments

All experiment scripts live under [`experiments/`](experiments/).

| Experiment | Topic | Status |
|---|---|---|
| 01 | Tensor basics | Complete |
| 02 | Tensor operations | Complete |
| 03 | First neural network: learning `y = 2x + 1` | Complete |
| 03 variant | Learning `y = 3x` | Complete |
| 04 | Backpropagation fundamentals | Complete |
| 05 | Manual gradient calculations | Complete |
| 06 | PyTorch Autograd and gradient verification | Complete |
| 07 | Multiple inputs and one neuron | Complete |
| 08 | XOR using a hidden layer | Complete |
| 09 | Understanding hidden-layer activations | Complete |
| 10 | Understanding matrix dimensions | Complete |
| 11 | Manually tracing forward propagation | Complete |
| 12 | Backpropagation through multiple layers | Complete |
| 13 | Activation functions: sigmoid, tanh, ReLU | Complete |

See [Learning Roadmap and Progress](docs/Learning%20Roadmap%20and%20Progress.md) for the detailed learning journey and upcoming milestones.

### Environment status

- [x] Create project workspace.
- [x] Create Python virtual environment.
- [x] Verify Python and pip.
- [x] Run PyTorch-based CPU experiments.
- [x] Verify installed PyTorch version and CUDA availability.
- [x] Configure CUDA-enabled PyTorch if supported and useful.
- [x] Verify GPU computation.

**GPU note:** A GPU is not required for the current learning experiments or for building the first small model. CPU development is sufficient to understand the concepts. GPU acceleration can be configured when it becomes useful for training performance.

## Learning and Implementation Roadmap

### Phase 1 — Foundations and Environment

- [x] Create project workspace.
- [x] Create Python virtual environment.
- [x] Verify Python and pip.
- [x] Run initial PyTorch experiments on CPU.
- [x] Learn basic tensor operations through experiments.
- [x] Verify PyTorch installation and CUDA availability.
- [x] Verify GPU computation where supported.

### Phase 2 — Dataset and Tokenization

- [ ] Understand text datasets and corpus preparation.
- [ ] Prepare a small training corpus.
- [ ] Understand character-level and subword tokenization.
- [ ] Implement a simple tokenizer.
- [ ] Convert text into token IDs.
- [ ] Prepare training and validation sequences.
- [ ] Understand context windows and input-target pairs.

### Phase 3 — Neural Network Foundations

**Status: In progress**

Completed:

- [x] Understand a neuron, weights, and biases.
- [x] Understand forward propagation.
- [x] Understand prediction error and loss.
- [x] Understand gradients and gradient descent.
- [x] Implement backpropagation for a simple neuron.
- [x] Calculate gradients manually.
- [x] Compare manual gradients with PyTorch Autograd.
- [x] Extend from one input to multiple inputs.
- [x] Understand multiple neurons and hidden layers.
- [x] Explore nonlinear activation functions through XOR.
- [x] Understand matrix dimensions and tensor shapes.
- [x] Trace a complete forward pass manually.
- [x] Understand backpropagation through multiple layers and the chain rule.
- [x] Compare sigmoid, tanh, and ReLU.

Remaining:

- [ ] Understand embeddings as learned vector representations.
- [ ] Understand logits, softmax, and probabilities.
- [ ] Understand cross-entropy loss for next-token prediction.
- [ ] Build a simple next-token prediction model.

### Phase 4 — Transformer Architecture

- [ ] Implement token embeddings.
- [ ] Implement positional embeddings or positional encoding.
- [ ] Understand and implement causal masking.
- [ ] Implement scaled dot-product self-attention.
- [ ] Implement multi-head attention.
- [ ] Implement feed-forward layers.
- [ ] Add residual connections.
- [ ] Implement layer normalization.
- [ ] Assemble a decoder-only Transformer block.
- [ ] Assemble the GPT-style model.

### Phase 5 — Model Training

- [ ] Implement the training pipeline.
- [ ] Create next-token input-target batches.
- [ ] Configure the optimizer.
- [ ] Implement cross-entropy loss.
- [ ] Train from randomly initialized weights.
- [ ] Track training and validation loss.
- [ ] Save and reload model checkpoints.

### Phase 6 — Inference and Text Generation

- [ ] Load trained model checkpoints.
- [ ] Implement autoregressive text generation.
- [ ] Implement temperature-based sampling.
- [ ] Experiment with top-k sampling.
- [ ] Generate text from user prompts.
- [ ] Evaluate generated output.

### Phase 7 — Evaluation and Optimization

- [ ] Measure total training time.
- [ ] Measure tokens processed per second.
- [ ] Measure CPU/GPU memory consumption.
- [ ] Record model parameter count.
- [ ] Measure training and validation loss.
- [ ] Measure checkpoint size.
- [ ] Estimate electricity consumption and training cost.
- [ ] Document limitations and possible improvements.

## Planned GPT-Style Model Architecture

The target architecture is a decoder-only GPT-style Transformer.

```mermaid
flowchart TD
    A["Raw Text"] --> B["Tokenizer"]
    B --> C["Token IDs"]
    C --> D["Token Embeddings"]
    D --> E["Add Positional Information"]
    E --> F["Transformer Blocks"]
    F --> G["Final Normalization"]
    G --> H["Linear Output Projection"]
    H --> I["Logits"]
    I --> J["Next-Token Probabilities"]
    J --> K["Select Next Token"]
    K --> L["Generated Text"]
    K -. "Feed selected token into next generation step" .-> C
```

A Transformer block will be developed from these components:

```mermaid
flowchart TD
    A["Input Representations"] --> B["Causal Self-Attention"]
    B --> C["Residual Connection"]
    C --> D["Normalization"]
    D --> E["Feed-Forward Network"]
    E --> F["Residual Connection"]
    F --> G["Normalization"]
    G --> H["Output Representations"]
```

These diagrams show the intended architecture, not components that have already been implemented.

## Evaluation Metrics

| Metric | Purpose |
|---|---|
| Training Loss | Measure learning progress on training data |
| Validation Loss | Measure generalization to held-out data |
| Parameter Count | Understand model size |
| Training Time | Measure computational effort |
| Tokens per Second | Measure training throughput |
| CPU/GPU Memory | Measure resource requirements |
| Checkpoint Size | Measure storage requirements |
| Generation Quality | Evaluate generated text |
| Training Cost | Estimate computational expense |

## Technology Stack

- **Python:** Primary programming language.
- **PyTorch:** Neural network implementation and training.
- **CUDA:** GPU acceleration when supported and needed.
- **NumPy:** Numerical operations where useful.
- **Matplotlib:** Training and evaluation visualizations.
- **Git:** Version control.

Additional libraries will be introduced only when required.

## Development Principles

1. Build every major component incrementally.
2. Understand the mathematics behind the implementation.
3. Start with randomly initialized model weights.
4. Avoid pretrained model weights in the initial experiment.
5. Keep experiments reproducible using fixed random seeds.
6. Record configurations, metrics, and results.
7. Measure actual hardware utilization rather than assuming acceleration.
8. Keep datasets, checkpoints, and virtual environments out of Git unless deliberately publishing a suitable example.
9. Document important architectural decisions.
10. Prefer small experiments that isolate one new concept at a time.

## Expected Outcomes

- A working GPT-style language model implemented using PyTorch.
- An independently implemented tokenizer and training pipeline.
- A model trained from randomly initialized weights.
- A functional text-generation interface.
- Reproducible training experiments.
- Measured training performance and computational cost.
- A practical understanding of how modern language models work internally.

## Scope and Limitations

This is an educational small language-model project, not an attempt to reproduce the capabilities of commercial-scale LLMs.

The initial objective is to understand and demonstrate the underlying technology, from raw text processing to Transformer training and text generation.

The model's capabilities will depend on its architecture, dataset, parameter count, training duration, and available computational resources.

---

**Project status:** Neural network foundations in progress.

**Current milestone:** Embeddings, logits, softmax, cross-entropy loss, and a first next-token prediction model.

**Long-term goal:** Build, train, understand, and evaluate a small GPT-style language model entirely from scratch.
