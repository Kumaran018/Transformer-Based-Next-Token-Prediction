# Transformer-Based Next-Token Prediction

A complete, from-scratch PyTorch implementation of a **decoder-only (GPT-style) Transformer** for **next-token prediction**, built for an AI workshop.

## Key Concepts Implemented

1. **Tokenization (`src/tokenizer.py`)**
   - **Byte-level BPE (`BPETokenizer`)**: Learns subword merge rules from the corpus starting from UTF-8 bytes (`256` base bytes + learned merges).
   - **Character-level (`CharTokenizer`)**: Simple character vocabulary with `<unk>` fallback.
2. **Next-Token Dataset (`src/dataset.py`)**
   - Constructs shifted `(x, y)` sequences where `y[t] = x[t + 1]` across a context window of length `block_size`.
3. **Decoder-Only Transformer (`src/model.py`)**
   - Token Embeddings + Learned Positional Embeddings
   - Pre-LayerNorm `TransformerBlock` stack with `CausalSelfAttention` (lower-triangular mask blocking future tokens) and GELU `FeedForward` MLP
   - Weight-tied language modeling head (`lm_head`) projecting hidden states to vocabulary logits
   - Next-token cross-entropy loss & autoregressive generation with **Greedy**, **Temperature**, **Top-K**, and **Top-P (Nucleus)** sampling
4. **Training & Evaluation (`src/train.py`)**
   - `AdamW` optimizer, linear warmup + cosine learning rate decay, gradient clipping, validation perplexity tracking, and best-checkpoint saving
5. **Visualizations (`src/visualize.py`)**
   - Training/validation loss and perplexity curves
   - Top-K next-token probability bar charts
   - Causal self-attention weight heatmaps
6. **Interactive Demo & Notebook**
   - CLI prediction & REPL (`src/generate.py`)
   - FastAPI + HTML interactive web playground (`src/app.py`)
   - Walkthrough Jupyter Notebook (`notebooks/transformer_next_token_prediction.ipynb`)

## Project Structure

```text
Transformer Based Next Token Prediction/
├── data/
│   └── corpus.txt                              # Self-contained AI/Transformer training corpus
├── notebooks/
│   └── transformer_next_token_prediction.ipynb # Step-by-step interactive workshop notebook
├── src/
│   ├── __init__.py
│   ├── config.py                               # ModelConfig, TrainConfig, and presets
│   ├── tokenizer.py                            # CharTokenizer & Byte-level BPETokenizer
│   ├── dataset.py                              # Shifted next-token dataset & batch sampler
│   ├── model.py                                # GPTLanguageModel & CausalSelfAttention
│   ├── train.py                                # Training loop, evaluation, checkpointing
│   ├── generate.py                             # CLI inference, top-k inspection & REPL
│   ├── visualize.py                            # Loss, probability, and attention plots
│   ├── app.py                                  # FastAPI interactive web playground
│   └── static/index.html                       # Web playground frontend
├── tests/
│   ├── test_tokenizer.py
│   ├── test_model.py
│   └── test_training_and_generation.py
├── checkpoints/                                # Saved model.pt and tokenizer.json
├── outputs/                                    # Saved metrics.json and PNG plots
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Train the Transformer

```bash
python -m src.train --preset tiny
```

Useful options:
- `--tokenizer char` to use character-level tokenization instead of BPE
- `--preset small` for a larger 6-layer model
- `--max-iters 600` to train longer

### 2. Predict Next Tokens & Generate Text (CLI)

```bash
python -m src.generate --prompt "The transformer uses self-attention to" --plot
```

Interactive mode:

```bash
python -m src.generate --interactive
```

### 3. Launch the Interactive Web Playground

```bash
python -m src.app
```

Then open `http://127.0.0.1:8000` in your browser to inspect live next-token probabilities, click tokens step-by-step, generate continuations, and view causal attention heatmaps.

### 4. Open the Jupyter Notebook

```bash
jupyter notebook notebooks/transformer_next_token_prediction.ipynb
```

### 5. Run Automated Tests

```bash
pytest -v
```
