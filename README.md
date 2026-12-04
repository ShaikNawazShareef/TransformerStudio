# 🧠 TransformerStudio AI – Architecture Deep Dive & Model Families Lab

An interactive Deep Learning platform built using **Python, FastAPI, PyTorch, NumPy, Pydantic, and Uvicorn**. This project demonstrates the internal mechanics of the **Transformer Architecture**, step-by-step data flow through individual blocks, multi-head attention masking, and the three dominant model families (**BERT**, **GPT**, and **T5**).

## 🚀 Project Overview

TransformerStudio AI connects theoretical Transformer mathematics with practical architectural engineering through both an interactive web interface and a terminal CLI.

The platform traces custom text through granular Transformer block operations (`d_model=64`, `n_heads=4`, `d_ff=256`), visualizes bidirectional versus causal attention masks, maps real-world NLP tasks to optimal model families, and computes parameter counts alongside Key-Value (KV) cache memory footprints across varying context lengths.

## ✨ Key Features

### 1. Transformer Block Data Flow Tracer
- Traces any input sentence through step-by-step mathematical operations inside a Transformer block.
- Inspects exact tensor shapes (`[B, T, d_model]`, `[B, H, T, d_k]`, `[B, H, T, T]`), equations, and layer summaries.
- Supports switching between **Bidirectional** and **Causal** masking modes.

### 2. Multi-Head Attention Visualizer
- Compares **Bidirectional Attention (BERT)**, **Causal Triangular Masking (GPT)**, and **Cross-Attention (T5)**.
- Visualizes scaled dot-product attention matrices ($QK^T / \sqrt{d_k}$) and Softmax normalization across multiple heads.

### 3. Model Families Catalog (BERT vs. GPT vs. T5)
- Provides a structured comparison across **Encoder-Only**, **Decoder-Only**, and **Encoder-Decoder** architectures.
- Maps attention patterns, pretraining objectives, canonical models (BERT, RoBERTa, DeBERTa, GPT-4, LLaMA-3, Mistral, T5, BART), and task suitability.

### 4. Task-to-Architecture Decision Engine
- Evaluates natural language task descriptions and recommends the optimal Transformer family.
- Outputs architectural rationale, confidence scores, recommended open-weights models, and latency/throughput profiles.

### 5. Parametric Scaling & KV-Cache Calculator
- Computes exact parameter breakdowns across embeddings, multi-head attention, feed-forward networks (FFN), and normalization layers.
- Calculates model weights RAM and real-time KV-cache memory footprints across preset or custom model dimensions (`d_model`, `n_heads`, `n_layers`, `d_ff`, `vocab_size`, `context_len`).

### 6. Dual Interface (Web UI & Terminal CLI) + Project Bundler
- Serves a modern web dashboard and REST API on port `8135` via FastAPI and Uvicorn.
- Includes `demo_cli.py` for running block traces, family comparisons, architecture recommendations, and scaling benchmarks directly in the terminal.
- Offers a one-click `/download/bundle.zip` endpoint to export the standalone project archive.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| FastAPI | Backend REST API and web server |
| Uvicorn | ASGI application server (Port `8135`) |
| PyTorch | Tensor operations and neural network foundations |
| NumPy | Numerical matrix computation and attention math |
| Pydantic | Request validation and API data schemas |
| HTML, CSS, JavaScript | Interactive web interface and attention heatmaps |

## 🏗️ Project Architecture

```text
Transformer_Studio_Live_Project/
│
├── app.py                      # FastAPI application server (Port 8135)
├── demo_cli.py                 # Terminal CLI demonstration script
├── run.sh                      # Linux/macOS bash launcher script
├── requirements.txt            # Python project dependencies
├── README.md                   # Project documentation
│
├── transformer_engine/
│   ├── __init__.py
│   ├── block_tracer.py         # End-to-end Transformer block data flow tracer
│   ├── model_families.py       # BERT vs. GPT vs. T5 comparative catalog
│   ├── decision_engine.py      # Task-to-architecture recommendation engine
│   └── scaling_calculator.py   # Parameter & KV-cache memory calculator
│
├── templates/
│   └── index.html              # Interactive web UI template
│
└── static/
    ├── css/style.css           # Custom styling and attention heatmap layouts
    └── js/main.js              # Frontend API controller and visualizations
```

## ⚙️ Installation & Setup

### Step 1: Clone the Repository

```bash
git clone [https://github.com/ShaikNawazShareef/Transformer_Studio_Live_Project.git](https://github.com/ShaikNawazShareef/Transformer_Studio_Live_Project.git)
cd Transformer_Studio_Live_Project
```

### Step 2: Create a Virtual Environment

```bash
py -3.12 -m venv .venv
```

Activate the environment:

**Windows (PowerShell):**
```powershell
.venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Run the Application

**Start the Web Server (Windows / Linux / macOS):**
```bash
python app.py
```

**Or run with Uvicorn directly:**
```bash
uvicorn app:app --host 0.0.0.0 --port 8135 --reload
```

**Or use the Bash Launcher (Linux / macOS):**
```bash
chmod +x run.sh
./run.sh
```

### Step 5: Open the Application

Visit the web interface:

```text
http://localhost:8135
```

FastAPI interactive API documentation:

```text
http://localhost:8135/docs
```

### Step 6: Run Terminal CLI Demonstrations (Optional)

```bash
# Run all demonstrations
python demo_cli.py --all

# Trace custom text through a Transformer block
python demo_cli.py --trace "Transformers power modern LLMs" --mask bidirectional

# Compare the 3 Transformer model families
python demo_cli.py --families

# Get an architecture recommendation for a specific task
python demo_cli.py --recommend "Sentiment classification of support tickets"

# Run parameter and KV-cache scaling comparisons
python demo_cli.py --scaling
```

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves the interactive web dashboard |
| `GET` | `/api/status` | Returns server health and loaded engine modules |
| `POST` | `/api/trace-block` | Traces input text through a Transformer block with tensor shapes |
| `GET` | `/api/model-families` | Returns the BERT, GPT, and T5 architectural catalog |
| `GET` | `/api/preset-tasks` | Lists sample NLP tasks for the decision engine |
| `POST` | `/api/recommend-architecture` | Recommends the optimal model family for a given task |
| `POST` | `/api/calculate-scaling` | Computes parameter counts, weights RAM, and KV-cache memory |
| `GET` | `/download/bundle.zip` | Downloads a standalone ZIP archive of the project |

## 📊 Deep Learning Concepts Demonstrated

- Scaled Dot-Product Multi-Head Attention
- Bidirectional vs. Causal Triangular Masking
- Tensor Shape Transformations Across Transformer Layers
- Pre-LayerNorm & Residual Connections
- Encoder-Only (BERT), Decoder-Only (GPT), and Encoder-Decoder (T5) Paradigms
- Task-Driven Architecture Selection
- LLM Parameter Scaling Laws
- Key-Value (KV) Cache Memory Footprint Estimation

## 🎯 Learning Outcomes

Through this project, you can understand:

1. How input tokens transform in tensor shape and mathematical representation inside a Transformer block.
2. How bidirectional masking differs from causal autoregressive masking in attention matrices.
3. How Encoder-Only, Decoder-Only, and Encoder-Decoder architectures differ in training objectives and use cases.
4. How to select the right Transformer family and open-weights model for specific production NLP tasks.
5. How model hyperparameters (`d_model`, `n_layers`, `n_heads`, `context_len`) impact total parameter counts and KV-cache memory.

## 👨‍💻 Author

**Shaik Nawaz Shareef**

GitHub: https://github.com/ShaikNawazShareef

## ⭐ Acknowledgements

- FastAPI
- PyTorch
- NumPy
- Uvicorn
- Python Open-Source Community
````[cite: 7, 8, 9, 10, 11]
