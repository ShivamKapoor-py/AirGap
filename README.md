# AirGap — Private AI Benchmarking Lab

<p align="center">
  <strong>Your AI. Your Hardware. Your Data.</strong><br/>
  A local-first lab to run, benchmark, and compare small language models on personal hardware.
</p>

<p align="center">
  <img alt="Platform" src="https://img.shields.io/badge/platform-Windows%2011-0078D4?logo=windows&logoColor=white"/>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white"/>
  <img alt="React" src="https://img.shields.io/badge/React-Vite-646CFF?logo= vite&logoColor=white"/>
  <img alt="FastAPI" src="https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white"/>
  <img alt="Ollama" src="https://img.shields.io/badge/Runtime-Ollama-black"/>
  <img alt="License" src="https://img.shields.io/badge/license-MIT-green"/>
</p>

AirGap is a local-first AI engineering workbench for exploring the trade-offs between **response latency, generation speed, output quality signals, reliability, and hardware constraints**. It combines a responsive React dashboard, a Python/FastAPI service, Ollama local inference, and a SQLite experiment store.

> **Project principle:** benchmark on the machine you actually have. Keep prompts and settings controlled, show the measurements, and be explicit about what the measurements do—and do not—prove.

---

## Product tour

### Overview

A command-centre view for the local AI workspace, runtime connection, and key project areas.

![AirGap overview dashboard](docs/screenshots/01-overview.webp)

### AI Playground

Send a prompt to an installed Ollama model and inspect its generated response and inference measurements.

![AirGap AI Playground](docs/screenshots/02-ai-playground.webp)

### Model Arena

Choose up to three locally installed models and run a shared prompt suite with configurable repetitions and generation settings.

![AirGap Model Arena](docs/screenshots/03-model-arena.webp)

### Experiment history

Review persisted benchmark records and export the experiment history as CSV.

![AirGap experiment history](docs/screenshots/04-experiment-history.png)

### System & Privacy

Inspect the local machine snapshot and understand where prompts are processed and where experiment records are stored.

![AirGap System and Privacy](docs/screenshots/05-system-privacy.webp)

---

## What AirGap does

| Area | Capability |
|---|---|
| Overview | Ollama connection status, installed models, system snapshot, and workspace navigation |
| AI Playground | Local prompt execution with response, TTFT, total latency, and token throughput |
| Model Arena | Select up to three local models and run the same benchmark prompt suite |
| Benchmark engine | Warm-up exclusion, sequential model blocks, configurable repetitions, and per-run measurements |
| Evaluation | Transparent lexical/format heuristic proxy; explicitly not presented as factual accuracy |
| Leaderboard | Weighted comparison of heuristic quality proxy, normalized speed, and successful-run reliability |
| Experiment history | Persist run-level records in SQLite |
| Export | Download experiment measurements as CSV |
| System & Privacy | CPU/RAM snapshot, optional NVIDIA telemetry, and local processing explanation |

## Architecture

```text
┌──────────────────────────────────────────────────────┐
│                  Browser / React UI                  │
│  Overview · Playground · Model Arena · Experiments   │
└──────────────────────────┬───────────────────────────┘
                           │ HTTP (localhost)
                           ▼
┌──────────────────────────────────────────────────────┐
│                  FastAPI backend                     │
│       Chat API · Benchmark API · System API          │
└───────────────┬──────────────────────┬───────────────┘
                │                      │
                ▼                      ▼
┌──────────────────────────┐  ┌────────────────────────┐
│     Ollama runtime       │  │   SQLite experiment    │
│   Local SLM inference    │  │   history and metrics  │
└─────────────┬────────────┘  └────────────────────────┘
              │
              ▼
     Qwen · Llama · Gemma
```

**Deployment boundary:** Vercel can host the static frontend, but it does not host Ollama or the local FastAPI process. A public website cannot directly access a visitor's private `127.0.0.1` service. For a full live inference demo, the visitor needs the backend and Ollama running on their own device. Do not expose an unauthenticated local inference API to the public internet.

## Models evaluated

The current experiment compares three compact models selected to explore different model-size and runtime trade-offs on a memory-constrained laptop.

| Ollama model tag | Parameter class | Experimental role |
|---|---:|---|
| `qwen2.5:0.5b` | 0.5B | Lightweight baseline |
| `llama3.2:1b` | 1B | General-purpose compact baseline |
| `gemma3:1b` | 1B | Alternative 1B model comparison |

Model tags, quantization, and package sizes can change. Record the exact tag and runtime configuration with every new benchmark.

## Initial benchmark snapshot

The following is the **initial local benchmark snapshot reported by the AirGap experiment run**. It is an early baseline, not a universal ranking or a claim that one model is best on all tasks.

**Test configuration**

- Models: `qwen2.5:0.5b`, `llama3.2:1b`, `gemma3:1b`
- Prompt suite: 5 task categories (reasoning, summarization, coding, knowledge, instruction following)
- Measured repetitions: 1 per prompt per model (5 measured runs per model)
- Warm-up: one excluded warm-up per model
- Temperature: 0.2
- Maximum generated tokens: 128
- Context window: 2,048 tokens
- Execution: sequential model blocks; an unload request is sent after each model
- Hardware: Intel Core i5-1135G7, 8 GB RAM, NVIDIA GeForce MX330 (2 GB dedicated VRAM), Windows 11

| Model | Median TTFT (ms) | Median total latency (ms) | Median generation (tokens/s) | Quality proxy /100 | Reliability | Overall score |
|---|---:|---:|---:|---:|---:|---:|
| `qwen2.5:0.5b` | 954.72 | 12,170.74 | 8.61 | 96.3 | 5/5 (100%) | 98.5 |
| `llama3.2:1b` | 2,435* | 13,600* | 8.15 | 90.5 | 5/5 (100%) | 94.6 |
| `gemma3:1b` | 1,990* | 22,380* | 5.10 | 92.7 | 5/5 (100%) | 84.8 |

\*The Llama and Gemma latency values are transcribed from the earlier reported comparison summary. Re-export the experiment CSV or inspect the saved experiment response before treating those two latency values as publication-grade exact measurements. The other listed figures should also be cross-checked against the raw export before a formal report.

### How to interpret these numbers

- **Qwen** led this initial run on the reported overall composite and generation throughput.
- **Llama** was close to Qwen in reported generation throughput.
- **Gemma** had a higher heuristic quality proxy than Llama in this snapshot, but lower reported throughput.
- A single repetition per prompt is not enough to establish a stable model ranking. Repeat the experiment under controlled conditions before drawing strong conclusions.

### Scoring formula

The current backend calculates:

```text
Overall score =
    0.40 × heuristic quality proxy
  + 0.30 × normalized median generation speed
  + 0.30 × successful-run reliability
```

Normalized speed is the model's median tokens/second divided by the fastest model's median tokens/second in the same experiment, multiplied by 100. Reliability is successful measured runs divided by attempted measured runs, multiplied by 100.

**The composite is an experimental ranking aid, not a standardized model-quality score.** Memory usage is not currently included in the composite.

## Evaluation: quality proxy is not accuracy

AirGap's current `quality_proxy` uses lexical coverage, response length, and simple structure checks. It can be useful as a quick diagnostic, but it does **not** verify factual correctness, reasoning validity, code execution, or factuality.

For stronger evaluation, the next iteration should add:

1. A versioned dataset with reference answers and task-specific scoring rules.
2. Exact-match or numeric tolerance checks for deterministic questions.
3. Automated unit tests for generated code.
4. A human-reviewed rubric for open-ended answers.
5. Separate reporting for automated proxy scores and verified correctness.

Do not describe the current proxy as “accuracy” in the UI, README, CV, or project presentation.

## Hardware and runtime context

| Component | Test machine |
|---|---|
| Operating system | Windows 11 |
| CPU | 11th Gen Intel Core i5-1135G7 |
| System memory | 8 GB DDR4 |
| Discrete GPU | NVIDIA GeForce MX330, 2 GB dedicated memory |
| Integrated GPU | Intel Iris Xe Graphics |
| Storage | Samsung 512 GB NVMe SSD |
| NVIDIA driver (observed) | 576.83 |
| Ollama version (observed) | 0.4.26 |
| Python (observed) | 3.11.9 |
| Node.js (observed) | 23.7.0 |

The MX330 is a constrained GPU and the machine has limited system memory. GPU offload must be verified for each run using `ollama ps` and `nvidia-smi`; do not assume that a model is fully GPU-resident. Keep one model active at a time, use a modest context window, and close unnecessary applications during tests.

The backend's GPU and RAM values are point-in-time snapshots around a run, not continuous peak telemetry. They should not be reported as per-model peak memory consumption.

## Benchmark methodology

1. Check that each requested model is installed in Ollama.
2. Warm up each model once; exclude the warm-up from measured results.
3. Process models sequentially to reduce simultaneous model residency.
4. Run the same five prompts with the same temperature, context length, and output-token limit.
5. Record TTFT, total wall-clock latency, Ollama generation token count and generation throughput.
6. Capture before/after CPU, RAM, and optional NVIDIA GPU snapshots.
7. Save successful measured runs in SQLite and make them available through the experiments endpoint and CSV export.
8. Request model unload before moving to the next model.

For more reproducible results, run at least 3–5 repetitions, use the same Windows power mode, close background workloads, record whether GPU offload was active, and compare CPU-only and GPU-assisted runs as separate experiments. Median values are preferred over single-run values because they reduce the influence of unusually fast or slow trials.

## Quick start — Windows PowerShell

### Prerequisites

- Python 3.10+
- Node.js and npm
- Ollama for Windows: <https://ollama.com/download/windows>

Check the tools:

```powershell
python --version
node --version
npm --version
ollama --version
nvidia-smi
```

### 1. Pull the models

```powershell
ollama pull qwen2.5:0.5b
ollama pull llama3.2:1b
ollama pull gemma3:1b
```

Model downloads require internet. Once downloaded, inference can run locally without a hosted AI API.

### 2. Start the backend

Open terminal 1 at the repository root:

```powershell
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Check the service:

- Health: <http://127.0.0.1:8000/api/health>
- API docs: <http://127.0.0.1:8000/docs>
- Models: <http://127.0.0.1:8000/api/models>
- System: <http://127.0.0.1:8000/api/system>

### 3. Start the frontend

Open terminal 2 at the repository root:

```powershell
cd frontend
npm install
npm run dev
```

Open the Vite URL, normally <http://localhost:5173>.

### 4. Build the frontend

```powershell
cd frontend
npm run build
npm run preview
```

The production bundle is generated in `frontend/dist`.

## API reference

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Backend and Ollama connectivity |
| `GET` | `/api/system` | CPU, RAM, platform, and optional GPU snapshot |
| `GET` | `/api/models` | Installed Ollama model list |
| `GET` | `/api/ollama-processes` | Models currently loaded by Ollama |
| `POST` | `/api/chat` | Local model inference |
| `POST` | `/api/benchmark` | Run the shared benchmark suite |
| `GET` | `/api/experiments` | Recent saved experiment records |
| `GET` | `/api/experiments/{id}` | Retrieve records for an experiment |
| `GET` | `/api/export.csv` | Export saved benchmark measurements |

## Repository layout

```text
AirGap/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   └── main.py
│   └── requirements.txt
├── frontend/
│   ├── src/
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
├── docs/
│   └── screenshots/
│       ├── 01-overview.webp
│       ├── 02-ai-playground.webp
│       ├── 03-model-arena.webp
│       ├── 04-experiment-history.png
│       └── 05-system-privacy.webp
├── README.md
└── LICENSE
```

## Privacy and deployment boundary

- Prompts are sent by the browser to the local FastAPI service and forwarded to the local Ollama runtime.
- Experiment records are stored in a local SQLite database.
- Downloading model weights and installing dependencies require internet; inference can run offline after setup.
- The project does not require a paid hosted model API for local inference.
- A public Vercel frontend is a showcase unless a separately configured backend is available. It cannot run Ollama on Vercel or reach a visitor's localhost automatically.
- The development CORS configuration is permissive for local development. Before exposing the API beyond localhost, restrict allowed origins and add appropriate authentication and network protections.

## Roadmap

- [x] Local Ollama model discovery
- [x] Local chat through FastAPI
- [x] Multi-model benchmark workflow
- [x] Sequential model testing and unload request
- [x] SQLite experiment history
- [x] CSV export
- [x] CPU/RAM snapshots and optional NVIDIA telemetry
- [ ] Reference-answer evaluation dataset
- [ ] Human-reviewed answer-quality protocol
- [ ] Continuous peak RAM/VRAM telemetry
- [ ] CPU-only versus GPU-assisted experiment mode
- [ ] Repeatability report with 3–5 repetitions
- [ ] Mobile-specific screenshot and usability verification

## Portfolio walkthrough

A concise project demonstration can follow this sequence:

1. Show the architecture and explain why inference is local.
2. Open the AI Playground and generate a response from a local model.
3. Open Model Arena and run the same prompt suite across the three models.
4. Explain TTFT, total latency, tokens/second, reliability, and the quality-proxy limitation.
5. Show saved experiment records and export the CSV.
6. Explain the 8 GB RAM / MX330 hardware constraints and how sequential execution addresses them.

**What this project demonstrates:** full-stack application development, API integration, local model serving, experiment design, performance instrumentation, data persistence, and responsible communication of benchmark limitations.

## License

MIT
