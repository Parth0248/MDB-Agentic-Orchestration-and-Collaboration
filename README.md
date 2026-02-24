# 🧬 Latent Agent Swarm

> **MongoDB Agentic Orchestration & Collaboration Hackathon Project**

A self-organizing multi-agent AI system built on MongoDB Atlas. Agents exist as vector embeddings in a MongoDB collection — "latent" until a task activates them. When a mission arrives, the system semantically searches for the best-matching agents, executes them via Fireworks AI, and adapts the swarm based on feedback using a Hebbian-inspired reinforcement learning loop.

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Key Features](#key-features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Configuration](#configuration)
- [Running the Application](#running-the-application)
- [How It Works](#how-it-works)
- [Agent Catalogue](#agent-catalogue)
- [Memory System](#memory-system)
- [Adaptation & Learning](#adaptation--learning)
- [Smart Glasses Integration](#smart-glasses-integration)

---

## Overview

The **Latent Agent Swarm** treats agents like résumés in a digital talent agency. Each agent is stored as a MongoDB document with a Voyage AI embedding of its `system_prompt`. When a user submits a task:

1. A local **Meta-Planner** (Gemma 3 via Ollama) decomposes it into subtasks using System 2 reasoning.
2. **MongoDB Atlas Vector Search** retrieves the best-matching agents via cosine similarity.
3. **Voyage AI reranking** refines the selection.
4. If no suitable agent exists, a new specialist is **dynamically spawned** and inserted into MongoDB.
5. Each agent is executed via the **Fireworks AI API** (Llama-70B), building context sequentially.
6. User feedback drives a **Hebbian RL loop** that strengthens successful agent connections.

The result is a living swarm that grows smarter with every mission.

---

## Architecture

```
User Task
    │
    ▼
┌─────────────────────────────────────────┐
│           Meta-Planner (Gemma 3)        │  ← Ollama (local)
│   System 2 Reasoning / Task Decompose  │
└────────────────────┬────────────────────┘
                     │  subtask list
                     ▼
┌─────────────────────────────────────────┐
│      MongoDB Atlas Vector Search        │  ← Voyage-3 embeddings
│   Find best latent agent per subtask   │
│   + Voyage AI Reranking                 │
└────────────────────┬────────────────────┘
                     │  activated agents
                     ▼
┌─────────────────────────────────────────┐
│          Agent Executor                 │  ← Fireworks AI (Llama-70B)
│   Runs each agent with accumulated     │
│   context → collects outputs           │
└────────────────────┬────────────────────┘
                     │  results + outputs
                     ▼
┌─────────────────────────────────────────┐
│    Reflexion (Evaluator Agent)          │  ← Ollama (local)
│    Constitutional AI critique           │
└────────────────────┬────────────────────┘
                     │  human 👍 / 👎
                     ▼
┌─────────────────────────────────────────┐
│        RL Optimizer (Hebbian)           │
│   Updates agent scores & relations      │
│   in MongoDB — swarm evolves            │
└─────────────────────────────────────────┘
```

---

## Key Features

| Feature | Description |
|---|---|
| **Latent Agent Space** | All agents stored as MongoDB documents with 1024-dim Voyage-3 embeddings |
| **Vector-Based Agent Retrieval** | MongoDB Atlas Vector Search + Voyage AI reranking selects best-fit agents |
| **Dynamic Agent Spawning** | Automatically creates and persists new specialist agents when no match found |
| **Two-Tier Memory** | Short-Term Memory (24h TTL, LRU cache) + Long-Term Memory in MongoDB |
| **Unified Memory Interface** | Parallel STM+LTM queries with Voyage AI reranking across both tiers |
| **Meta-Planner (System 2)** | Local Gemma 3 model decomposes tasks into structured JSON execution plans |
| **RL Adaptation** | Hebbian learning updates inter-agent connection strengths after each run |
| **Reflexion / AI Critic** | Constitutional AI evaluator critiques plan efficiency and accuracy |
| **3D Visualization** | PCA-reduced agent embeddings rendered as interactive 3D scatter plot (Plotly) |
| **Smart Glasses Feed** | Omi Smart Glasses integration — vision frames fed into agent context |

---

## Tech Stack

| Component | Technology |
|---|---|
| **Database & Vector Search** | MongoDB Atlas (PyMongo + Motor async) |
| **Embeddings** | Voyage AI (`voyage-3`, 1024 dims) |
| **Reranking** | Voyage AI (`rerank-2`) |
| **Agent Execution LLM** | Fireworks AI — `llama-v3p1-70b-instruct` |
| **Planning LLM** | Ollama — `gemma3:4b` (local) |
| **Vision LLM** | Fireworks AI — `llama-v3p2-11b-vision-instruct` |
| **UI Framework** | Streamlit + Plotly |
| **Agent Toolkit** | NVIDIA NeMo Agent Toolkit (optional) |
| **Schema Validation** | Pydantic v2 |
| **Async Runtime** | asyncio + Motor |

---

## Project Structure

```
MDB-Agentic-Orchestration-and-Collaboration/
│
├── latent_agents/                  # Core application
│   ├── config.py                   # Environment configuration
│   ├── database.py                 # MongoDB client (sync + async, vector search)
│   ├── embeddings.py               # Voyage AI embedding & reranking service
│   │
│   ├── agents/
│   │   ├── schema.py               # Pydantic AgentSchema + document factory
│   │   └── seed_agents.py          # 12 pre-defined specialist agents
│   │
│   ├── memory/
│   │   ├── stm.py                  # Short-Term Memory (24h TTL + LRU cache)
│   │   ├── ltm.py                  # Long-Term Memory (permanent MongoDB)
│   │   ├── unified.py              # Unified memory interface (parallel queries)
│   │   └── consolidator.py         # STM → LTM consolidation
│   │
│   ├── planner/
│   │   └── meta_planner.py         # Task decomposition + agent spawning
│   │
│   ├── executor/
│   │   ├── agent_executor.py       # Runs agents via Fireworks API
│   │   └── langgraph_executor.py   # LangGraph-based execution (alternative)
│   │
│   ├── adaptation/
│   │   ├── evaluator.py            # Reflexion / AI critic agent
│   │   └── optimizer.py            # Hebbian RL optimizer
│   │
│   ├── llm/
│   │   ├── fireworks_client.py     # Fireworks AI REST client (text + vision)
│   │   └── ollama_client.py        # Ollama client for local models
│   │
│   ├── camera/
│   │   └── glasses_stream.py       # Omi Smart Glasses USB serial stream
│   │
│   ├── omi_glasses/
│   │   └── stream_receiver.py      # Low-level packet receiver
│   │
│   └── ui/
│       └── app.py                  # Streamlit dashboard
│
├── nemo-agent-toolkit/             # NVIDIA NeMo Agent Toolkit (optional)
├── captures/                       # Auto-saved frames from Smart Glasses
├── Resource Guide.md               # Hackathon resource guide
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.11+
- MongoDB Atlas cluster (M0 free tier works)
- [Ollama](https://ollama.com/) installed locally with `gemma3:4b` pulled
- API keys for Voyage AI and Fireworks AI

### Installation

```bash
# Clone the repository
git clone https://github.com/Parth0248/MDB-Agentic-Orchestration-and-Collaboration.git
cd MDB-Agentic-Orchestration-and-Collaboration/latent_agents

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Pull the local planning model
ollama pull gemma3:4b
```

### Seed the Agent Database

```bash
cd ..   # back to project root
python -m latent_agents.agents.seed_agents
```

This will:
1. Generate Voyage AI embeddings for all 12 agents.
2. Compute 3D PCA coordinates for visualization.
3. Insert agents into MongoDB.
4. Create the Atlas Vector Search index.

---

## Configuration

Copy the example environment file and fill in your credentials:

```bash
cp latent_agents/.env.example latent_agents/.env
```

| Variable | Description | Required |
|---|---|---|
| `MONGODB_URI` | MongoDB Atlas connection string | ✅ |
| `MONGODB_DATABASE` | Database name (default: `latent_agents`) | ✅ |
| `VOYAGE_API_KEY` | Voyage AI API key | ✅ |
| `FIREWORKS_API_KEY` | Fireworks AI API key | ✅ |
| `BRAVE_API_KEY` | Brave Search API key (for web search tool) | ⬜ |
| `NVIDIA_API_KEY` | NVIDIA NIM API key (alternative LLM) | ⬜ |
| `OLLAMA_BASE_URL` | Ollama server URL (default: `http://localhost:11434`) | ⬜ |
| `OLLAMA_MODEL` | Local planning model (default: `gemma3:4b`) | ⬜ |

---

## Running the Application

```bash
# From the project root
streamlit run latent_agents/ui/app.py
```

The dashboard will be available at `http://localhost:8501`.

### Dashboard Sections

- **🌌 Agent Latent Space** — Interactive 3D scatter plot of all agents in embedding space. Active agents glow green and are connected by execution flow lines.
- **🧠 Memory System** — Live view of STM and LTM contents with consolidation controls.
- **📷 Smart Glasses Feed** — Real-time camera feed from Omi glasses (optional).
- **💬 Mission Control** — Submit tasks and track execution state through `IDLE → THINKING → CALLING_AGENTS → EXECUTING → WAITING_FEEDBACK`.

---

## How It Works

### 1. Task Submission

A user types a mission (e.g. *"Audit security logs and notify admin"*) into Mission Control and clicks **Execute**.

### 2. Meta-Planning (System 2 Reasoning)

The `MetaPlanner` queries both memory tiers for relevant context, then calls Gemma 3 (via Ollama) with a structured prompt. The model outputs a JSON plan with subtasks, dependencies, and suggested agent roles.

### 3. Agent Retrieval

For each subtask, the planner embeds the task description with Voyage AI and runs MongoDB Atlas Vector Search. If the best cosine similarity score is below **0.60**, a novelty check is triggered. If the LLM confirms the domain is outside the best candidate's expertise, a **new agent is spawned** on the fly and persisted to MongoDB.

### 4. Execution

The `AgentExecutor` runs each matched agent sequentially via the Fireworks API, passing the original task, each agent's `system_prompt`, and an accumulating context string from previous agent outputs.

### 5. Feedback & Learning

The user provides thumbs-up or thumbs-down feedback. The `RLOptimizer` updates:
- **Individual performance scores** (gradient step toward reward).
- **Inter-agent relation weights** (Hebbian: agents used together strengthen their connection).

Simultaneously, the `EvaluatorAgent` runs a Reflexion critique to identify efficiency improvements for future runs.

---

## Agent Catalogue

The swarm ships with 12 pre-seeded specialist agents across 7 clusters:

| Agent | Role | Cluster |
|---|---|---|
| Sentiment Analyzer | Emotional tone & escalation detection | `customer_intelligence` |
| Conflict Resolver | De-escalation & resolution drafting | `customer_intelligence` |
| Human Handoff Specialist | AI→human escalation routing | `customer_intelligence` |
| Database Querier | MongoDB & SQL query construction | `data_operations` |
| Data Validator | Schema validation & anomaly detection | `data_operations` |
| Task Decomposer | Dependency mapping & parallelization | `orchestration` |
| Context Synthesizer | Multi-source information aggregation | `orchestration` |
| Code Generator | Production-ready code with tests | `development` |
| Documentation Writer | Technical docs & user guides | `content` |
| API Integrator | Cross-system API orchestration | `integration` |
| Error Handler | Graceful failure recovery | `reliability` |
| Performance Monitor | Metrics tracking & optimization | `reliability` |

New agents are spawned automatically when a task falls outside these clusters.

---

## Memory System

The two-tier memory mirrors human cognition:

```
                  Store (write)
                 ┌────────────┐
                 │    STM     │  MongoDB collection + LRU RAM cache
                 │  (24h TTL) │  Fast vector search via Voyage-3
                 └──────┬─────┘
                        │  Consolidation (scheduled or manual)
                        ▼
                 ┌────────────┐
                 │    LTM     │  Permanent MongoDB collection
                 │            │  Summarization-compressed entries
                 └────────────┘

Query (read) → Parallel search both tiers → Voyage AI reranking → top-K results
```

- **STM** stores recent agent outputs, plans, and task context. Entries expire after 24 hours.
- **LTM** stores consolidated knowledge summaries for long-running context.
- The **Unified Memory** layer queries both tiers in parallel using a thread pool and reranks the combined results with Voyage AI.

---

## Adaptation & Learning

### Hebbian RL Optimizer

After each task:
- Each activated agent receives a score update: `new_score = old_score + lr × reward` (clamped to [0, 1]).
- Every pair of co-activated agents receives an updated **relation weight**, stored in MongoDB under `agent.relations.<partner_name>`.
- Negative feedback applies a 2× penalty to prune bad paths faster.

### Reflexion Agent (Evaluator)

An independent `EvaluatorAgent` critiques every execution against three constitutional principles:
1. **Efficiency** — Were too many agents used?
2. **Accuracy** — Did the selected agents match the requirements?
3. **Redundancy** — Were any steps unnecessary?

The critique (JSON with score, analysis, and suggestions) is displayed in the UI and logged against each participating agent's `performance_history` in MongoDB.

---

## Smart Glasses Integration

The `GlassesStream` module connects to **Omi Smart Glasses** over USB serial at 2 Mbps. It:

- Decodes a custom binary protocol (sync bytes `0xA5 0x5A`, type/length/payload packets).
- Selects the **sharpest frame** from a rolling 1.5-second buffer using Laplacian variance.
- Saves the best frame to `captures/` every second.
- Encodes frames as base64 JPEG for the Fireworks Vision API.
- Provides live transcripts via `pyaudio` + `speech_recognition` (optional).

Frames captured from the glasses can be injected directly into agent context, enabling vision-aware agentic tasks.

---

## Hackathon Context

This project was built for the **MongoDB Agentic Orchestration and Collaboration Hackathon**, leveraging:

- **MongoDB Atlas** as the central brain — vector store, memory, agent registry, and relation graph all in one place.
- **Voyage AI** for state-of-the-art embeddings and reranking.
- **Fireworks AI** for fast inference on frontier models.
- **NVIDIA NeMo Agent Toolkit** for agent orchestration primitives.

See [`Resource Guide.md`](Resource%20Guide.md) for full hackathon resource links.
