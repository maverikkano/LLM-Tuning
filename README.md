# LLM Benchmark — Compare Open-Source Models on AMD Cloud

Benchmark 3–4 open-source 7B-class LLMs on two tasks (news summarisation and structured data extraction), measuring **speed** (tokens/second) and **quality** (manual 1-3 score).

---

## Project layout

```
.
├── benchmark_prompts.md   # 20 prompts — 10 summarise, 10 extract
├── benchmark.py           # sends prompts → vLLM API → CSV
├── score.py               # interactive quality scorer + multi-model compare
├── setup_server.sh        # installs vLLM and starts the server on the GPU instance
├── requirements.txt       # Python deps (local machine)
├── .env.example           # copy to .env and fill in your values
└── results/               # auto-created; one CSV per model run
```

---

## Step-by-step guide

### 1 · Local setup

```bash
pip install -r requirements.txt
cp .env.example .env          # edit .env with your cloud IP and model name
```

### 2 · Spin up the AMD GPU instance

Pick the cheapest instance with ≥ 24 GB VRAM (a single MI210 or MI250 slice is fine).

SSH in and run:

```bash
# Export your HuggingFace token if you need gated models (LLaMA 3)
export HF_TOKEN=hf_xxxxx
export VLLM_API_KEY=token-placeholder   # match what you put in .env

bash setup_server.sh mistralai/Mistral-7B-Instruct-v0.3
```

The server listens on port **8000**.  Open that port in the cloud firewall/security-group.

### 3 · Run the benchmark (from your local machine)

```bash
# Make sure VLLM_BASE_URL in .env points to http://<cloud-ip>:8000/v1
python benchmark.py
```

Results are saved to `results/<model>_<timestamp>.csv`.

Run a quick sanity check first with a single prompt:

```bash
python benchmark.py --prompt-ids P01
```

### 4 · Score quality

```bash
python score.py results/Mistral_7B_Instruct_v0_3_20240901_120000.csv
```

For each response you enter `1` (poor), `2` (acceptable), or `3` (good) plus an optional note.

### 5 · Add a second model

1. Stop the vLLM server on the instance (`Ctrl-C`).
2. Run `bash setup_server.sh meta-llama/Meta-Llama-3-8B-Instruct` to load the next model.
3. Update `CURRENT_MODEL` in your `.env`.
4. Run `python benchmark.py` again — a new CSV is written.
5. Repeat for each model.

### 6 · Compare all models

```bash
python score.py results/Mistral*.csv results/Llama*.csv results/Gemma*.csv
```

Prints avg quality score and avg tokens/s per model per task.

### 7 · Shut down the instance

```bash
# In the AMD cloud console — stop/terminate the instance immediately after benchmarking.
# Idle GPU time is expensive.
```

---

## Models (progressive plan)

| # | Model | HuggingFace ID |
|---|-------|----------------|
| 1 | Mistral 7B Instruct | `mistralai/Mistral-7B-Instruct-v0.3` |
| 2 | LLaMA 3 8B Instruct | `meta-llama/Meta-Llama-3-8B-Instruct` |
| 3 | Gemma 2 9B Instruct | `google/gemma-2-9b-it` |

Start with model 1, verify the pipeline works end-to-end, then add the rest.

---

## Environment variables

| Variable | Description |
|----------|-------------|
| `VLLM_BASE_URL` | `http://<cloud-ip>:8000/v1` |
| `VLLM_API_KEY` | API key set in `--api-key` when starting vLLM |
| `HF_TOKEN` | HuggingFace token (needed for gated models like LLaMA 3) |
| `CURRENT_MODEL` | HuggingFace model ID currently loaded in vLLM |

Copy `.env.example` → `.env` and fill in your values before running.
