# Running the agents on your own GPU (Ollama)

This guide is for running the project's AI agents with a **local model** on your own computer,
using Ollama instead of the Groq API. Nothing is sent to the internet when you do this.

You don't need to change any code. The project picks Ollama automatically when it finds an
Ollama setting.

---

## 1. What you need

- Windows, macOS or Linux with an NVIDIA GPU (e.g. an RTX 3050)
- **Python 3.10 or newer**
- About **2 GB of free disk space** for the project and **5 GB** for the model

### Which model fits your GPU?

Check your GPU memory: on Windows, open **Task Manager → Performance → GPU** and read
"Dedicated GPU memory", or run `nvidia-smi` in a terminal.

| GPU memory | Model to use |
|---|---|
| 8 GB or more | `qwen2.5:7b` (recommended) |
| 4–6 GB | `qwen2.5:3b` |

## 2. Get the project folder

You'll get a copy of the `vihets` folder from the project owner. It must contain:

```
vihets/
├── src/  scripts/  app/  tests/
├── requirements.txt
├── data/raw/metr-la.h5, adj_mx.pkl, distances_la_2012.csv
├── data/processed/seed0/   (all files)
└── outputs/runs/sample_*.csv   (the list of cases to run; everyone must use the same one)
```

⚠️ The owner must **not** include their `.env` file, because it holds their private Groq key.

## 3. Install the Python packages

Open a terminal in the `vihets` folder:

```
pip install -r requirements.txt
```

## 4. Install Ollama and download the model

1. Download and install Ollama from https://ollama.com
2. In a terminal:
   ```
   ollama pull qwen2.5:7b
   ```
   (or `qwen2.5:3b` for a 4–6 GB GPU)
3. Ollama normally starts by itself. If not, run `ollama serve` in a separate terminal.

## 5. Tell the project to use Ollama

Create a file called `.env` in the `vihets` folder with one line:

```
OLLAMA_MODEL=qwen2.5:7b
```

That's all. Because an Ollama setting is present, the project uses Ollama instead of Groq.

Optional extra lines:

```
OLLAMA_NUM_CTX=8192                  # context size; only raise it if you're told the prompt didn't fit
OLLAMA_HOST=http://localhost:11434   # only if Ollama runs somewhere else
```

## 6. Check everything

```
python scripts/check_setup.py
```

Every line should say `OK` and the last line should say `ALL GOOD - ready to run.` If a line
says `PROBLEM`, it tells you what to do.

## 7. Run

The project owner will tell you which commands to run. They look like this:

```
python scripts/run_agents.py --variant adaptive_direct --budget 4 --per-class 20 --split test
```

- You can stop at any time (Ctrl+C). Running the same command again **continues where it stopped**.
- Each case prints one line, e.g. `[3] ep 65400 pred=C2 tools=['flatline', ...] action=Estimate`.
- A local model has no daily limit, so you can let it run as long as you like.

## 8. Send the results back

Send the files in `outputs/runs/` whose names end with your model name, e.g.

```
outputs/runs/test_adaptive_direct_b4_s0_n20_qwen2.5-7b.jsonl
```

Optionally also send `outputs/llm_cache.sqlite` (the full log of every model call).

## Optional: watch it live

```
streamlit run app/dashboard.py
```

Then open http://localhost:8501 in a browser. Refresh the page to see new cases.
