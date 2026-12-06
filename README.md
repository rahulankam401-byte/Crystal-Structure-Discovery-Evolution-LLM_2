# CrystalForge AI — Crystal Structure Discovery with Evolution-Guided Large Language Models

A scientific crystal structure discovery platform built around **Adaptive Diversity-Aware Mutation**, combining dataset reference retrieval, Pymatgen crystallographic validation, optional LLM/rule-based modification proposals, ML potential screening (CHGNet with an automatic CPU-friendly surrogate fallback), paired Fixed-vs-Adaptive benchmarking, a FastAPI backend, and the **CrystalForge AI** 7-page React + 3Dmol.js dashboard.

---

## Primary Research Contribution: Adaptive Diversity-Aware Mutation

At each generation $t$, the controller monitors population **validity rate** $v_t \in [0, 1]$ and **structural diversity** $d_t \in [0, 1]$, updating mutation strength $\sigma_t \in [\sigma_{\min}, \sigma_{\max}]$ with single-step bound $|\Delta \sigma| \le 0.25$:

- **Low validity** ($v_t < 0.65$): Dampen mutation strength $\sigma_{t+1} = \sigma_t (1 - \alpha_v (0.65 - v_t))$ to restore geometric/chemical validity.
- **High validity & low diversity** ($v_t \ge 0.85,\ d_t < 0.25$): Boost mutation strength $\sigma_{t+1} = \sigma_t + \alpha_d (0.25 - d_t) + 0.10$ to escape structural collapse.
- **Good validity & good diversity** ($v_t \ge 0.65,\ d_t \ge 0.40$): Moderately refine $\sigma_{t+1} = 0.92\,\sigma_t$ for local basin exploitation.

---

## Folder Structure

- `datasets/`: `mp20/`, `perov_5/`, `carbon_24/` (`train.csv`, `val.csv`, `test.csv`), and `matbench_mp_gap/mp_gap.json`.
- `data/`: `processed/` (`dataset_summary_report.json`), `reference_structures/`, `generated_structures/`.
- `backend/`:
  - `api/`: FastAPI schemas, background job manager, CIF/POSCAR/graph routes.
  - `data/`: Auto-detecting dataset loader, preprocessing, duplicate detection, reference selector.
  - `crystal/`: Composition-aware structure generator, modifier, periodic-boundary validator, CIF/POSCAR exporter.
  - `llm/`: Optional Gemini/OpenAI client + Pymatgen-validated proposal engine + rule-based fallback.
  - `screening/`: CHGNet/surrogate energy & force screener (with caching), relaxer (with before/after comparison), and honest `E_hull` phase-diagram analyzer.
  - `evolution/`: Normalized fitness, diversity, selection, crossover, adaptive mutation controller, and engine.
  - `evaluation/`: Discovery metrics, paired fair A/B benchmark runner, and 6 comparison chart generators.
- `frontend/`: **CrystalForge AI** React + Vite app with **3Dmol.js** and 7 views:
  1. Discovery Dashboard
  2. Dataset Explorer
  3. Crystal Viewer (3Dmol.js)
  4. Candidate Results
  5. Evolution History
  6. Fixed vs Adaptive Benchmark
  7. Research Metrics
- `results/`: Exported `.cif`, `.vasp` (POSCAR), candidate JSONs, metrics JSONs, 6 comparison PNGs in `results/graphs/`, and `results/benchmark/{benchmark_report.json, benchmark_summary.csv}`.
- `experiments/`: Paired JSON traces in `fixed_mutation/` and `adaptive_mutation/`.
- `tests/`: Pytest suite (`test_datasets.py`, `test_validation.py`, `test_chgnet.py`, `test_evolution.py`).

---

## Installation & Execution (Windows)

### 1. Backend Python Setup

```powershell
copy .env.example .env
pip install -r requirements.txt
```

> **Note on CHGNet**: If `torch`, `ase`, and `chgnet` are installed, `SCREENING_BACKEND=auto` uses CHGNet on CPU/GPU; otherwise it automatically uses the built-in Morse/electronegativity surrogate screener. Neither screening mode is claimed to be DFT or experimental proof of stability, and `E_above_hull` is reported as `unavailable` unless compatible competing-phase `PhaseDiagram` entries are present.

### 2. Run CLI Discovery or Paired Benchmark

```powershell
# Element-system search (explores multiple stoichiometries)
python run_discovery.py --elements "Li Fe O" --dataset mp20 --population 8 --generations 4

# Fixed-formula search
python run_discovery.py --target SrTiO3 --dataset perov_5 --population 8 --generations 4

# Fair Fixed vs. Adaptive benchmark (saves CSV, JSON, and 6 PNG charts)
python run_discovery.py --benchmark --population 6 --generations 4
```

### 3. Start Backend API Server

```powershell
python run_server.py
```

API docs available at `http://localhost:8000/docs`.

### 4. Start CrystalForge AI Frontend

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

### 5. Run Full Test Suite

```powershell
python -m pytest -v
```
