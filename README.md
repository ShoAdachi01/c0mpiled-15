# evolft × PowerPCB

**Continuous Post-Training Software Factory for Physics-Verified Power Electronics PCB Design**

---

## 1. The Problem
General-purpose LLMs can write software, but one-shot hardware generation fails in the physical world. When an LLM designs a DC–DC power-supply PCB, naive layouts suffer from high hot-loop parasitic inductance, excessive voltage ripple, load-step transient drops, and wasted electrical energy turned into heat. Across thousands of boards running 24/7 in data centers or industrial fleets, even ~1 W of unnecessary power loss per module wastes tens of thousands of kWh per year.

## 2. Our Solution & Impact
`evolft × PowerPCB` closes the loop between **continuous LLM post-training** and **deterministic hardware physics verification**:
- **Never trusts unverified layouts:** Every candidate PCB is checked against **Stage 1 Geometry & DRC** (board bounds, clearances, trace widths, hot-loop inductance `L_par`) and **Stage 2 Circuit Simulation** (`ngspice` SPICE or ODE transient solver).
- **Self-improving software factory:** Frontier exploration + Local Champion rollouts feed an **SFT + GRPO** replay buffer, fine-tune a local LoRA Challenger, and only promote a new Champion (via **LoRA Soup** interpolation `α ∈ {1.0, 0.5, 0.25}`) if it beats the holdout benchmark with zero regressions.
- **Measurable electricity & cost savings:** On the `12V → 5V @ 3A` (`15 W`) buck converter benchmark (`seed_l1_12v_5v_3a`), optimization across 240 iterations improves efficiency from **`90.99%` (`1.48 W` loss, `FAIL`)** to **`96.11%` (`0.60 W` loss, `PASS`)**—cutting wasted heat by **59%** and saving **~76,212 kWh/yr (`$11,432/yr`)** across a 10,000-unit 24/7 fleet at `$0.15/kWh` (excluding cooling overhead).
- **Real Data-Center Hardware Visualization:** Renders progressive KiCad 10.0.8 3D `.glb` assemblies (`t123yh/atx48`, 115 parts, up to 516 traces & 184 vias) alongside Texas Instruments `PMP23340` (1.1kW 48V-to-12V GaN) 2D Gerber layouts.

---

## 3. Architecture

![evolft × PowerPCB Architecture](docs/architecture.svg)

1. **(a) Spec & Seed Intake (`src/power_pcb/benchmarks.py`):** Supplies `PowerSpec` constraints (`Vin`, `Vout`, `I_load`, `max_ripple_mv`, `max_transient_mv`, `target_efficiency`, DRC bounds) and fixed holdout anchors.
2. **(b) Exploration & Persistent Buffer (`src/evolft/engine.py`, `advisor.py`, `buffer.py`):**
   - A **Frontier Advisor** proposes problems and retries with `PowerPcbTask.verify()` feedback.
   - The **Local Champion** samples candidate designs in parallel.
   - Contrastive pass/fail rollout groups enter the **GRPO** pool; Frontier wins (`>= 0.15` score margin) enter the **SFT** pool.
3. **(c) Continuous Fine-Tuning & LoRA Soup (`src/evolft/trainer.py`, `evaluator.py`):**
   - Reaching pool thresholds triggers an **SFT bridge + GRPO** (or DPO) update.
   - **Tier 1 Holdout Gate** tests the Challenger and LoRA Soup blends (`1.0, 0.5, 0.25`), promoting the first passing candidate or rolling back cleanly.
4. **(d) Verification Cascade (`src/power_pcb/geometry.py`, `simulator.py`, `scoring.py`, `renderer.py`):**
   - Runs DRC, transient circuit simulation, tiered scoring `[0.0, 1.0]`, and exports `.svg` + `.kicad_pcb` artifacts.

---

## 4. Quickstart

### Run the Interactive 3D PCB Evolution & Architecture Demo
**Terminal 1 — FastAPI Backend (`:8000`):**
```bash
uv run uvicorn backend.pcb_server:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — React + Three.js Frontend (`:5173`):**
```bash
cd frontend
npm install
npm run dev -- --port 5173
```
Open **`http://127.0.0.1:5173/`** to watch the live 240-iteration 3D KiCad PCB evolution, 2D Gerber CAD view, electricity/cost savings, and animated architecture loop.

### Run the `evolft` Training & Verification CLI
```bash
# List available tasks
uv run evolft tasks

# Run PowerPCB continuous fine-tuning with a Frontier endpoint + GPU
uv run --extra gpu evolft run \
  --task src/power_pcb/task.py:PowerPcbTask --trainer grpo \
  --frontier-base-url https://your-provider.example/v1 \
  --frontier-model your-frontier-model \
  --run-dir runs/power_pcb

# Run PowerPCB + evolft test suite
uv run pytest
```
*(Optional: install `ngspice` and set `POWER_PCB_BACKEND=ngspice` to use SPICE instead of the built-in ODE solver; see [`notebooks/evolft_colab.ipynb`](notebooks/evolft_colab.ipynb) for Colab A100 execution.)*
