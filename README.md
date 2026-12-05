# evolft × PowerPCB

**Continuous Post-Training Software Factory for Data-Center Power PCB Optimization**

---

## 1. The Problem
- **Data-Center Power & Cooling Bottleneck:** AI data centers are power-constrained. Every watt lost in `48V → 12V → Point-of-Load` power-conversion PCBs turns into heat that must be paid for twice—once in wasted electricity, and again in cooling.
- **Why Current PCB Workflows Fall Short:** Manual layout + SPICE iteration takes weeks, while **one-shot LLMs** generate sub-optimal boards with wide hot loops, high switching ripple, transient voltage drops, and avoidable conduction/switching losses.

---

## 2. Our Solution
`evolft × PowerPCB` turns PCB optimization into a **continuous, physics-verified post-training loop**:
- **Physics-Gated Exploration:** A Frontier Advisor and Local Champion generate candidate layouts scored by **Geometry DRC** (bounds, clearances, hot-loop inductance `L_par`) and **Circuit Simulation** (`ngspice` SPICE / ODE transient solver).
- **Continuous Fine-Tuning (`SFT + GRPO + LoRA Soup`):** Verified improvements and contrastive rollouts feed a persistent buffer that fine-tunes the local model and promotes a new Champion only when it passes holdout benchmarks with zero regressions.

---

## 3. Impact & Market (TAM)
- **Verified Efficiency Gain:** On the `12V → 5V @ 3A` (`15 W`) buck benchmark, optimization across 240 iterations raises efficiency from **`90.99%` (`1.48 W` loss, `FAIL`)** to **`96.11%` (`0.60 W` loss, `PASS`)**—cutting wasted heat by **59%**.
- **Fleet Cost Savings:** Saving `0.87 W` per board across **10,000 units** running 24/7 at `$0.15/kWh` saves **`~76,212 kWh/yr` (`$11,432/yr`)** in direct electricity alone (excluding data-center cooling).
- **Market & TAM:** Built for **hyperscale AI data-center power shelves, server ODMs, and industrial/robotics power electronics**—where millions of DC–DC modules ship annually and every 1% efficiency gain compounds into megawatts and millions of dollars saved.
- **Real Hardware Artifacts:** Demonstrates live 3D KiCad `.glb` assemblies (`t123yh/atx48`, 115 parts, 516 traces, 184 vias) and Texas Instruments `PMP23340` (1.1kW 48V-to-12V GaN) 2D Gerber layouts.

---

## 4. Architecture

![evolft × PowerPCB Architecture](docs/architecture.svg)

1. **(a) Spec & Seed Intake (`src/power_pcb/benchmarks.py`):** Supplies `PowerSpec` targets and non-regression holdout anchors.
2. **(b) Exploration & Buffer (`src/evolft/engine.py`, `advisor.py`, `buffer.py`):** Frontier retries with `verify()` feedback while Local Champion samples rollouts into GRPO + SFT pools.
3. **(c) Fine-Tuning & LoRA Soup (`src/evolft/trainer.py`, `evaluator.py`):** Runs SFT bridge + GRPO/DPO and tests LoRA blends (`1.0, 0.5, 0.25`) against the Tier 1 Holdout Gate.
4. **(d) Verification Cascade (`src/power_pcb/`):** Executes DRC + SPICE/ODE simulation and exports `.kicad_pcb`, `.svg`, and `.glb` artifacts.

---

## 5. Quickstart

### Interactive 3D PCB Evolution & Architecture UI
```bash
# Terminal 1 — FastAPI Backend (:8000)
uv run uvicorn backend.pcb_server:app --host 127.0.0.1 --port 8000

# Terminal 2 — React + Three.js Frontend (:5173)
cd frontend && npm install && npm run dev -- --port 5173
```
Open **`http://127.0.0.1:5173/`**.

### `evolft` Training & Verification CLI
```bash
uv run evolft tasks
uv run --extra gpu evolft run \
  --task src/power_pcb/task.py:PowerPcbTask --trainer grpo \
  --frontier-base-url https://your-provider.example/v1 \
  --frontier-model your-frontier-model \
  --run-dir runs/power_pcb
uv run pytest
```
