# evolft × PowerPCB

**Continuous Post-Training Software Factory for Data-Center Power PCB Optimization**

![evolft × PowerPCB 3D Demo](image.png)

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

## 3. Impact, Market & TAM
- **Global Data-Center Electricity Problem (IEA):** Global data centers consumed **~415 TWh in 2024** and **~485 TWh in 2025** (+17% YoY), projected to reach **~945–1,000 TWh by 2030** due to AI workloads. At `$0.10–$0.15/kWh`, that is **$48.5B–$72.7B/yr** in global data-center electricity spend today.
- **What Just 1% Optimization Saves:** Improving power-delivery efficiency by **just 1%** globally saves **~4.85 TWh/yr** (**$485M–$727M/yr** in direct electricity, excluding cooling), growing to **~9.45 TWh/yr ($945M–$1.4B/yr)** by 2030.
- **Hardware TAM (2026):**
  - **Data-Center Power Infrastructure:** **$25.8B – $38.8B/yr** (Grand View Research / MarketsandMarkets)
  - **Global DC–DC Converter Market:** **$14.1B – $15.45B/yr** (IMARC / Precedence Research)
- **Our Revenue Opportunity:** Capturing just **1%–10% of the value created by a 1% efficiency gain** (`$485M/yr` in savings) represents a **$4.85M – $48.5M ARR** wedge—or **$5M–$20M ARR** from just 20 hyperscale/ODM customers at `$250k–$1M/yr` enterprise licensing.
- **Verified Benchmark Result:** On our `12V → 5V @ 3A` (`15 W`) buck benchmark (`seed_l1_12v_5v_3a`), 240 iterations lift efficiency from **`90.99%` (`1.48 W` loss, `FAIL`)** to **`96.11%` (`0.60 W` loss, `PASS`)**—cutting wasted heat by **59%** and saving **`~76,212 kWh/yr` (`$11,432/yr`)** per 10,000 units at `$0.15/kWh`.
- **Real Hardware Artifacts:** Renders live 3D KiCad `.glb` assemblies (`t123yh/atx48`, 115 parts, up to 516 traces & 184 vias) and Texas Instruments `PMP23340` (1.1kW 48V-to-12V GaN) 2D Gerber layouts.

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
