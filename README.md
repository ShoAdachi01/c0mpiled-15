# evolft

**Frontier 常駐（全問並走・直接出題・自己修正リトライ）× Local 単一 Champion LoRA 継続 FT（データ蓄積トリガー）**

## Architecture

1. **Phase A · Explore → Parallel → Verify → Buffer.** Frontier proposes problems directly from seeds, recent scores, and verifier failures. Proposals retain the chosen seed’s inputs and verifier metadata. Each round mixes proposals with seed replay. Frontier attempts every selected problem while Local samples multiple answers from the current Champion. `TaskSpec.verify()` scores the answers and provides feedback for Frontier’s self-correction retries. An optional Frontier judge reviews verifier-passing answers. A novel proposal enters the training pools only if Frontier passes it.
2. **Phase B · SFT + GRPO.** The persistent buffer collects Local rollout groups with both passes and failures for GRPO. It also collects verified Frontier answers for SFT when all Local attempts fail or Frontier beats the best Local score by the configured margin. Reaching either enabled pool’s minimum triggers fine-tuning. If the exploration round cap is reached first, the data carries forward. When both types of data are available, a short SFT bridge precedes GRPO. SFT can run by itself when there are no usable GRPO problems. `--trainer dpo` selects DPO in place of GRPO.
3. **Two-tier Eval Gate + LoRA Soup.** Tier 1 checks the Challenger on a fixed development holdout for improvement and regressions on previously passed items. It tries the full Challenger first, then configured blends of Challenger and Champion LoRA weights. The first passing candidate becomes the sole active Champion. If all fail, the previous Champion is restored. When an audit set is available, Tier 2 periodically records the effective Champion’s generalization score. Promotion is decided by Tier 1.

## Local mock quickstart

The mock trainer and mock Frontier exercise the loop on CPU without API credentials. Mock Frontier replays seed problems.

```bash
uv run evolft tasks
uv run evolft run --task json_extract --trainer mock --generations 3 --run-dir runs/smoke
uv run evolft dashboard --run-dir runs/smoke
```

The dashboard defaults to `http://127.0.0.1:8765`. Use `--static-only` to render HTML without serving it. The run directory holds `config.json`, `state.json`, `buffer.json`, `ledger.jsonl`, `dashboard.html`, and Champion checkpoints under `adapters/`. Resume with the same run directory, task, trainer, and model. Set `--generations` to the desired total cycle count.

## OpenAI-compatible Frontier

Set `OPENAI_API_KEY` in the environment if your provider requires authentication. Supply the base URL and model together. evolft appends `/chat/completions` to the base URL.

```bash
uv run --extra gpu evolft run \
  --task json_extract --trainer grpo \
  --frontier-base-url https://your-provider.example/v1 \
  --frontier-model your-frontier-model \
  --run-dir runs/frontier
```

`--model` selects the Local base model for QLoRA. The default is `unsloth/Qwen2.5-14B-Instruct-bnb-4bit`.

| Flag | Default | Behavior |
| --- | --- | --- |
| `--frontier-api-key` | `OPENAI_API_KEY` | Overrides the environment key when supplied. |
| `--frontier-retries` | `2` | Max self-correction attempts after the initial answer fails verification. |
| `--enable-frontier-judge` | Off | Use the same Frontier model to review verifier-passing exploration answers. |
| `--problems-per-gen` / `--num-generations` | `8` / `4` | Target problems per exploration round and Local samples per prompt, respectively. |
| `--replay-ratio` | `0.20` | Target share of seed replay in each round. |
| `--min-grpo-problems` / `--min-sft-examples` | `2` / `2` | Either threshold can trigger fine-tuning. |
| `--sft-score-margin` | `0.15` | Required Frontier score advantage when at least one Local answer passes. |
| `--max-explore-rounds-per-cycle` | `4` | Exploration cap before deferring fine-tuning to a later cycle. |
| `--interpolation-alphas` | `1.0,0.5,0.25` | Challenger weights to try in LoRA Soup. |
| `--max-anchor-regressions` / `--audit-every-n-gens` | `0` / `2` | Allowed Tier 1 anchor regressions and Tier 2 audit interval in fine-tuning cycles. |

## Tasks and PowerPcbTask

`json_extract` verifies structured extraction. `python_code` verifies Python solutions against test cases. Custom tasks can be loaded as `module:attr` or `path/to/task.py:Attr` and implement `TaskSpec` by supplying seed problems, a holdout, and a verifier.

`PowerPcbTask` verifies DC–DC converter circuit and PCB layout co-design with design-rule checks and transient simulation. Install `ngspice` to use its SPICE backend. Set `POWER_PCB_BACKEND=ngspice` to require it. The default `auto` uses the ODE fallback when `ngspice` is unavailable.

```bash
uv run --extra gpu evolft run \
  --task src/power_pcb/task.py:PowerPcbTask --trainer grpo \
  --frontier-base-url https://your-provider.example/v1 \
  --frontier-model your-frontier-model \
  --run-dir runs/power_pcb
```

SVG and KiCad snapshots default to `runs/pcb_snapshots`. Set `POWER_PCB_SNAPSHOT_DIR` to choose another location.

## Colab GPU

With an authenticated `colab` CLI on your PATH, run the following from the repo root. `colab-run` uploads the workspace, installs GPU dependencies on the VM, attempts to install `ngspice`, and downloads the run artifacts. It stops the VM by default. Use `--keep-vm` to keep the session running. For a Frontier endpoint, pass the same flags as for `run` and use an endpoint reachable from the Colab VM.

```bash
uv run evolft colab-run --gpu A100 --task json_extract --trainer grpo --run-dir runs/colab
```

You can also open [the Colab notebook](notebooks/evolft_colab.ipynb) in a GPU runtime. It runs `evolft run` on the VM and writes checkpoints directly to Google Drive.

## Modal GPU

The PowerPCB comparison runs Gemma 4 E4B on one A100, with ngspice and
DeepSeek V4.1 Flash 1017 through OpenRouter's PrimeIntellect route.
Authenticate the Modal CLI or set `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`.
Set `OPENROUTER_API_KEY` in the launch environment.

```bash
uv tool run --from modal modal run --detach scripts/modal_trial.py --run-id gemma4-power-pcb
```

The `evolft-power-pcb-a100` Modal Volume keeps the baseline, cycle records,
PCB snapshots, and any promoted adapters under `runs/<run-id>/`. Once the
previous job ends, reuse its run ID and pass `--cycles` with the desired total
cycle count to continue from its checkpoint.
