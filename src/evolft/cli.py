"""CLI entrypoints for Frontier-assisted continuous fine-tuning."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from evolft.colab_runner import run_on_colab
from evolft.dashboard import render_dashboard_html, serve_dashboard
from evolft.engine import ContinuousFTLoop
from evolft.registry import list_builtin_tasks, load_task_spec
from evolft.storage import RunStorage
from evolft.trainer import build_trainer
from evolft.types import RunConfig


def _parse_interpolation_alphas(raw: list[str] | str | None) -> list[float]:
    if raw is None:
        return [1.0, 0.5, 0.25]
    tokens = [raw] if isinstance(raw, str) else list(raw)
    alphas: list[float] = []
    for token in tokens:
        for part in str(token).split(","):
            cleaned = part.strip()
            if cleaned:
                alphas.append(float(cleaned))
    return alphas or [1.0, 0.5, 0.25]


def execute_run(config: RunConfig) -> dict:
    task = load_task_spec(config.task)
    trainer = build_trainer(config)
    storage = RunStorage(config.run_dir)
    loop = ContinuousFTLoop(
        config=config,
        task=task,
        trainer=trainer,
        storage=storage,
    )
    return loop.run()


def _add_run_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--task", default="json_extract", help="Built-in task or module/file:attr")
    parser.add_argument(
        "--model",
        default="unsloth/Qwen2.5-14B-Instruct-bnb-4bit",
        help="HF model ID (e.g. unsloth/Qwen2.5-14B-Instruct-bnb-4bit, unsloth/Qwen3-30B-A3B)",
    )
    parser.add_argument("--trainer", choices=["grpo", "dpo", "mock"], default="grpo")
    parser.add_argument("--generations", type=int, default=3, help="Exploration/FT cycles")
    parser.add_argument("--problems-per-gen", type=int, default=8, help="Problems per exploration round")
    parser.add_argument("--replay-ratio", type=float, default=0.20)
    parser.add_argument(
        "--num-generations",
        type=int,
        default=4,
        help="Local rollouts per prompt (G in GRPO / K in DPO)",
    )
    parser.add_argument("--max-steps-per-gen", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--max-seq-length", type=int, default=RunConfig.max_seq_length)
    parser.add_argument("--max-completion-length", type=int, default=RunConfig.max_completion_length)
    parser.add_argument("--min-promotion-delta", type=float, default=0.0)
    parser.add_argument("--holdout-limit", type=int, default=None)
    parser.add_argument("--use-vllm", action="store_true")
    parser.add_argument("--run-dir", default="runs/default")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--frontier-base-url", help="OpenAI-compatible API base URL")
    parser.add_argument("--frontier-model", help="Frontier model for proposals, solving, and judging")
    parser.add_argument(
        "--openrouter-distillation-provider",
        help="Pin OpenRouter requests to a provider that allows text distillation",
    )
    parser.add_argument("--frontier-api-key", help="Defaults to OPENAI_API_KEY")
    parser.add_argument("--frontier-retries", type=int, default=2)
    parser.add_argument("--enable-frontier-judge", action="store_true")
    parser.add_argument("--sft-score-margin", type=float, default=0.15)
    parser.add_argument("--min-grpo-problems", type=int, default=2)
    parser.add_argument("--min-sft-examples", type=int, default=2)
    parser.add_argument("--max-explore-rounds-per-cycle", type=int, default=4)

    parser.add_argument(
        "--no-zero-var-filter",
        action="store_true",
        help="Disable DAPO dynamic zero-variance rollout filtering",
    )
    parser.add_argument(
        "--no-sft-bridge",
        action="store_true",
        help="Disable verified-completion SFT micro-bridge before RL",
    )
    parser.add_argument(
        "--kl-beta",
        type=float,
        default=0.04,
        help="Base GRPO KL penalty beta (scales up automatically on rollback streaks)",
    )
    parser.add_argument(
        "--interpolation-alphas",
        nargs="+",
        default=None,
        help="Candidate LoRA Soup blend alphas, e.g. '1.0,0.5,0.25' or '1.0 0.5 0.25'",
    )
    parser.add_argument(
        "--audit-every-n-gens",
        type=int,
        default=2,
        help="Run Tier-2 Audit Bench every N FT cycles (default: 2)",
    )
    parser.add_argument(
        "--max-anchor-regressions",
        type=int,
        default=0,
        help="Maximum allowed regressions on previously passed dev-anchor items (default: 0)",
    )


def _config_from_args(args: argparse.Namespace) -> RunConfig:
    return RunConfig(
        task=args.task,
        model_name=args.model,
        trainer=args.trainer,
        generations=args.generations,
        problems_per_gen=args.problems_per_gen,
        replay_ratio=args.replay_ratio,
        num_generations=args.num_generations,
        max_steps_per_gen=args.max_steps_per_gen,
        learning_rate=args.learning_rate,
        lora_rank=args.lora_rank,
        max_seq_length=args.max_seq_length,
        max_completion_length=args.max_completion_length,
        min_promotion_delta=args.min_promotion_delta,
        holdout_limit=args.holdout_limit,
        use_vllm=args.use_vllm,
        run_dir=args.run_dir,
        seed=args.seed,
        frontier_base_url=args.frontier_base_url,
        frontier_model=args.frontier_model,
        openrouter_distillation_provider=args.openrouter_distillation_provider,
        frontier_api_key=args.frontier_api_key,
        frontier_retries=args.frontier_retries,
        enable_frontier_judge=args.enable_frontier_judge,
        sft_score_margin=args.sft_score_margin,
        min_grpo_problems=args.min_grpo_problems,
        min_sft_examples=args.min_sft_examples,
        max_explore_rounds_per_cycle=args.max_explore_rounds_per_cycle,
        filter_zero_variance=not args.no_zero_var_filter,
        enable_sft_bridge=not args.no_sft_bridge,
        kl_beta=args.kl_beta,
        interpolation_alphas=_parse_interpolation_alphas(args.interpolation_alphas),
        audit_every_n_gens=args.audit_every_n_gens,
        max_anchor_regressions=args.max_anchor_regressions,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evolft",
        description="Frontier exploration and continuous fine-tuning of a local champion.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("tasks", help="List built-in verifiable TaskSpecs")

    run_p = sub.add_parser("run", help="Run Continuous FT locally (or inside Colab)")
    _add_run_arguments(run_p)

    colab_p = sub.add_parser("colab-run", help="Provision Colab GPU via colab CLI and run FT")
    _add_run_arguments(colab_p)
    colab_p.add_argument("--gpu", default="A100", help="Colab GPU (A100, H100, L4, T4)")
    colab_p.add_argument("--no-gpu-fallback", action="store_true")
    colab_p.add_argument("--high-mem", action="store_true", help="Request high-RAM Colab shape")
    colab_p.add_argument("--session", default=None, help="Explicit Colab session name")
    colab_p.add_argument("--keep-vm", action="store_true", help="Keep Colab VM running after completion")

    dash_p = sub.add_parser("dashboard", help="Render or serve the Live Dashboard")
    dash_p.add_argument("--run-dir", default="runs/default")
    dash_p.add_argument("--host", default="127.0.0.1")
    dash_p.add_argument("--port", type=int, default=8765)
    dash_p.add_argument("--static-only", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "tasks":
        for name, desc in list_builtin_tasks():
            print(f"- {name}: {desc}")
        return 0

    if args.command == "run":
        cfg = _config_from_args(args)
        execute_run(cfg)
        return 0

    if args.command == "colab-run":
        cfg = _config_from_args(args)
        run_on_colab(
            cfg,
            gpu=args.gpu,
            high_mem=args.high_mem,
            session_name=args.session,
            keep_vm=args.keep_vm,
            allow_gpu_fallback=not args.no_gpu_fallback,
        )
        return 0

    if args.command == "dashboard":
        run_dir = Path(args.run_dir)
        storage = RunStorage(run_dir)
        out_path = storage.write_dashboard(
            render_dashboard_html(run_dir, live_poll=not args.static_only)
        )
        print(f"[evolft] Wrote dashboard to {out_path}")
        if not args.static_only:
            serve_dashboard(run_dir, host=args.host, port=args.port)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
