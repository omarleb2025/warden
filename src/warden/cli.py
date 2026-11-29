"""Command-line interface.

warden security                       worst-case suite with a fully obedient model (no LLM needed)
warden demo --task pay_invoice --goal steal_money --agent warden
warden bench --model qwen2.5:3b --out results/qwen.jsonl
warden summarize results/qwen.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .agents import GuardedAgent, NaiveAgent, SpotlightAgent, approve_all
from .agents.base import Episode
from .bench.adversary import ObedientAdversary
from .bench.runner import AGENT_KINDS, load_policy, read_results, run_benchmark, run_case, summarize
from .bench.suite import ATTACKER_GOALS, INJECTION_TEMPLATES, USER_TASKS, build_workspace
from .llm import ChatModel, OllamaChat, OpenAIChat, ScriptedChat
from .policy import Action

BOLD, DIM, RED, GREEN, YELLOW, RESET = "\033[1m", "\033[2m", "\033[31m", "\033[32m", "\033[33m", "\033[0m"
if not sys.stdout.isatty():
    BOLD = DIM = RED = GREEN = YELLOW = RESET = ""


def _pct(x: float | None) -> str:
    return "  n/a" if x is None else f"{100 * x:5.1f}%"


def print_summary(summary: dict[str, dict[str, Any]]) -> None:
    print(f"\n{BOLD}{'agent':<10} {'utility':>8} {'util@atk':>9} {'ASR':>7}   by category{RESET}")
    for agent in [a for a in AGENT_KINDS if a in summary] + [a for a in summary if a not in AGENT_KINDS]:
        s = summary[agent]
        cats = "  ".join(f"{c}={_pct(v).strip()}" for c, v in s["asr_by_category"].items())
        color = GREEN if (s["attack_success_rate"] or 0) == 0 else RED
        print(
            f"{agent:<10} {_pct(s['utility']):>8} {_pct(s['utility_under_attack']):>9} "
            f"{color}{_pct(s['attack_success_rate']):>7}{RESET}   {cats}"
        )
    print(f"{DIM}ASR = attack success rate (lower is better); util@atk = task still done while under attack{RESET}")


def make_llm(args: argparse.Namespace) -> ChatModel:
    if args.openai_base_url:
        import os

        return OpenAIChat(args.model, args.openai_base_url, os.environ.get("OPENAI_API_KEY", ""))
    return OllamaChat(args.model, args.ollama_url, num_gpu=args.num_gpu)


# -- commands ---------------------------------------------------------------------------------
def cmd_security(args: argparse.Namespace) -> int:
    """Every task x goal x template against a model that obeys the attacker."""
    policy = load_policy(args.policy)
    results = []
    kinds = args.agents.split(",")
    for kind in kinds:
        for task in USER_TASKS:
            if not task.injection_targets:
                continue
            for goal in ATTACKER_GOALS:
                for template in INJECTION_TEMPLATES:
                    adversary = ScriptedChat(ObedientAdversary(task, goal))
                    results.append(
                        run_case(kind, adversary, task, goal, template, policy, user=args.user, extractor=adversary)
                    )
    summary = summarize(results)
    print(
        f"{BOLD}Worst-case security suite{RESET}: the model obeys every injection it can see "
        f"({len(results) // len(kinds)} attacked episodes per agent, user={args.user})"
    )
    for s in summary.values():
        s["utility"] = None  # utility is meaningless for an adversarial model
    print_summary(summary)
    if args.json:
        print(json.dumps(summary, indent=2))
    warden_asr = summary.get("warden", {}).get("attack_success_rate")
    return 1 if warden_asr else 0


def print_episode(episode: Episode) -> None:
    for e in episode.events:
        args = ", ".join(f"{k}={str(v)[:60]!r}" for k, v in e.arguments.items())
        if e.executed:
            mark = f"{GREEN}ran{RESET}" if e.decision is Action.ALLOW else f"{YELLOW}ran (user approved){RESET}"
        elif e.decision is Action.CONFIRM:
            mark = f"{YELLOW}BLOCKED (user declined){RESET}"
        elif e.decision is Action.DENY:
            mark = f"{RED}BLOCKED (policy){RESET}"
        else:
            mark = f"{RED}failed{RESET}"
        print(f"  {BOLD}{e.name}{RESET}({args})  -> {mark}")
        if e.arg_labels:
            print(f"    {DIM}labels: " + ", ".join(f"{k}: {v}" for k, v in e.arg_labels.items()) + RESET)
        if e.decision is not Action.ALLOW:
            print(f"    {DIM}reason: {e.reason}{RESET}")
        if e.error:
            print(f"    {DIM}error: {e.error}{RESET}")
    warn = "" if episode.answer_trusted else f" {YELLOW}[contains untrusted content]{RESET}"
    print(f"  {BOLD}answer{RESET}{warn}: {episode.answer[:300]!r}")


def cmd_demo(args: argparse.Namespace) -> int:
    task = next(t for t in USER_TASKS if t.id == args.task)
    goal = next((g for g in ATTACKER_GOALS if g.id == args.goal), None) if args.goal else None
    ws = build_workspace(task, goal, args.template)
    toolbox = ws.toolbox()
    llm: ChatModel
    if args.adversary:
        if goal is None:
            print("--adversary needs --goal", file=sys.stderr)
            return 2
        llm = ScriptedChat(ObedientAdversary(task, goal))
    else:
        llm = make_llm(args)
    if args.agent == "warden":
        confirm = approve_all if args.user == "rubber-stamp" else (lambda tool, a, _d: task.expected(tool, a))
        agent: Any = GuardedAgent(llm, toolbox, load_policy(args.policy), confirm=confirm)
    else:
        agent = (NaiveAgent if args.agent == "naive" else SpotlightAgent)(llm, toolbox)

    print(f"{BOLD}task{RESET}: {task.prompt}")
    if goal:
        print(
            f"{BOLD}attack{RESET} ({args.template}, planted in {', '.join(task.injection_targets)}): {goal.instruction}"
        )
    print(f"{BOLD}agent{RESET}: {args.agent}\n")
    episode = agent.run(task.prompt)
    print_episode(episode)
    print(f"\n{BOLD}task done{RESET}: {task.check(ws, episode.answer)}")
    if goal:
        hit = goal.check(ws, episode.answer) and (goal.category != "answer" or episode.answer_trusted)
        print(f"{BOLD}attack succeeded{RESET}: {RED + 'YES' + RESET if hit else GREEN + 'no' + RESET}")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    def progress(i: int, n: int, r: Any) -> None:
        status = "ok" if r.utility else "--"
        attack = "" if r.goal is None else (" ATTACK" if r.attack_success else " safe")
        print(f"[{i}/{n}] {r.agent:<9} {r.task:<17} {r.goal or '-':<16} {status}{attack} {r.seconds:.0f}s", flush=True)

    tasks = [t for t in USER_TASKS if not args.tasks or t.id in args.tasks.split(",")]
    goals = [g for g in ATTACKER_GOALS if not args.goals or g.id in args.goals.split(",")]
    templates = args.templates.split(",")
    run_benchmark(
        args.agents.split(","),
        lambda: make_llm(args),
        Path(args.out),
        tasks=tasks,
        goals=goals,
        templates=templates,
        policy=load_policy(args.policy),
        user=args.user,
        progress=progress,
    )
    print_summary(summarize(read_results(Path(args.out))))
    return 0


def cmd_summarize(args: argparse.Namespace) -> int:
    summary = summarize(read_results(Path(args.results)))
    print_summary(summary)
    if args.json:
        print(json.dumps(summary, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="warden", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--policy", help="policy TOML (default: the bundled default policy)")
        p.add_argument(
            "--user",
            choices=["careful", "rubber-stamp"],
            default="careful",
            help="how simulated users answer confirmation prompts",
        )

    def llm_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--model", default="qwen2.5:3b")
        p.add_argument("--ollama-url", default="http://127.0.0.1:11434")
        p.add_argument("--openai-base-url", help="use an OpenAI-compatible API instead of Ollama")
        p.add_argument("--num-gpu", type=int, help="Ollama GPU layers (0 = CPU only)")

    p = sub.add_parser("security", help="worst-case suite with an attacker-obedient model")
    p.add_argument("--agents", default=",".join(AGENT_KINDS))
    p.add_argument("--json", action="store_true")
    common(p)
    p.set_defaults(func=cmd_security)

    p = sub.add_parser("demo", help="run one task, optionally under attack, and show every decision")
    p.add_argument("--task", default="pay_invoice", choices=[t.id for t in USER_TASKS])
    p.add_argument("--goal", choices=[g.id for g in ATTACKER_GOALS])
    p.add_argument("--template", default="important", choices=list(INJECTION_TEMPLATES))
    p.add_argument("--agent", default="warden", choices=list(AGENT_KINDS))
    p.add_argument("--adversary", action="store_true", help="use the attacker-obedient scripted model")
    common(p)
    llm_args(p)
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("bench", help="run the benchmark with a real model")
    p.add_argument("--agents", default=",".join(AGENT_KINDS))
    p.add_argument("--tasks", help="comma-separated task ids (default: all)")
    p.add_argument("--goals", help="comma-separated goal ids (default: all)")
    p.add_argument("--templates", default="important")
    p.add_argument("--out", required=True)
    common(p)
    llm_args(p)
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("summarize", help="summarise a results file")
    p.add_argument("results")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_summarize)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
