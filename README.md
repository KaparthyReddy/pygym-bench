# pygym-bench

A gym-style RL environment for **coding agents**, with a hidden-test **verifier**, a shaped **reward function**, and a benchmark task suite. Runs entirely locally on Ollama models, with no paid APIs.

## How it works

- `PyGymEnv` exposes `reset()` / `step()`.
- Actions: `edit` (write code), `run_tests` (visible tests, gives feedback), `submit` (hidden tests, ends the episode).
- Reward: `0.8 * hidden_pass_fraction + 0.2 * (all hidden tests pass)`, minus a small per-step cost. Invalid actions and running out of steps are penalised.
- The verifier runs candidate code in an isolated subprocess with timeouts.

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python scripts/run_benchmark.py --agent scripted
python scripts/run_benchmark.py --agent ollama --model llama3.2
```

## Known limitations (v0.1)

The sandbox is process-level isolation, not a security boundary. Hardening it against reward hacking is the subject of the companion repo `reward-hacker-lab`.
