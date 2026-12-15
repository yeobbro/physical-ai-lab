# physical-ai-lab

A small end-to-end robot-learning loop in simulation: generate demonstrations, check their quality, train a policy, evaluate it.

Work in progress. See `docs/superpowers/specs/` for the design and `docs/decisions/stage0.md` for the environment decisions.

## Setup

```bash
uv sync
MUJOCO_GL=glfw uv run python scripts/stage0_smoke.py
```
