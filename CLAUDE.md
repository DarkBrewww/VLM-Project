# VLM Project: standing rules for every Claude session and subagent

Research project: object hallucination and visual reliance in small open VLMs (Qwen2.5-VL-3B, InternVL3-2B, LLaVA-1.5-7B). Start from `HANDOFF.md`.

- Results integrity (docs/SPEC.md §1):
  - Never type, guess or round a result into a report by hand. Never edit files in `results/`.
  - Every reported number comes from a script output and is listed in `docs/pipeline/RESULTS.md`.
- Never edit `smoke_test/`, `docs/PLAN.md`, `docs/SPEC.md` or the proposal PDF without the user's approval.
- Windows machine with Git Bash. Use `.venv/Scripts/python` (or `python` once the venv is active), forward slashes, and `pathlib` in code.
- Do not start any command expected to run longer than 10 minutes. Use `--limit` for checks, and leave full runs to the lead's run queue (`docs/pipeline/RUNS.md`).
- No package installs, deletions or git writes unless the lead's approved plan lists them.
