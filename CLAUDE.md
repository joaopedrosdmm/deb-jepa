# Agent instructions for deb-jepa

This fork holds the implementation for João's thesis. Two machines share it
through the GitHub branch `codex/training-readiness`:

| Machine | Role |
| --- | --- |
| Mac | Changes code and documentation. When checked out inside Tese, follow `../agent.md` |
| Training PC (Windows, RTX 3090) | Sets up the environment, runs commands and returns results. It does not change code |

## On the training PC

These rules apply to any session running on the Windows training PC.

- Run Python only through the `deb-jepa` Conda environment, as
  `conda run -n deb-jepa …`. Claude Code's Git Bash does not keep
  `conda activate` between commands. Never install packages into `base`, and
  never change versions pinned in `requirements-lock.txt` beyond the documented
  CUDA Torch swap.
- Do not edit tracked files. Code and documentation changes arrive from the Mac:
  run `git pull` before each run.
- Commit only files under `results/`, with messages such as
  `results: <arm> seed <n>`, and push to `codex/training-readiness`.
  `results/readiness/` and `tune/` stay ignored. Never force-push, rebase or
  switch branches. The first push opens Git Credential Manager; signing in is
  João's step.
- Run only the [verified commands](docs/training-readiness.md#verified-commands)
  and the checks in the
  [training PC section](docs/training-readiness.md#training-pc--reported-1-december-2026-setup-not-yet-run),
  unless João gives a run brief in chat: commit, command, seed, output directory
  and expected duration. GPU and full-length training stay gated until the run
  budget is agreed. The readiness runner accepts only CPU by design; do not
  patch it.
- Use a fresh output directory for every run; the runner refuses to overwrite.
- If a step fails, stop, show the complete error and propose a fix before
  applying it.
- Report observed outputs verbatim, including commands, exit status and the
  final JSON line of each run.
