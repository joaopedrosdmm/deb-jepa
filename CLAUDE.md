# Agent instructions for deb-jepa

This fork holds the implementation for João's thesis. It is shared through the
GitHub branch `codex/training-readiness`.

| Machine | Role |
| --- | --- |
| Training PC (Windows 11, RTX 3090) | Since 2 December 2026 the main machine: changes code and documentation, and runs training |
| Mac | May still change code and documentation. When checked out inside Tese, follow `../agent.md` |

Whichever machine works, run `git pull` first and never force-push, rebase or
switch branches.

## On the training PC

- Run Python only through the `deb-jepa` Conda environment, as
  `conda run -n deb-jepa …`. The conda in use is the existing Anaconda install
  (`C:\Users\joaop\anaconda3\Scripts\conda.exe`; not on PATH in agent shells).
  `conda run` rejects `python -c` arguments containing newlines; write a script
  file instead. Never install packages into `base`, and never change versions
  pinned in `requirements-lock.txt` beyond the documented CUDA Torch swap.
- Code changes are allowed. Keep upstream-source edits minimal, explain them in
  [docs/training-readiness.md](docs/training-readiness.md), and keep CPU
  behaviour unchanged unless João agrees otherwise. Run
  `python -m unittest discover -s tests` before every commit.
- Commit code as `fix:`/`feat:`/`docs:` and results as
  `results: <arm> seed <n>`. `results/readiness/` and `tune/` stay ignored.
  The first push opens Git Credential Manager; signing in is João's step.
- Training uses `python -m project_code.train.run_full` (see
  [Full training](docs/training-readiness.md#full-training)). Before a run,
  state the commit, command, seed, output directory and expected duration.
  The run budget is what this PC can run; João chooses arms and seeds.
- E0 and every arm compared with it run on this PC: Windows 11, driver 610.88,
  Torch `2.5.1+cu124`. Do not mix machines or devices within one comparison.
- Use a fresh output directory for every run; the runners refuse to overwrite.
- If a step fails, stop, show the complete error and propose a fix before
  applying it.
- Report observed outputs verbatim, including commands, exit status and the
  final JSON line of each run.
