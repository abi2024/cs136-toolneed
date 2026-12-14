# REPO_GUIDE: how this repo works

AI-written (Claude, Dec 4 2026). Disclose. Facts about Claude Code were checked against code.claude.com on Dec 4 2026 (version 2.1.337).

## 1. The idea in one picture

The experiment is a **recipe card**. Each line on the card is a **step**: one shell command. `loop.py` reads the card from top to bottom and follows three rules.

| Situation | What loop.py does |
|---|---|
| The step is already done | Skips it |
| The step succeeds | Marks it done, moves on |
| The step fails | Asks Claude to fix the plumbing, then retries (at most 3 times) |
| Claude can't fix it, or it's your code | Stops and writes `STATUS.md` |
| All steps are done | Writes `ALL STEPS DONE` |

**Worked example.** The card says `get_code → format → extract`. `format` crashes because a package is missing. Claude runs `pip install` and changes nothing else. `format` is retried and passes, then `extract` runs. Tomorrow you run `python loop.py` again: all 3 steps are skipped, and only new steps run.

## 2. Files

| File | Who writes it | What it holds |
|---|---|---|
| `loop.py` | Claude (plumbing) | The runner. Computes nothing. |
| `config.yaml` | Template by Claude, values by Abi | `settings` (the instrument), `paths`, `watcher`, `steps` |
| `REPO_GUIDE.md` | Claude | This page |
| `models.py` | **Abi only** | Models, gradients, tables. Claude may never edit it. |

Outside the repo, on the pod's volume:

| Folder | Holds |
|---|---|
| `/workspace/vendor/tca` | The authors' code (chengez/Tool-Cognition-Action, pinned commit) |
| `/workspace/runs/run_<hash>/` | One folder per instrument: `log.txt`, `STATUS.md`, `settings.json`, `done/`, `logs/`, outputs |

**Why `<hash>`?** It is a fingerprint of `settings:`. Change one setting, say `layers`, and the fingerprint changes, so results land in a new folder. Two instruments can never mix.

## 3. What Claude may and may not do

| May | May not |
|---|---|
| Edit `loop.py` | Edit `settings:` |
| Edit `steps:` / `paths:` in config.yaml | Edit `models.py` or any other file |
| Run commands, `pip install` | Change what a step computes |
| | Edit the authors' code |

These rules are enforced, not just requested. loop.py snapshots every file before Claude starts. If Claude changes anything outside the "may" column, every edit it made is undone and the loop stops. If the fault is in your code, Claude replies `NEEDS ABI:` and the loop stops. Each attempt is capped at `max_turns` and `max_budget_usd` in config.yaml.

## 4. Reading the logs (2 minutes)

| Question | Command (on the pod) |
|---|---|
| Where is it? | `cat /workspace/runs/run_*/STATUS.md` |
| What happened, in order? | `cat /workspace/runs/run_*/log.txt` |
| Why did step X fail? | `tail -50 /workspace/runs/run_*/logs/X.log` |
| What did Claude say? | `cat /workspace/runs/run_*/logs/X.fix1.txt` |
| What code did Claude change? | `git log --grep claude-fix -p` |

The lines in log.txt have 7 kinds: `START`, `DONE`, `FAIL`, `FIX`, `FIXED`, `STOP` and `ALL STEPS DONE`.

## 5. Adding your step

1. Write the code in `models.py`, e.g. a `table1` command that reads `--run` and writes into that folder.
2. Uncomment its line under `steps:` in config.yaml.
3. Run `python loop.py`. Finished steps are skipped and only yours runs.

To redo a step: `python loop.py --redo table1`. To run without Claude: `python loop.py --no-fix`.

## 6. One-time pod setup

**On the pod** (`root@...`):
```bash
curl -fsSL https://claude.ai/install.sh | bash      # Claude Code, native installer
pip install pyyaml
git config --global user.name "Abi"
git config --global user.email "94196100+abi2024@users.noreply.github.com"
```
Claude needs a login that works without a browser. Either:
- **WSL:** run `claude setup-token` (needs a Pro/Max-type plan; the token lasts 1 year). Then **on the pod:** `export CLAUDE_CODE_OAUTH_TOKEN=<token>`
- **Or on the pod:** `export ANTHROPIC_API_KEY=<key>` (billed per use)

**Run it so it survives closing VS Code (on the pod):**
```bash
cd /workspace/cs136-toolneed
nohup python loop.py > /workspace/runs/loop.out 2>&1 &
tail -f /workspace/runs/run_*/log.txt          # Ctrl+C stops watching, not the loop
```

## 7. AI disclosure

`loop.py`, `config.yaml` (template) and `REPO_GUIDE.md` are AI-written. Every `[claude-fix]` commit is AI-written too.
