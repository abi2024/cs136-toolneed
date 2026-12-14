"""loop.py - runs the steps in config.yaml, in order, until every step is done.

AI-written (Claude, Dec 4 2026). Disclose in the CS 136 report.
This file is plumbing only: it computes nothing. The experiment lives in the
step commands and in Abi's own scripts.

Rules it follows:
  1. The run folder is named after a hash of `settings:`. Change a setting and
     you get a new folder, so results from two instruments never mix.
  2. A step is done when its marker file run_xxxx/done/<step> exists. Done
     steps are skipped, so rerunning after a crash picks up where it stopped.
  3. When a step fails, Claude (claude -p) may try to fix plumbing. It may edit
     only loop.py and the steps:/paths: parts of config.yaml. Anything else it
     touches is reverted and the loop stops. Each fix is one git commit
     starting "[claude-fix]", so `git log` is the record of AI changes.
  4. Otherwise it stops at the first failure and says why in STATUS.md.

Usage:  python loop.py                 run until done (or stuck)
        python loop.py --no-fix        never call Claude
        python loop.py --redo extract  forget that a step is done, then run
"""
import argparse, datetime, hashlib, json, os, subprocess, sys, time
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(HERE, "config.yaml")
EDITABLE = {"loop.py", "config.yaml"}   # the only files Claude may change


def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def load_config():
    with open(CONFIG) as f:
        return yaml.safe_load(f)


def run_dir_for(cfg):
    blob = json.dumps(cfg["settings"], sort_keys=True).encode()
    tag = hashlib.sha256(blob).hexdigest()[:8]
    run = os.path.join(cfg["paths"]["runs"], "run_" + tag)
    os.makedirs(os.path.join(run, "done"), exist_ok=True)
    os.makedirs(os.path.join(run, "logs"), exist_ok=True)
    with open(os.path.join(run, "settings.json"), "w") as f:
        json.dump(cfg["settings"], f, indent=2, sort_keys=True)
    return run


def log(run, text):
    line = f"{now()}  {text}"
    print(line, flush=True)
    with open(os.path.join(run, "log.txt"), "a") as f:
        f.write(line + "\n")


def status(run, text):
    with open(os.path.join(run, "STATUS.md"), "w") as f:
        f.write(f"# Status ({now()})\n\n{text}\n")


def fill(command, cfg, run):
    """Put settings and paths into a step's {placeholders}."""
    s = cfg["settings"]
    values = dict(s, **cfg["paths"], run=run, model_name=str(s.get("model", "")).split("/")[-1])
    missing = [k for k, v in values.items() if v is None and "{" + k + "}" in command]
    if missing:
        raise ValueError(f"fill in settings.{missing[0]} in config.yaml first")
    return command.format(**values)


def run_step(step, cfg, run):
    """Run one step's shell command. Returns (ok, path to its log)."""
    path = os.path.join(run, "logs", step["name"] + ".log")
    command = fill(step["run"], cfg, run)
    with open(path, "a") as out:
        out.write(f"\n===== {now()}\n$ {command}\n")
        out.flush()
        code = subprocess.call(["bash", "-euo", "pipefail", "-c", command],
                               stdout=out, stderr=subprocess.STDOUT, cwd=HERE)
    return code == 0, path


def git(*args):
    return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True).stdout


def snapshot():
    """Every file in the repo (except .git), path -> bytes. Used to undo Claude."""
    files = {}
    for root, dirs, names in os.walk(HERE):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__")]
        for n in names:
            p = os.path.join(root, n)
            with open(p, "rb") as f:
                files[os.path.relpath(p, HERE)] = f.read()
    return files


def restore(before):
    """Put the repo back exactly as it was in `before`."""
    after = snapshot()
    for p in after:
        if p not in before:
            os.remove(os.path.join(HERE, p))
    for p, data in before.items():
        if after.get(p) != data:
            with open(os.path.join(HERE, p), "wb") as f:
                f.write(data)


def ask_claude_to_fix(step, cfg, run, log_path, attempt):
    """One claude -p attempt. Returns '' if Claude made a usable fix, else why not."""
    w = cfg["watcher"]
    with open(log_path) as f:
        tail = "".join(f.readlines()[-80:])
    settings_before = load_config()["settings"]
    before = snapshot()
    prompt = f"""Step '{step['name']}' of the experiment loop failed.
Command template (from config.yaml): {step['run']}
Last lines of its log ({log_path}):
{tail}

Make the step run. Rules:
- You may edit only loop.py and the `steps:` or `paths:` parts of config.yaml.
- Never edit `settings:` in config.yaml: those values define the experiment.
- Never edit models.py, REPO_GUIDE.md or any other file, and never edit code under {cfg['paths']['vendor']}.
- Never change what a step computes. Fix only plumbing: paths, missing packages (pip install is fine), arguments, typos.
- Do not run the failing step's full command yourself if it takes more than a few minutes.
- If the cause is in Abi's own code, or the fix needs a settings change, edit nothing and
  start your final message with NEEDS ABI: and one plain sentence on what he must do.
- End with at most 3 short lines: what was wrong, what you changed, why."""
    cmd = ["claude", "-p", prompt, "--permission-mode", "acceptEdits",
           "--allowedTools", "Bash", "Read", "Edit", "Grep", "Glob",
           "--max-turns", str(w["max_turns"]), "--max-budget-usd", str(w["max_budget_usd"])]
    if w.get("model"):
        cmd += ["--model", w["model"]]
    result = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    answer = (result.stdout or "") + (result.stderr or "")
    with open(os.path.join(run, "logs", f"{step['name']}.fix{attempt}.txt"), "w") as f:
        f.write(answer)

    after = snapshot()
    changed = sorted(p for p in set(before) | set(after) if before.get(p) != after.get(p))
    bad = [p for p in changed if p not in EDITABLE]
    if bad or load_config()["settings"] != settings_before:
        restore(before)
        return f"Claude changed what it may not ({bad or 'settings'}); all its edits were undone"
    if answer.strip().startswith("NEEDS ABI:"):
        return answer.strip()
    if result.returncode != 0:
        return f"claude exited with code {result.returncode}; see logs/{step['name']}.fix{attempt}.txt"
    if changed:
        git("add", *changed)
        git("commit", "-m", f"[claude-fix] {step['name']} attempt {attempt}\n\n{answer.strip()[-600:]}")
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-fix", action="store_true", help="never call Claude")
    ap.add_argument("--redo", default=None, help="step name to run again")
    args = ap.parse_args()

    cfg = load_config()
    run = run_dir_for(cfg)
    if args.redo:
        marker = os.path.join(run, "done", args.redo)
        if os.path.exists(marker):
            os.remove(marker)

    i = 0
    while i < len(cfg["steps"]):
        step = cfg["steps"][i]
        marker = os.path.join(run, "done", step["name"])
        if os.path.exists(marker):
            i += 1
            continue
        for attempt in range(1, cfg["watcher"]["max_fix_attempts"] + 2):
            log(run, f"START {step['name']}")
            start = time.time()
            try:
                ok, log_path = run_step(step, cfg, run)
            except (KeyError, ValueError) as e:
                log(run, f"STOP  {step['name']}: {e}")
                status(run, f"Stopped before **{step['name']}**: {e}")
                return 1
            minutes = (time.time() - start) / 60
            if ok:
                open(marker, "w").write(now() + "\n")
                log(run, f"DONE  {step['name']} ({minutes:.1f} min)")
                break
            log(run, f"FAIL  {step['name']} ({minutes:.1f} min), log: {log_path}")
            fixing = cfg["watcher"]["enabled"] and not args.no_fix
            if not fixing or attempt > cfg["watcher"]["max_fix_attempts"]:
                status(run, f"Stopped: **{step['name']}** failed.\n\nLog: `{log_path}`")
                return 1
            log(run, f"FIX   {step['name']} attempt {attempt}: asking Claude")
            why_not = ask_claude_to_fix(step, cfg, run, log_path, attempt)
            if why_not:
                log(run, f"STOP  {step['name']}: {why_not}")
                status(run, f"Stopped: **{step['name']}** failed and was not fixed.\n\n{why_not}\n\nLog: `{log_path}`")
                return 1
            log(run, f"FIXED {step['name']}: committed, retrying")
            cfg = load_config()                    # Claude may have edited a step
            step = cfg["steps"][i]
        i += 1

    log(run, "ALL STEPS DONE")
    status(run, "All steps done. See log.txt.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
