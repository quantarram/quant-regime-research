#!/usr/bin/python3
"""
Backup trigger for the dashboard workflows. GitHub's scheduler sometimes starts runs hours late or never.

Runs on this Mac (launchd) at 11:59 and 20:00 Singapore time. Each workflow is checked ONCE a day, at the first of
those times after its deadline:
  - a run since today's slot is queued, running or succeeded ... nothing to do
  - no run at all, or every run since the slot failed .......... start it by hand with `gh workflow run`
There is no repeat checking and no retry of a manual start.

The installed copy lives in ~/Library/Application Support/quant-backup-trigger/ (launchd cannot reliably read
~/Documents). After editing this file, copy it there again.

Test without starting anything:   /usr/bin/python3 backup_trigger.py --dry-run [--now "2026-12-03 13:00"]
"""
import argparse
import datetime as dt
import json
import subprocess
import time
from pathlib import Path
from zoneinfo import ZoneInfo

SGT = ZoneInfo("Asia/Singapore")
GH = "/opt/homebrew/bin/gh"
HOME_DIR = Path.home() / "Library" / "Application Support" / "quant-backup-trigger"
STATE = HOME_DIR / "state.json"
LOG = HOME_DIR / "backup.log"

# name, repository, workflow file, runs count from (SGT), deadline (SGT)
JOBS = [
    ("finance dashboards", "quantarram/quant-regime-research", "daily-dashboards.yml", "08:00", "11:59"),
    ("climate signals", "quantarram/weather-impacts-dashboard", "climate-signals.yml", "08:00", "11:59"),
    ("Singapore COE", "quantarram/sg-buy-timing-dashboard", "daily.yml", "08:00", "11:59"),
    ("weather daily", "quantarram/weather-impacts-dashboard", "daily.yml", "16:30", "20:00"),
]


def at(day, hhmm):
    h, m = map(int, hhmm.split(":"))
    return dt.datetime(day.year, day.month, day.day, h, m, tzinfo=SGT)


def gh(*args):
    """Run gh, retrying: just after the Mac wakes the network may not be up yet."""
    for attempt in range(4):
        p = subprocess.run([GH, *args], capture_output=True, text=True, timeout=60)
        if p.returncode == 0:
            return p.stdout
        if attempt < 3:
            time.sleep(20)
    raise RuntimeError(p.stderr.strip()[:300])


def decide(runs, since, now):
    """runs: dicts with createdAt, status, conclusion. Returns ok / waiting / missing / failed."""
    mine = [r for r in runs
            if since <= dt.datetime.fromisoformat(r["createdAt"].replace("Z", "+00:00")) <= now]
    if any(r["conclusion"] == "success" for r in mine):
        return "ok"
    if any(r["status"] != "completed" for r in mine):
        return "waiting"
    return "failed" if mine else "missing"


def log(line):
    print(line)
    if "[dry run]" in line:                  # keep the real log to what the background job did
        return
    try:
        old = LOG.read_text().splitlines()[-500:] if LOG.exists() else []
        LOG.write_text("\n".join(old + [line]) + "\n")
    except OSError:
        pass


def notify(text):
    subprocess.run(["/usr/bin/osascript", "-e",
                    f'display notification {json.dumps(text)} with title "Dashboard backup trigger"'],
                   capture_output=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="report what would happen; start and save nothing")
    ap.add_argument("--now", help='pretend it is this Singapore time, "YYYY-MM-DD HH:MM" (needs --dry-run)')
    a = ap.parse_args()
    if a.now and not a.dry_run:
        ap.error("--now only works with --dry-run")
    now = (dt.datetime.strptime(a.now, "%Y-%m-%d %H:%M").replace(tzinfo=SGT) if a.now
           else dt.datetime.now(SGT))
    HOME_DIR.mkdir(parents=True, exist_ok=True)
    try:
        state = json.loads(STATE.read_text())
    except (OSError, ValueError):
        state = {}
    day = str(now.date())
    today = state.get(day, {})
    stamp = now.strftime("%Y-%m-%d %H:%M SGT") + (" [dry run]" if a.dry_run else "")

    for name, repo, wf, opens, deadline in JOBS:
        if now < at(now.date(), deadline) or name in today:     # not due yet, or already had today's one check
            continue
        try:
            runs = json.loads(gh("run", "list", "-R", repo, "--workflow", wf, "--limit", "30",
                                 "--json", "createdAt,status,conclusion,event"))
            verdict = decide(runs, at(now.date(), opens), now)
            if verdict in ("ok", "waiting"):
                result = "ok" if verdict == "ok" else "queued or running"
                log(f"{stamp} | {name}: {result}")
            else:
                why = "no run today" if verdict == "missing" else "today's run failed"
                if a.dry_run:
                    result = f"{why}; WOULD start {wf}"
                    log(f"{stamp} | {name}: {result}")
                else:
                    gh("workflow", "run", wf, "-R", repo)
                    result = f"{why}; started {wf}"
                    log(f"{stamp} | {name}: {result}")
                    notify(f"{name}: {why} by {deadline}, started it by hand.")
            today[name] = result
        except Exception as e:      # one workflow's trouble must not stop the others
            log(f"{stamp} | {name}: could not check or start ({type(e).__name__}: {e})")
            if not a.dry_run:
                notify(f"{name}: could not check or start it. Needs a look.")

    if not a.dry_run:
        STATE.write_text(json.dumps({day: today}))


if __name__ == "__main__":
    main()
