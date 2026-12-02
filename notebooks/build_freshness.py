"""Is a dashboard page fresh enough for the ledgers to log it?

The ledgers refuse to log a page built on an earlier day (a guard against logging stale state). GitHub's scheduler
now starts the daily run many hours late, so a run can build the pages at 23:58 SGT and reach the logging step after
00:00 SGT. The page then carries yesterday's date although it was built minutes ago, and the old date-only check
failed the whole run (2026-12-02, 00:00 SGT: nothing after the logging step ran and nothing was committed).

A page counts as fresh if it was built today (SGT) or within the last MAX_AGE_HOURS hours.
"""
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

SGT = ZoneInfo("Asia/Singapore")
MAX_AGE_HOURS = 3


def built_recently_enough(generated, today, now=None):
    """generated: the page's "YYYY-MM-DD HH:MM" stamp (SGT); today: the SGT date the ledger will log under."""
    if str(generated)[:10] == str(today):
        return True
    try:
        built = datetime.strptime(str(generated)[:16], "%Y-%m-%d %H:%M").replace(tzinfo=SGT)
    except ValueError:
        return False
    now = now or datetime.now(SGT)
    return timedelta(0) <= now - built <= timedelta(hours=MAX_AGE_HOURS)
