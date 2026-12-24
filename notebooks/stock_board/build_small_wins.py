"""
S&P 500 Winning Record Checklist: paper trades that are closed as soon as they are a little ahead. No real money, no orders, no accounts.

On each weekly signal day EVERY stock that passes the checks (stock_screen.py) and has no open trade is bought. No
qualifying stock, no trade. (Until 2026-11-28, before anything was bought, only the top one was taken.)

Two views of the same picks:
  all picks  : every pick is listed and scored win or loss (one share from its first buying close) -- the strategy's record;
  your money : at most S$1,000 goes in per trading day (share plus buy fee); it was S$100 for closes before
               2026-12-07, and earlier days are never re-bought under the new limit. Whole shares only. A pick is bought,
               in rank order, on the first of its first 5 trading days on which one share fits what is left of that day's
               limit; otherwise it is never bought (it stays listed and scored).

Locked exit (2026-11-28):
  buy ONE share at the first close after the trade is logged (set 2026-11-28, before anything was bought);
  sell at the first daily close where the US$ profit after fees is 5% or more of the cost;
  otherwise sell at the close 252 trading days after buying.
  Fees: US$1 to buy, US$1 to sell, 0.05% slippage (an assumption -- not a quoted broker schedule).
  A trade is a WIN if the S$ received is more than the S$ put in, after those fees.

Money shown (2026-12-05): until a share is sold, only its buying fee counts against the account. The price change, the
currency move, the selling fee and slippage count when it is sold.

Usage:  python stock_board/build_small_wins.py     (run from notebooks/)
"""
import re
import sys
import time
from html import escape
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stock_screen as B  # noqa: E402

SGT, NY = ZoneInfo("Asia/Singapore"), ZoneInfo("America/New_York")
LOG_PATH = HERE / "small_wins_log.csv"
HTML_PATH = HERE / "stock_board.html"
MIN_COVERAGE = 0.95   # share of the universe that must have a price on the latest day, else nothing is logged

SHARES = 1            # one share of each pick: the aim is to test whether the strategy works, with small money
DAY_LIMIT_SGD = 1000.0                  # most money put in on one trading day, buy fee included
OLD_LIMIT_SGD = 100.0                   # the limit before LIMIT_FROM
LIMIT_FROM = pd.Timestamp("2026-12-07")  # first close bought under DAY_LIMIT_SGD (raised 2026-12-05; no back-dating)
BUY_WINDOW = 5        # trading days (from the first buying close) in which a pick can still be bought
TARGET = 0.05         # sell once the profit after fees reaches this share of the cost
LIMIT = 252           # trading days
FEE_USD = 1.0         # per order
SLIP = 0.0005

TRACKS = {"stock": "Unbeaten Stock"}
COLS = ["track", "signal_date", "ticker", "name", "sector", "logged_at_utc", "status", "market_on", "n_pass",
        "stock_wins", "same_wins", "market_wins", "entry_date", "entry_px_usd", "usdsgd_entry", "shares", "cost_sgd",
        "exit_date", "exit_reason", "days_held", "net_pct", "win", "pnl_sgd",
        "buy_status", "buy_note", "buy_date", "buy_px_usd", "buy_usdsgd", "buy_cost_sgd", "buy_exit_date",
        "buy_exit_reason", "buy_days_held", "buy_net_pct", "buy_win", "buy_pnl_sgd"]
TEXT_COLS = ["track", "signal_date", "ticker", "name", "sector", "logged_at_utc", "status", "entry_date", "exit_date",
             "exit_reason", "buy_status", "buy_note", "buy_date", "buy_exit_date", "buy_exit_reason"]


# ---------------------------------------------------------------- data
def download(tickers):
    parts = []
    for i in range(0, len(tickers), 100):
        chunk = tickers[i:i + 100]
        for attempt in range(3):
            d = yf.download(chunk, start="2000-01-01", auto_adjust=False, progress=False, threads=True)
            if len(d) and d["Adj Close"].notna().any().mean() > 0.9:
                break
            time.sleep(10 * (attempt + 1))
        missing = [t for t in chunk if t not in d["Adj Close"].columns or d["Adj Close"][t].isna().all()]
        if missing:                                  # every stock matters: ask once more for any that came back empty
            time.sleep(5)
            again = yf.download(missing, start="2000-01-01", auto_adjust=False, progress=False, threads=False)
            if len(again) and isinstance(again.columns, pd.MultiIndex):
                got = [t for t in missing if t in again["Adj Close"].columns and again["Adj Close"][t].notna().any()]
                if got:
                    d = d.drop(columns=got, level=1, errors="ignore")
                    d = pd.concat([d, again.loc[:, again.columns.get_level_values(1).isin(got)]], axis=1)
        parts.append(d)
        time.sleep(1)
    d = pd.concat(parts, axis=1)
    adj, raw = d["Adj Close"], d["Close"]
    adj = adj.loc[:, ~adj.columns.duplicated()]
    raw = raw.loc[:, ~raw.columns.duplicated()]
    adj.index = raw.index = pd.DatetimeIndex(adj.index).tz_localize(None)
    return adj.sort_index(), raw.sort_index()


def load_market(universe):
    adj, raw = download(sorted(universe.ticker) + ["SPY", "SGD=X"])
    now_ny = pd.Timestamp.now(tz=NY)
    if now_ny.hour * 60 + now_ny.minute < 16 * 60 + 15:      # never use a still-open session's bar
        today = pd.Timestamp(now_ny.date())
        adj, raw = adj[adj.index < today], raw[raw.index < today]
    spy = adj["SPY"].dropna()
    tick = [t for t in sorted(universe.ticker) if t in adj.columns and adj[t].notna().sum() >= 750]

    def coverage():
        return adj[tick].reindex(spy.index).iloc[-1].notna().sum() / len(universe)

    # Yahoo sometimes returns the newest daily bar for only part of the universe (seen 2026-12-18 and 12-24, ~86%).
    # Ask again for the late ones; if still short, work from the last complete day and let the next run add the newest.
    if coverage() < MIN_COVERAGE:
        late = [t for t in tick if pd.isna(adj.reindex(spy.index)[t].iloc[-1])]
        print(f"Stock checklist: {len(late)} stocks have no price for {spy.index[-1].date()} yet (e.g. {', '.join(late[:6])}); asking again.")
        time.sleep(30)
        a2, r2 = download(late)
        adj, raw = adj.fillna(a2.reindex(index=adj.index, columns=adj.columns)), raw.fillna(r2.reindex(index=raw.index, columns=raw.columns))
    dropped = 0
    while coverage() < MIN_COVERAGE and dropped < 2:
        print(f"Stock checklist: {spy.index[-1].date()} is incomplete (coverage {coverage():.0%}); using the previous day.")
        spy = spy.iloc[:-1]
        dropped += 1
    fx = adj["SGD=X"].dropna().reindex(spy.index, method="ffill")
    x = adj[tick].reindex(spy.index).ffill(limit=5)
    cov = coverage()
    if cov < MIN_COVERAGE or fx.isna().iloc[-1]:
        raise SystemExit(f"Stock checklist: price download incomplete (coverage {cov:.0%}); nothing logged, page not rewritten.")
    return spy, x, raw.reindex(spy.index), fx


# ---------------------------------------------------------------- exit rule
def net_path(closes, cost_usd):
    """closes: adjusted closes from the buying day on. Returns profit after both fees and slippage, as a share of cost,
    for selling at each later close."""
    return closes[1:] / closes[0] - 1 - 2 * FEE_USD / cost_usd - SLIP


def exit_scan(closes, cost_usd):
    """First later close that reaches the target, else the time limit. Returns (days held, net share, reason) or None
    while the trade is still open."""
    path = pd.Series(net_path(closes[:LIMIT + 1], cost_usd)).ffill().values
    hit = np.where(path >= TARGET)[0]
    if len(hit):
        return int(hit[0]) + 1, float(path[hit[0]]), "target"
    if len(path) >= LIMIT:
        return LIMIT, float(path[LIMIT - 1]), "time limit"
    return None


# ---------------------------------------------------------------- ledger
def tidy(d):
    for c in COLS:
        if c not in d.columns:
            d[c] = np.nan
    for c in TEXT_COLS:
        d[c] = d[c].astype(object)
    return d[COLS]


def load_log():
    if LOG_PATH.exists():
        d = tidy(pd.read_csv(LOG_PATH, dtype={c: str for c in TEXT_COLS}))
        d["track"] = d.track.fillna("stock")
        return d
    return tidy(pd.DataFrame(columns=COLS))


def add_row(log, row):
    new = tidy(pd.DataFrame([row], columns=COLS))
    return new if not len(log) else tidy(pd.concat([log, new], ignore_index=True))


def log_new_weeks(log, M, mask, score, tickers, info, now_utc):
    stamp = now_utc.strftime("%Y-%m-%d %H:%M")
    for w, d in enumerate(M["dates"]):
        day_ = str(d.date())
        if d < B.ANCHOR_SIGNAL_DAY or len(log[log.signal_date == day_]):
            continue
        busy = set(log[log.status.isin(["OPEN", "PENDING_ENTRY"])].ticker)
        cands = B.ordered(mask[w], score[w])
        base = dict(track="stock", signal_date=day_, logged_at_utc=stamp, n_pass=len(cands),
                    market_wins=M["market"][w], market_on=float(M["market"][w] >= B.MIN_MKT))
        new = [j for j in cands if tickers[j] not in busy]
        for j in new:
            t = tickers[j]
            log = add_row(log, dict(base, ticker=t, name=info.at[t, "name"], sector=info.at[t, "sector"],
                                    status="PENDING_ENTRY", stock_wins=M["stock"][w, j], same_wins=M["same"][w, j]))
        if not new:
            log = add_row(log, dict(base, status="NO_PICK"))
    return log


def fill_and_close(log, spy, x, raw, fx):
    dates = spy.index
    for i, r in log.iterrows():
        if r.status == "PENDING_ENTRY":
            logged = pd.Timestamp(r.logged_at_utc, tz="UTC")
            for d in dates[dates > pd.Timestamp(r.signal_date)]:
                if pd.Timestamp(f"{d.date()} 16:00", tz=NY) > logged:       # first close AFTER it was written down
                    px = raw.at[d, r.ticker]
                    if not np.isfinite(px):
                        continue
                    rate = float(fx.at[d])
                    shares = SHARES
                    log.loc[i, ["entry_date", "status"]] = [str(d.date()), "OPEN"]
                    log.loc[i, ["entry_px_usd", "usdsgd_entry", "shares", "cost_sgd"]] = [
                        round(float(px), 4), round(rate, 5), shares, round(shares * px * rate, 2)]
                    break
        r = log.loc[i]
        if r.status == "OPEN":
            e = dates.get_loc(pd.Timestamp(r.entry_date))
            closes = x[r.ticker].iloc[e:].ffill().values
            cost_usd = r.cost_sgd / r.usdsgd_entry
            res = exit_scan(closes, cost_usd)
            if res:
                held, net, why = res
                d1 = dates[e + held]
                pnl = sgd_profit(r, closes[held] / closes[0], float(fx.at[d1]))
                log.loc[i, ["exit_date", "exit_reason", "status"]] = [str(d1.date()), why, "SOLD"]
                log.loc[i, ["days_held", "net_pct", "win", "pnl_sgd"]] = [held, round(100 * net, 3), float(pnl > 0),
                                                                          round(pnl, 2)]
    return log


def spend(log, spy, x, raw, fx):
    """The daily-limit money account: which listed picks actually get bought, and when each bought share is sold."""
    dates = spy.index
    picks = log[log.status.isin(["OPEN", "SOLD"])]
    log.loc[picks.index[picks.buy_status.isna()], "buy_status"] = "WAITING"
    waiting = log[log.buy_status == "WAITING"]
    if len(waiting):
        for k in range(dates.get_loc(pd.Timestamp(waiting.entry_date.min())), len(dates)):
            d = dates[k]
            ds = str(d.date())
            limit = DAY_LIMIT_SGD if d >= LIMIT_FROM else OLD_LIMIT_SGD
            left = limit - sum(r.buy_cost_sgd + FEE_USD * r.buy_usdsgd for r in log[log.buy_date == ds].itertuples())
            for i, r in log[log.buy_status == "WAITING"].sort_index().iterrows():   # log order = signal day, then rank
                age = k - dates.get_loc(pd.Timestamp(r.entry_date))
                if age < 0 or age >= BUY_WINDOW:
                    continue
                px, rate = raw.at[d, r.ticker], float(fx.at[d])
                if not np.isfinite(px):
                    continue
                need = (SHARES * px + FEE_USD) * rate
                if need <= left:
                    left -= need
                    log.loc[i, ["buy_status", "buy_date"]] = ["BOUGHT", ds]
                    log.loc[i, ["buy_px_usd", "buy_usdsgd", "buy_cost_sgd"]] = [round(float(px), 4), round(rate, 5),
                                                                              round(SHARES * float(px) * rate, 2)]
                    log.loc[i, "buy_note"] = np.nan
                else:
                    over = need > limit
                    old = d >= LIMIT_FROM and old_limit_note(log.at[i, "buy_note"])
                    if not over or old or pd.isna(log.at[i, "buy_note"]):
                        log.loc[i, "buy_note"] = f"one share over S${limit:,.0f}" if over else f"day's S${limit:,.0f} already used"
        for i, r in log[log.buy_status == "WAITING"].iterrows():
            if len(dates) - 1 - dates.get_loc(pd.Timestamp(r.entry_date)) >= BUY_WINDOW - 1:
                log.loc[i, "buy_status"] = "NOT_BOUGHT"
    for i, r in log[(log.buy_status == "BOUGHT") & log.buy_exit_date.isna()].iterrows():
        e = dates.get_loc(pd.Timestamp(r.buy_date))
        closes = x[r.ticker].iloc[e:].ffill().values
        res = exit_scan(closes, r.buy_cost_sgd / r.buy_usdsgd)
        if res:
            held, net, why = res
            d1 = dates[e + held]
            money_row = pd.Series(dict(cost_sgd=r.buy_cost_sgd, usdsgd_entry=r.buy_usdsgd))
            pnl = sgd_profit(money_row, closes[held] / closes[0], float(fx.at[d1]))
            log.loc[i, ["buy_exit_date", "buy_exit_reason"]] = [str(d1.date()), why]
            log.loc[i, ["buy_days_held", "buy_net_pct", "buy_win", "buy_pnl_sgd"]] = [
                held, round(100 * net, 3), float(pnl > 0), round(pnl, 2)]
    return log


def money_view(log):
    """The bought picks only, shaped like the pick log, using the money account's own dates and prices."""
    b = log[log.buy_status == "BOUGHT"]
    v = pd.DataFrame({"track": b.track, "ticker": b.ticker, "name": b["name"], "signal_date": b.signal_date,
                      "status": np.where(b.buy_exit_date.notna(), "SOLD", "OPEN"), "entry_date": b.buy_date,
                      "entry_px_usd": b.buy_px_usd, "usdsgd_entry": b.buy_usdsgd, "shares": SHARES,
                      "cost_sgd": b.buy_cost_sgd, "exit_date": b.buy_exit_date, "exit_reason": b.buy_exit_reason,
                      "days_held": b.buy_days_held, "net_pct": b.buy_net_pct, "win": b.buy_win, "pnl_sgd": b.buy_pnl_sgd},
                     index=b.index)
    return v


def old_limit_note(note):
    return isinstance(note, str) and re.search(r"S\$100\b", note) is not None


def money_word(r):
    if r.buy_status == "BOUGHT":
        return f"<b style='color:var(--gold)'>bought</b> {day(r.buy_date)} for S${r.buy_cost_sgd:,.2f}"
    if r.buy_status == "NOT_BOUGHT":
        return f"not bought <small>({escape(str(r.buy_note))})</small>"
    if old_limit_note(r.buy_note):     # still in its buying window when the limit was raised
        return f"waiting <small>(S${DAY_LIMIT_SGD:,.0f} a day from {day(LIMIT_FROM)})</small>"
    return "waiting" + (f" <small>({escape(str(r.buy_note))})</small>" if isinstance(r.buy_note, str) else "")


def sgd_profit(r, gross, rate_now):
    """S$ that comes back minus S$ put in, after buy fee, sell fee and slippage."""
    cost_usd = r.cost_sgd / r.usdsgd_entry
    return (cost_usd * gross - FEE_USD - SLIP * cost_usd) * rate_now - (r.cost_sgd + FEE_USD * r.usdsgd_entry)


def positions(log, spy, x, fx):
    """Current figures for every bought trade, and the daily net profit and money tied up per track."""
    bought = log[log.status.isin(["OPEN", "SOLD"])].copy()
    if not len(bought):
        return bought.assign(now_pnl=[], now_net=[], held=[], mtm_pnl=[]), None, None
    idx = spy.index[spy.index >= pd.Timestamp(bought.entry_date.min())]
    prof = pd.DataFrame(0.0, idx, list(TRACKS))
    tied = pd.DataFrame(0.0, idx, list(TRACKS))
    extra = []
    for i, r in bought.iterrows():
        d0 = pd.Timestamp(r.entry_date)
        sold = r.status == "SOLD"
        d1 = pd.Timestamp(r.exit_date) if sold else idx[-1]
        span = idx[(idx >= d0) & (idx <= d1)]
        s = x[r.ticker].reindex(span).ffill()
        gross = s / s.iloc[0]
        cost_usd = r.cost_sgd / r.usdsgd_entry
        path = pd.Series(-FEE_USD * r.usdsgd_entry, span)     # not sold yet: only the buying fee has happened
        if sold:
            path.iloc[-1] = r.pnl_sgd                          # the sale brings in price, currency, selling fee, slippage
        prof[r.track] += path.reindex(idx).ffill().fillna(0.0)
        hold = span if not sold else span[:-1]
        tied.loc[hold, r.track] += r.cost_sgd
        now_net = r.net_pct if sold else 100 * (float(gross.iloc[-1]) - 1 - 2 * FEE_USD / cost_usd - SLIP)
        mtm = float(r.pnl_sgd) if sold else float(sgd_profit(r, float(gross.iloc[-1]), float(fx.iloc[-1])))
        extra.append((i, r.pnl_sgd if sold else float(path.iloc[-1]), now_net, len(span) - 1, mtm))
    ex = pd.DataFrame(extra, columns=["i", "now_pnl", "now_net", "held", "mtm_pnl"]).set_index("i")
    return bought.join(ex), prof, tied


# ---------------------------------------------------------------- page
def money(v, sign=True):
    return (f"{'+' if v >= 0 else '&minus;'}S${abs(v):,.2f}" if sign else f"S${v:,.2f}")


def col(v):
    return "var(--green)" if v >= 0 else "var(--red)"


def day(s):
    return pd.Timestamp(s).strftime("%d %b %Y")


GOLD = "#C9A84C"
DASH = 'stroke-dasharray="6,3"'


def chart(pos, prof):
    """Football-style net profit line (profit from SOLD trades, adding up as each is sold) plus the same figure less the
    buying fees of shares not yet sold. Before anything is bought it shows an empty axis at S$0."""
    w, h, l, r_, t, b = 900, 240, 74, 20, 14, 26
    frame = f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:auto;" role="img" aria-label="Net paper profit over time">'
    if prof is None or not len(prof):
        return (f'{frame}<line x1="{l}" y1="{h/2}" x2="{w-r_}" y2="{h/2}" stroke="#2C302C"/>'
                f'<text x="{l-8}" y="{h/2+4}" text-anchor="end" font-size="11" fill="#7A8F7A">S$0</text></svg>'
                '<div class="legend">The line starts with the first trade bought.</div>')
    sold = pd.Series(0.0, prof.index)
    for r in pos[pos.status == "SOLD"].itertuples():
        sold[sold.index >= pd.Timestamp(r.exit_date)] += r.pnl_sgd
    total = prof.sum(axis=1)
    lo = min(0.0, float(sold.min()), float(total.min()))
    hi = max(0.0, float(sold.max()), float(total.max()))
    span = (hi - lo) or 1.0
    n = len(prof)
    xa = lambda i: l + (i / (n - 1) if n > 1 else 0.5) * (w - l - r_)
    ya = lambda v: h - b - (v - lo) / span * (h - t - b)
    colr = "#4DB87A" if sold.iloc[-1] >= 0 else "#E05555"

    def line(series, c, extra=""):
        pts = " ".join(f"{xa(i):.1f},{ya(v):.1f}" for i, v in enumerate(series))
        return (f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="2" {extra}/>'
                f'<circle cx="{xa(n-1):.1f}" cy="{ya(series.iloc[-1]):.1f}" r="4" fill="{c}"/>')

    labels = "".join(
        f'<text x="{l-8}" y="{ya(v)+4:.1f}" text-anchor="end" font-size="11" fill="#7A8F7A">'
        f'{"+" if v > 0 else "&minus;" if v < 0 else ""}S${abs(v):,.0f}</text>'
        for v in sorted({0.0, lo, hi}) if v == 0 or abs(ya(v) - ya(0)) > 13)
    ends = f'<text x="{l}" y="{h-6}" font-size="11" fill="#7A8F7A">{day(prof.index[0])}</text>'
    if n > 1:
        ends += f'<text x="{w-r_}" y="{h-6}" text-anchor="end" font-size="11" fill="#7A8F7A">{day(prof.index[-1])}</text>'
    return (f'{frame}<line x1="{l}" y1="{ya(0):.1f}" x2="{w-r_}" y2="{ya(0):.1f}" stroke="#2C302C" stroke-dasharray="3,3"/>'
            f'{labels}{ends}{line(total, GOLD, DASH)}{line(sold, colr)}</svg>'
            f'<div class="legend"><span style="color:{colr}">&#9644;</span> Net profit from sold trades ({money(float(sold.iloc[-1]))}) &nbsp; '
            f'<span style="color:{GOLD}">&#9473; &#9473;</span> Net so far: sold trades less buying fees on unsold shares ({money(float(total.iloc[-1]))})</div>')


def table(head, rows, empty):
    if not rows:
        return f'<div class="empty">{empty}</div>'
    return ('<div class="scroll"><table><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr>"
            + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table></div>")


def scoreboard(pos, mpos, mtied):
    def stats(p):
        sold = p[p.status == "SOLD"]
        open_ = p[p.status == "OPEN"]
        wins = int(sold.win.sum()) if len(sold) else 0
        return sold, open_, [f"{len(p)}", f"{len(open_)}", f"{len(sold)}", f"{wins} won, {len(sold)-wins} lost",
                             f"<b>{wins/len(sold):.0%}</b>" if len(sold) else "none finished yet",
                             f"{sold.now_net.mean():+.1f}%" if len(sold) else "&ndash;"]
    _, _, a = stats(pos)
    sold, open_, m = stats(mpos)
    net = float(mpos.now_pnl.sum()) if len(mpos) else 0.0
    dash = "&ndash;"
    # cash view on SOLD trades only (user, 2026-12-19): unsold shares are still pending, so they are not in the profit
    put_in = float((sold.cost_sgd + FEE_USD * sold.usdsgd_entry).sum()) if len(sold) else 0.0
    got_back = float((sold.cost_sgd + sold.pnl_sgd + FEE_USD * sold.usdsgd_entry).sum()) if len(sold) else 0.0
    profit = got_back - put_in
    ret = f" ({profit / put_in:+.1%})" if put_in else ""
    a += [dash] * 7
    m += [f'<b style="color:{col(profit)}">{money(profit)}{ret}</b>',
          money(float(open_.now_pnl.sum()) if len(open_) else 0.0),
          f'<b style="color:{col(net)}">{money(net)}</b>',
          money(float(open_.cost_sgd.sum()) if len(open_) else 0.0, False),
          money(0.0 if mtied is None else float(mtied.sum(axis=1).max()), False),
          money(put_in, False), money(got_back, False)]
    names = ["Picks", "Open now", "Finished (sold)", "Results", "Hit rate", "Average return per finished pick",
             "Profit from sold trades (on money put in)", "Buying fees on unsold shares", "Net so far", "Money tied up now",
             "Most money tied up at once", "Money put in on sold trades (fees included)", "Money got back from them"]
    return table(["", "All picks (the strategy's record)", f"Your money (S${DAY_LIMIT_SGD:,.0f} a day in total)"],
                 [[n, x_, y_] for n, x_, y_ in zip(names, a, m)], "")


def render(log, pos, mpos, mprof, mtied, M, mask, score, tickers, info, spy, raw, fx, now_utc):
    w = len(M["dates"]) - 1
    sig = M["dates"][w]
    left = max(1, 5 - (len(spy) - 1 - M["iw"][w]))
    mkt = M["market"][w]
    on = mkt >= B.MIN_MKT

    # what the money account is expected to do with picks still waiting for their first buying close (latest prices)
    need = {i: (SHARES * float(raw[r.ticker].dropna().iloc[-1]) + FEE_USD) * float(fx.iloc[-1])
            for i, r in log[log.status == "PENDING_ENTRY"].iterrows()}
    plan, queue = {}, list(need)
    for n in range(1, BUY_WINDOW + 1):
        day_left = DAY_LIMIT_SGD
        for i in list(queue):
            if need[i] <= day_left:
                day_left -= need[i]
                queue.remove(i)
                nth = {1: "1st", 2: "2nd", 3: "3rd"}.get(n, f"{n}th")
                plan[i] = f"<b class='gold'>to buy</b> at the {nth} buying close, about S${need[i]:,.0f}"
    for i in queue:
        plan[i] = (f"no money <small>(one share about S${need[i]:,.0f}, over S${DAY_LIMIT_SGD:,.0f})</small>" if need[i] > DAY_LIMIT_SGD
                   else "no money <small>(daily limits already taken)</small>")

    def card():
        this = log[(log.signal_date == str(sig.date())) & (log.status != "NO_PICK")].rename(columns={"name": "name_"})
        if not len(this):
            why = ("no stock passes all three checks, or every passing stock already has an open trade" if on
                   else "the market check is off, so no stock can qualify")
            return f'<div class="card"><div class="big">No new picks this week</div><div class="muted">{why}.</div></div>'
        rows = []
        for r in this.itertuples():
            px = float(raw[r.ticker].dropna().iloc[-1])
            if isinstance(r.entry_date, str):
                scored = f"{day(r.entry_date)} @ US${r.entry_px_usd:,.2f}"
                cost, mine = f"S${r.cost_sgd:,.2f}", money_word(r)
            else:
                scored = "next close"
                cost = f"about S${SHARES*px*fx.iloc[-1]:,.0f}"
                mine = plan[r.Index]
            rows.append([f"<b class='gold'>{escape(r.ticker)}</b> <small>{escape(str(r.name_))}</small>",
                         f"{int(r.stock_wins)}/{B.N_STOCK}", f"{int(r.same_wins)}/{B.N_SAME}", scored, cost, mine])
        return (f'<div class="card"><div class="big">{len(this)} pick(s) this week</div>'
                f'<div class="muted">signal {day(sig)} &middot; market record {int(mkt)}/{B.N_MKT} (needs {B.MIN_MKT}) &middot; each sells 5% above its buy, after fees</div>'
                + table(["Stock", f"Stock record (needs {B.MIN_STOCK})", f"Same conditions (needs {B.MIN_SAME})", "Scored from", "One share", "Your money"], rows, "")
                + '</div>')

    name = lambda r: f'<b>{escape(r.ticker)}</b> <small>{escape(str(r["name"]))}</small>'
    pend = log[log.status == "PENDING_ENTRY"]
    open_rows = [[name(r), day(r.signal_date), "waiting for its buying close"] + ["&ndash;"] * 3 + [plan[i]] for i, r in pend.iterrows()]
    for _, r in (pos[pos.status == "OPEN"].sort_values("entry_date").iterrows() if len(pos) else []):
        open_rows.append([name(r), day(r.signal_date), f"{day(r.entry_date)} @ US${r.entry_px_usd:,.2f}",
                          f'<span style="color:{col(r.now_net)}">{r.now_net:+.1f}%</span>',
                          f"{max(0.0, 100*TARGET - r.now_net):.1f} pts", f"{int(r.held)}/{LIMIT}", money_word(r)])
    sold_rows = [[name(r), f"{day(r.entry_date)} &rarr; {day(r.exit_date)}", f"{int(r.days_held)}", r.exit_reason,
                  f'<span style="color:{col(r.net_pct)}">{"WIN" if r.win else "LOSS"}</span>', f"{r.net_pct:+.1f}%", money_word(r)]
                 for _, r in (pos[pos.status == "SOLD"].sort_values("exit_date", ascending=False).iterrows() if len(pos) else [])]
    busy = set(log[log.status.isin(["OPEN", "PENDING_ENTRY"])].ticker)
    passing = [[f"{n}", f"<b>{tickers[j]}</b> <small>{escape(str(info.at[tickers[j], 'name']))}</small>",
                f"{int(M['stock'][w, j])}/{B.N_STOCK}", f"{int(M['same'][w, j])}/{B.N_SAME}",
                f"US${raw[tickers[j]].dropna().iloc[-1]:,.2f}", "already picked" if tickers[j] in busy else ""]
               for n, j in enumerate(B.ordered(mask[w], score[w]), 1)]
    history = [[day(d_), ", ".join(escape(t) for t in g.ticker.dropna()) or "no new picks", f"{int(g.n_pass.iloc[0])}",
                f"{int(g.status.eq('SOLD').sum())} of {int(g.ticker.notna().sum())}"]
               for d_, g in sorted(log.groupby("signal_date"), reverse=True)]

    updated = now_utc.tz_convert(SGT).strftime("%d %b %Y, %H:%M SGT")
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Stock Checklist &mdash; CPE Framework</title>
<style>
 :root{{--bg:#0C0E0D;--card:#141614;--card2:#1B1E1B;--border:#2C302C;--text:#DDE8DD;--muted:#7A8F7A;--gold:#C9A84C;--green:#4DB87A;--red:#E05555;
   --mono:'IBM Plex Mono',ui-monospace,monospace}}
 *{{box-sizing:border-box;margin:0;padding:0}} body{{background:var(--bg);color:var(--text);font:14px/1.5 Inter,system-ui,sans-serif}}
 .page{{max-width:1000px;margin:0 auto;padding:32px 16px 70px}}
 .card{{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:20px 22px}}
 .two{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:14px}}
 h1{{font:400 28px 'DM Serif Display',Georgia,serif}} h1 em{{color:var(--gold)}}
 h2{{font:600 10px var(--mono);letter-spacing:.18em;text-transform:uppercase;color:var(--muted);margin:28px 0 12px}}
 .sub{{font:600 10px var(--mono);letter-spacing:.12em;text-transform:uppercase;color:var(--gold);margin-bottom:6px}}
 .muted,small{{color:var(--muted);font-size:12px}} .gold{{color:var(--gold)}} .big{{font-size:21px;font-weight:600}}
 .stats{{display:flex;flex-wrap:wrap;gap:18px;margin-top:12px;font-family:var(--mono);font-size:13px}}
 .stats label{{display:block;font-size:9px;letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}}
 .note{{margin-top:12px;font-size:12px;color:var(--muted)}} .empty{{color:var(--muted);padding:10px 0;text-align:center}}
 .scroll{{overflow-x:auto}} table{{width:100%;border-collapse:collapse;font-size:12px}}
 th{{font:600 9px var(--mono);letter-spacing:.1em;text-transform:uppercase;color:var(--muted);text-align:left;padding:8px 10px;border-bottom:2px solid var(--border);white-space:nowrap}}
 td{{padding:9px 10px;border-bottom:1px solid var(--border);vertical-align:top}} tr:last-child td{{border-bottom:none}}
 .legend{{font-size:11px;color:var(--muted);margin-top:6px}}
</style></head><body><div class="page">
<div class="card"><div class="sub">CPE Framework &mdash; Stock Checklist</div><h1>S&amp;P 500 <em>Winning Record</em> Checklist</h1>
<div class="muted">Buy, then sell once 5% ahead after fees &middot; paper trades only, no real money &middot; locked 28 Nov 2026 &middot; updated {updated} &middot; prices to {day(spy.index[-1])}</div></div>

<h2>This week's picks</h2>{card()}
<div class="note">Market check: <b style="color:{col(1 if on else -1)}">{"ON" if on else "OFF"}</b> ({int(mkt)}/{B.N_MKT}). Next weekly check in {left} trading day(s).</div>

<h2>Net profit &mdash; your money</h2><div class="card">{chart(mpos, mprof)}</div>

<h2>Scoreboard</h2><div class="card">{scoreboard(pos, mpos, mtied)}
<p class="note" style="font-size:11px;margin-top:8px">Profit counts sold trades only; shares not yet sold are still pending and are left out until they sell. Money put in is the share plus the buying fee, money got back is what the sale brought in after the selling fee and slippage, and the % is profit on money put in. Paper trades, no real money.</p></div>

<h2>Picks we are on</h2><div class="card">{table(["Pick", "Signal", "Scored from", "Ahead after fees", "To target", "Days held", "Your money"], open_rows, "No open picks.")}</div>

<h2>Finished picks</h2><div class="card">{table(["Pick", "Held", "Days", "Sold because", "Result", "Net US$", "Your money"], sold_rows, "Nothing finished yet.")}</div>

<h2>Stocks passing on {day(sig)}</h2><div class="card">{table(["Rank", "Stock", "Stock record", "Same conditions", "Latest price", ""], passing, "No stock passes this week.")}</div>

<h2>Weekly log</h2><div class="card">{table(["Signal day", "Bought", "Stocks passing", "Sold so far"], history, "Nothing logged yet.")}</div>

<h2>The rules</h2><div class="card">
<p><b>Picks:</b> each is scored on one share from the first close after it is logged. Every stock that passes on the weekly signal day is bought, unless it already has an open trade.</p>
<p style="margin-top:8px"><b>Your money:</b> at most S${DAY_LIMIT_SGD:,.0f} goes in per trading day in total (S${OLD_LIMIT_SGD:,.0f} before {day(LIMIT_FROM)}), across all picks, buy fee included, in whole shares. A pick is bought, in rank order, on the first of its first 5 trading days on which one share fits; otherwise it is never bought. Every pick is still listed and scored win or loss. Until a share is sold, only its US$1 buying fee counts in the money figures; its price change, the selling fee and everything else count when it is sold.</p>
<p style="margin-top:8px"><b>Sell:</b> at the first daily close that is 5% or more ahead in US$ after fees. If that has not happened after 252 trading days, sell then.</p>
<p style="margin-top:8px"><b>Win:</b> more S$ comes back than went in. Fees assumed: US$1 to buy, US$1 to sell, 0.05% slippage. Profit includes dividends and the USD/SGD move.</p>
<p style="margin-top:8px"><b>Which stock:</b> counting 12-month holds started weekly, the stock won {B.MIN_STOCK}+ of its last {B.N_STOCK}; {B.MIN_SAME}+ of its last {B.N_SAME} that began with the market on today's side of its 200-day average; and the market won {B.MIN_MKT}+ of its last {B.N_MKT}. Every one that passes is bought.</p>
<h2 style="margin-top:18px">Past test (not the live record)</h2>
{table(["Period", "Trades", "Ended in profit", "Average per trade, share of money put in"], [["2008&ndash;2016", "804", "90.2%", "+3.9%"], ["2017 onward", "126", "88.9%", "+3.4%"]], "")}
<div class="note">The past test covers all picks, with about S$1,000 in each trade and no daily limit; it does not show what a S${DAY_LIMIT_SGD:,.0f}-a-day account would have made. With one share, the US$1 fees weigh more on cheap shares. It sold at closing prices and left out currency moves. The 5% target and the stock rule were both chosen after looking at the later years, and the test covers only companies in the S&amp;P 500 today, so expect weaker live results. Nothing here is investment advice and nothing is traded.</div></div>
</div></body></html>"""
    HTML_PATH.write_text(html, encoding="utf-8")


def main():
    universe = pd.read_csv(HERE / "universe.csv", parse_dates=["added"])
    info = universe.set_index("ticker")
    spy, x, raw, fx = load_market(universe)
    tickers = list(x.columns)
    M = B.compute(spy, x)
    added = info.added.reindex(tickers)
    eligible = np.isfinite(x.values[M["iw"]])
    for j, t in enumerate(tickers):
        if pd.notna(added[t]):
            eligible[:, j] &= M["dates"] >= added[t]
    mask, score = B.qualify(M, eligible)
    now = pd.Timestamp.now(tz="UTC")
    log = log_new_weeks(load_log(), M, mask, score, tickers, info, now)
    log = fill_and_close(log, spy, x, raw, fx)
    log = spend(log, spy, x, raw, fx)
    log.to_csv(LOG_PATH, index=False)
    pos, _, _ = positions(log, spy, x, fx)
    mpos, mprof, mtied = positions(money_view(log), spy, x, fx)
    render(log, pos, mpos, mprof, mtied, M, mask, score, tickers, info, spy, raw, fx, now)
    week = log[log.signal_date == str(M["dates"][-1].date())]
    print(f"Stock checklist: prices to {spy.index[-1].date()} | signal {M['dates'][-1].date()} | "
          f"{', '.join(week.ticker.dropna()) or 'no new picks'} | {int(log.status.eq('PENDING_ENTRY').sum())} waiting, "
          f"{int(log.status.eq('OPEN').sum())} open, {int(log.status.eq('SOLD').sum())} sold")


if __name__ == "__main__":
    main()
