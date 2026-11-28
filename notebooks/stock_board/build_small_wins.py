"""
S&P 500 Winning Record Checklist: paper trades that are closed as soon as they are a little ahead. No real money, no orders, no accounts.

Two tracks, one trade each per weekly signal day:
  market : buy SPY (the whole market) every week
  stock  : buy the week's Unbeaten Stock (stock_screen.py), if one qualifies and has no open trade

Locked exit (2026-11-28), same for both:
  buy about S$1,000 of whole shares (at least one) at the first close after the trade is logged;
  sell at the first daily close where the US$ profit after fees is 5% or more of the cost;
  otherwise sell at the close 252 trading days after buying.
  Fees: US$1 to buy, US$1 to sell, 0.05% slippage (an assumption -- not a quoted broker schedule).
  A trade is a WIN if the S$ received is more than the S$ put in, after those fees.

Usage:  python stock_board/build_small_wins.py     (run from notebooks/)
"""
import math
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

BUDGET_SGD = 1000.0
TARGET = 0.05         # sell once the profit after fees reaches this share of the cost
LIMIT = 252           # trading days
FEE_USD = 1.0         # per order
SLIP = 0.0005

TRACKS = {"market": "Market (SPY)", "stock": "Unbeaten Stock"}
COLS = ["track", "signal_date", "ticker", "name", "sector", "logged_at_utc", "status", "market_on", "n_pass",
        "stock_wins", "same_wins", "market_wins", "entry_date", "entry_px_usd", "usdsgd_entry", "shares", "cost_sgd",
        "exit_date", "exit_reason", "days_held", "net_pct", "win", "pnl_sgd"]
TEXT_COLS = ["track", "signal_date", "ticker", "name", "sector", "logged_at_utc", "status", "entry_date", "exit_date",
             "exit_reason"]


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
    fx = adj["SGD=X"].dropna().reindex(spy.index, method="ffill")
    tick = [t for t in sorted(universe.ticker) if t in adj.columns and adj[t].notna().sum() >= 750]
    x = adj[tick].reindex(spy.index).ffill(limit=5)
    cov = adj[tick].reindex(spy.index).iloc[-1].notna().sum() / len(universe)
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
    pos_of = {str(d.date()): w for w, d in enumerate(M["dates"])}
    stamp = now_utc.strftime("%Y-%m-%d %H:%M")
    for w, d in enumerate(M["dates"]):
        day_ = str(d.date())
        if d < B.ANCHOR_SIGNAL_DAY:
            continue
        have = set(log[log.signal_date == day_].track)
        if "market" not in have:
            log = add_row(log, dict(track="market", signal_date=day_, ticker="SPY", name="SPDR S&P 500 ETF",
                                    sector="Whole market", logged_at_utc=stamp, status="PENDING_ENTRY"))
        if "stock" not in have:
            busy = set(log[(log.track == "stock") & log.status.isin(["OPEN", "PENDING_ENTRY"])].ticker)
            cands = B.ordered(mask[w], score[w])
            pick = next((j for j in cands if tickers[j] not in busy), None)
            row = dict(track="stock", signal_date=day_, logged_at_utc=stamp, status="NO_PICK", n_pass=len(cands),
                       market_wins=M["market"][w], market_on=float(M["market"][w] >= B.MIN_MKT))
            if pick is not None:
                t = tickers[pick]
                row.update(ticker=t, name=info.at[t, "name"], sector=info.at[t, "sector"], status="PENDING_ENTRY",
                           stock_wins=M["stock"][w, pick], same_wins=M["same"][w, pick])
            log = add_row(log, row)
    return log


def series_of(ticker, spy, x):
    return spy if ticker == "SPY" else x[ticker]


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
                    shares = max(1, math.floor(BUDGET_SGD / (px * rate)))
                    log.loc[i, ["entry_date", "status"]] = [str(d.date()), "OPEN"]
                    log.loc[i, ["entry_px_usd", "usdsgd_entry", "shares", "cost_sgd"]] = [
                        round(float(px), 4), round(rate, 5), shares, round(shares * px * rate, 2)]
                    break
        r = log.loc[i]
        if r.status == "OPEN":
            e = dates.get_loc(pd.Timestamp(r.entry_date))
            closes = series_of(r.ticker, spy, x).iloc[e:].ffill().values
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


def sgd_profit(r, gross, rate_now):
    """S$ that comes back minus S$ put in, after buy fee, sell fee and slippage."""
    cost_usd = r.cost_sgd / r.usdsgd_entry
    return (cost_usd * gross - FEE_USD - SLIP * cost_usd) * rate_now - (r.cost_sgd + FEE_USD * r.usdsgd_entry)


def positions(log, spy, x, fx):
    """Current figures for every bought trade, and the daily net profit and money tied up per track."""
    bought = log[log.status.isin(["OPEN", "SOLD"])].copy()
    if not len(bought):
        return bought.assign(now_pnl=[], now_net=[], held=[]), None, None
    idx = spy.index[spy.index >= pd.Timestamp(bought.entry_date.min())]
    prof = pd.DataFrame(0.0, idx, list(TRACKS))
    tied = pd.DataFrame(0.0, idx, list(TRACKS))
    extra = []
    for i, r in bought.iterrows():
        d0 = pd.Timestamp(r.entry_date)
        sold = r.status == "SOLD"
        d1 = pd.Timestamp(r.exit_date) if sold else idx[-1]
        span = idx[(idx >= d0) & (idx <= d1)]
        s = series_of(r.ticker, spy, x).reindex(span).ffill()
        gross = s / s.iloc[0]
        cost_usd = r.cost_sgd / r.usdsgd_entry
        path = (cost_usd * gross - FEE_USD - SLIP * cost_usd) * fx.reindex(span) - (r.cost_sgd + FEE_USD * r.usdsgd_entry)
        if sold:
            path.iloc[-1] = r.pnl_sgd
        prof[r.track] += path.reindex(idx).ffill().fillna(0.0)
        hold = span if not sold else span[:-1]
        tied.loc[hold, r.track] += r.cost_sgd
        now_net = r.net_pct if sold else 100 * (float(gross.iloc[-1]) - 1 - 2 * FEE_USD / cost_usd - SLIP)
        extra.append((i, r.pnl_sgd if sold else float(path.iloc[-1]), now_net, len(span) - 1))
    ex = pd.DataFrame(extra, columns=["i", "now_pnl", "now_net", "held"]).set_index("i")
    return bought.join(ex), prof, tied


# ---------------------------------------------------------------- page
def money(v, sign=True):
    return (f"{'+' if v >= 0 else '&minus;'}S${abs(v):,.2f}" if sign else f"S${v:,.2f}")


def col(v):
    return "var(--green)" if v >= 0 else "var(--red)"


def day(s):
    return pd.Timestamp(s).strftime("%d %b %Y")


GOLD, BLUE = "#C9A84C", "#5B8FD6"


def chart(prof):
    w, h, l, r_, t, b = 900, 240, 74, 14, 14, 26
    if prof is None or len(prof) < 2:
        return '<div class="empty">The profit lines start once a trade has been bought and a later close is in.</div>'
    lo, hi = min(0.0, prof.values.min()), max(0.0, prof.values.max())
    span = (hi - lo) or 1.0
    n = len(prof)
    xa = lambda i: l + i / (n - 1) * (w - l - r_)
    ya = lambda v: h - b - (v - lo) / span * (h - t - b)
    line = lambda c, colr: (f'<polyline points="{" ".join(f"{xa(i):.1f},{ya(v):.1f}" for i, v in enumerate(prof[c]))}" '
                            f'fill="none" stroke="{colr}" stroke-width="2"/>')
    labels = "".join(
        f'<text x="{l-8}" y="{ya(v)+4:.1f}" text-anchor="end" font-size="11" fill="#7A8F7A">'
        f'{"+" if v > 0 else "&minus;" if v < 0 else ""}S${abs(v):,.0f}</text>'
        for v in sorted({0.0, lo, hi}) if v == 0 or abs(ya(v) - ya(0)) > 13)
    ends = (f'<text x="{l}" y="{h-6}" font-size="11" fill="#7A8F7A">{day(prof.index[0])}</text>'
            f'<text x="{w-r_}" y="{h-6}" text-anchor="end" font-size="11" fill="#7A8F7A">{day(prof.index[-1])}</text>')
    return (f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:auto;" role="img" aria-label="Net paper profit over time">'
            f'<line x1="{l}" y1="{ya(0):.1f}" x2="{w-r_}" y2="{ya(0):.1f}" stroke="#2C302C" stroke-dasharray="3,3"/>'
            f'{labels}{ends}{line("market", BLUE)}{line("stock", GOLD)}</svg>'
            f'<div class="legend"><span style="color:{BLUE}">&#9644;</span> Market (SPY) &nbsp; '
            f'<span style="color:{GOLD}">&#9644;</span> Unbeaten Stock &nbsp; (net profit after fees, sold and open trades)</div>')


def table(head, rows, empty):
    if not rows:
        return f'<div class="empty">{empty}</div>'
    return ('<div class="scroll"><table><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr>"
            + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table></div>")


def scoreboard(pos, tied):
    cols = []
    for key in ("market", "stock", None):
        p = pos if key is None else pos[pos.track == key]
        sold, open_ = p[p.status == "SOLD"], p[p.status == "OPEN"]
        wins = int(sold.win.sum()) if len(sold) else 0
        peak = 0.0 if tied is None else float(tied.sum(axis=1).max() if key is None else tied[key].max())
        cols.append([f"{len(p)}", f"{len(open_)}", f"{len(sold)}", f"{wins} won, {len(sold)-wins} lost",
                     f"<b>{wins/len(sold):.0%}</b>" if len(sold) else "none sold yet",
                     money(float(sold.now_pnl.sum()) if len(sold) else 0.0),
                     money(float(sold.now_pnl.mean())) if len(sold) else "&ndash;",
                     money(float(open_.now_pnl.sum()) if len(open_) else 0.0),
                     (lambda v: f'<b style="color:{col(v)}">{money(v)}</b>')(float(p.now_pnl.sum()) if len(p) else 0.0),
                     money(float(open_.cost_sgd.sum()) if len(open_) else 0.0, False), money(peak, False)])
    names = ["Trades bought", "Open now", "Sold", "Results", "Hit rate", "Profit from sold trades",
             "Average per sold trade", "Open trades now", "Net profit after fees", "Money tied up now",
             "Most money tied up at once"]
    return table(["", TRACKS["market"], TRACKS["stock"], "Both"], [[n] + [c[k] for c in cols] for k, n in enumerate(names)], "")


def render(log, pos, prof, tied, M, mask, score, tickers, info, spy, raw, fx, now_utc):
    w = len(M["dates"]) - 1
    sig = M["dates"][w]
    left = max(1, 5 - (len(spy) - 1 - M["iw"][w]))
    mkt = M["market"][w]
    on = mkt >= B.MIN_MKT

    def card(key):
        this = log[(log.signal_date == str(sig.date())) & (log.track == key)]
        head = f'<div class="sub">{TRACKS[key]}</div>'
        if not len(this) or this.iloc[-1].status == "NO_PICK":
            why = ("no stock passes all three checks, or every passing stock already has an open trade" if on
                   else "the market check is off, so no stock can qualify")
            return f'<div class="card">{head}<div class="big">No trade this week</div><div class="muted">{why}.</div></div>'
        r = this.iloc[-1]
        px = float(raw[r.ticker].dropna().iloc[-1])
        sh = max(1, math.floor(BUDGET_SGD / (px * fx.iloc[-1])))
        if isinstance(r.entry_date, str):
            cost_usd = r.cost_sgd / r.usdsgd_entry
            goal = r.entry_px_usd * (1 + TARGET + 2 * FEE_USD / cost_usd + SLIP)
            txt = (f"Bought {day(r.entry_date)}: {int(r.shares)} share(s) at US${r.entry_px_usd:,.2f} = S${r.cost_sgd:,.2f}. "
                   f"Sells at about US${goal:,.2f}, or after {LIMIT} trading days.")
        else:
            txt = (f"To be bought at the first close after {r.logged_at_utc} UTC: about {sh} share(s), "
                   f"S${sh*px*fx.iloc[-1]:,.2f} at the latest price. Sells once 5% ahead after fees, or after {LIMIT} trading days.")
        extra = ""
        if key == "stock":
            extra = (f'<div class="stats"><div><label>Stock record</label>{int(r.stock_wins)}/{B.N_STOCK} <small>needs {B.MIN_STOCK}</small></div>'
                     f'<div><label>Same conditions</label>{int(r.same_wins)}/{B.N_SAME} <small>needs {B.MIN_SAME}</small></div>'
                     f'<div><label>Market record</label>{int(r.market_wins)}/{B.N_MKT} <small>needs {B.MIN_MKT}</small></div></div>')
        return (f'<div class="card">{head}<div class="big"><span class="gold">{escape(r.ticker)}</span> {escape(str(r["name"]))}</div>'
                f'<div class="muted">signal {day(r.signal_date)}</div>{extra}<div class="note">{txt}</div></div>')

    name = lambda r: f'<b>{escape(r.ticker)}</b> <small>{TRACKS[r.track]}</small>'
    pend = log[log.status == "PENDING_ENTRY"]
    open_rows = [[name(r), day(r.signal_date), "waiting for its buying close"] + ["&ndash;"] * 6 for _, r in pend.iterrows()]
    for _, r in (pos[pos.status == "OPEN"].sort_values("entry_date").iterrows() if len(pos) else []):
        open_rows.append([name(r), day(r.signal_date), f"{day(r.entry_date)} @ US${r.entry_px_usd:,.2f}", f"{int(r.shares)}",
                          f"S${r.cost_sgd:,.2f}", f'<span style="color:{col(r.now_net)}">{r.now_net:+.1f}%</span>',
                          f"{max(0.0, 100*TARGET - r.now_net):.1f} pts",
                          f'<span style="color:{col(r.now_pnl)}">{money(r.now_pnl)}</span>', f"{int(r.held)}/{LIMIT}"])
    sold_rows = [[name(r), f"{day(r.entry_date)} &rarr; {day(r.exit_date)}", f"{int(r.days_held)}", f"S${r.cost_sgd:,.2f}",
                  r.exit_reason, f'<span style="color:{col(r.pnl_sgd)}">{"WIN" if r.win else "LOSS"}</span>',
                  f"{r.net_pct:+.1f}%", f'<span style="color:{col(r.pnl_sgd)}">{money(r.pnl_sgd)}</span>']
                 for _, r in (pos[pos.status == "SOLD"].sort_values("exit_date", ascending=False).iterrows() if len(pos) else [])]
    busy = set(log[(log.track == "stock") & log.status.isin(["OPEN", "PENDING_ENTRY"])].ticker)
    passing = [[f"{n}", f"<b>{tickers[j]}</b> <small>{escape(str(info.at[tickers[j], 'name']))}</small>",
                f"{int(M['stock'][w, j])}/{B.N_STOCK}", f"{int(M['same'][w, j])}/{B.N_SAME}",
                f"US${raw[tickers[j]].dropna().iloc[-1]:,.2f}", "trade open" if tickers[j] in busy else ""]
               for n, j in enumerate(B.ordered(mask[w], score[w]), 1)]
    history = [[day(r.signal_date), TRACKS[r.track], escape(r.ticker) if isinstance(r.ticker, str) else "no trade",
                r.status.replace("_", " ").lower()]
               for _, r in log.sort_values(["signal_date", "track"], ascending=[False, True]).iterrows()]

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

<h2>This week's trades</h2><div class="two">{card("market")}{card("stock")}</div>
<div class="note">Market check for the stock track: <b style="color:{col(1 if on else -1)}">{"ON" if on else "OFF"}</b> ({int(mkt)}/{B.N_MKT}). The market track trades every week. Next weekly signal in {left} trading day(s).</div>

<h2>Scoreboard</h2><div class="card">{scoreboard(pos, tied)}<div style="margin-top:14px">{chart(prof)}</div></div>

<h2>Trades we are on</h2><div class="card">{table(["Trade", "Signal", "Bought", "Shares", "Cost", "Ahead after fees", "To target", "Profit now", "Days held"], open_rows, "No open trades.")}</div>

<h2>Sold trades</h2><div class="card">{table(["Trade", "Held", "Days", "Cost", "Sold because", "Result", "Net US$", "Profit"], sold_rows, "Nothing sold yet.")}</div>

<h2>Stocks passing on {day(sig)}</h2><div class="card">{table(["Rank", "Stock", "Stock record", "Same conditions", "Latest price", ""], passing, "No stock passes this week.")}</div>

<h2>Weekly log</h2><div class="card">{table(["Signal day", "Track", "Trade", "Status"], history, "Nothing logged yet.")}</div>

<h2>The rules</h2><div class="card">
<p><b>Buy:</b> about S$1,000 of whole shares (at least one) at the first close after the trade is logged. One market trade every week; one stock trade when a stock qualifies and has no open trade.</p>
<p style="margin-top:8px"><b>Sell:</b> at the first daily close that is 5% or more ahead in US$ after fees. If that has not happened after 252 trading days, sell then.</p>
<p style="margin-top:8px"><b>Win:</b> more S$ comes back than went in. Fees assumed: US$1 to buy, US$1 to sell, 0.05% slippage. Profit includes dividends and the USD/SGD move.</p>
<p style="margin-top:8px"><b>Unbeaten Stock:</b> counting 12-month holds started weekly, the stock won {B.MIN_STOCK}+ of its last {B.N_STOCK}; {B.MIN_SAME}+ of its last {B.N_SAME} that began with the market on today's side of its 200-day average; and the market won {B.MIN_MKT}+ of its last {B.N_MKT}. The best-ranked one is the week's trade.</p>
<h2 style="margin-top:18px">Past test (not the live record)</h2>
{table(["Track", "Period", "Trades", "Ended in profit", "Average per S$1,000 trade"], [["Market (SPY)", "2008&ndash;2016", "441", "91.2%", "+S$31"], ["Market (SPY)", "2017 onward", "447", "95.3%", "+S$46"], ["Unbeaten Stock", "2008&ndash;2016", "179", "92.7%", "+S$44"], ["Unbeaten Stock", "2017 onward", "47", "83.0%", "+S$24"]], "")}
<div class="note">The past test sold at closing prices and left out currency moves. The 5% target and the stock rule were both chosen after looking at the later years, and the stock test covers only companies in the S&amp;P 500 today, so expect weaker live results. 2008 was the bad year: 46% of market trades ended in profit, losing S$116 on average. Nothing here is investment advice and nothing is traded.</div></div>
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
    log.to_csv(LOG_PATH, index=False)
    pos, prof, tied = positions(log, spy, x, fx)
    render(log, pos, prof, tied, M, mask, score, tickers, info, spy, raw, fx, now)
    week = log[log.signal_date == str(M["dates"][-1].date())]
    print(f"Stock checklist: prices to {spy.index[-1].date()} | signal {M['dates'][-1].date()} | "
          + " | ".join(f"{r.track}: {r.ticker if isinstance(r.ticker, str) else 'none'} ({r.status})" for r in week.itertuples())
          + f" | log {len(log)} rows")


if __name__ == "__main__":
    main()
