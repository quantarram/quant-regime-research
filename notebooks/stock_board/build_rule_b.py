"""
Daily Rule B board: the locked weekly stock pick and its PAPER portfolio (no real money, no orders, no accounts).

  1. downloads daily prices for the frozen universe (rule_b_universe.csv), SPY and USD/SGD
  2. on every weekly signal day not yet logged, logs the pick (or "no pick") in rule_b_log.csv
  3. "buys" it on paper at the first close after it was logged: about S$100 of whole shares, at least one share
  4. resolves each pick after 252 trading days and rewrites stock_board.html

Usage:  python stock_board/build_rule_b.py     (run from notebooks/)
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
import rule_b as B  # noqa: E402

SGT, NY = ZoneInfo("Asia/Singapore"), ZoneInfo("America/New_York")
LOG_PATH = HERE / "rule_b_log.csv"
HTML_PATH = HERE / "stock_board.html"
MIN_COVERAGE = 0.95   # share of the universe that must have a price on the latest day, else nothing is logged

COLS = ["signal_date", "ticker", "name", "sector", "logged_at_utc", "status", "market_on", "n_pass", "stock_wins",
        "same_wins", "market_wins", "entry_date", "entry_px_usd", "usdsgd_entry", "shares", "cost_sgd", "exit_date",
        "return_pct", "win", "pnl_sgd", "spy_pnl_sgd"]
TEXT_COLS = ["signal_date", "ticker", "name", "sector", "logged_at_utc", "status", "entry_date", "exit_date"]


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
        raise SystemExit(f"Rule B: price download incomplete (coverage {cov:.0%}); nothing logged, page not rewritten.")
    return spy, x, raw.reindex(spy.index), fx


# ---------------------------------------------------------------- ledger
def load_log():
    if LOG_PATH.exists():
        d = pd.read_csv(LOG_PATH, dtype={c: str for c in TEXT_COLS})
        for c in COLS:
            if c not in d.columns:
                d[c] = np.nan
        for c in TEXT_COLS:
            d[c] = d[c].astype(object)
        return d[COLS]
    return pd.DataFrame({c: pd.Series(dtype=object if c in TEXT_COLS else float) for c in COLS})


def log_new_weeks(log, M, mask, score, tickers, info, spy, now_utc):
    pos_of = {str(d.date()): w for w, d in enumerate(M["dates"])}
    have = set(log.signal_date)
    for w, d in enumerate(M["dates"]):
        day = str(d.date())
        if d < B.ANCHOR_SIGNAL_DAY or day in have:
            continue
        open_names = {r.ticker for r in log.itertuples()
                      if isinstance(r.ticker, str) and w - pos_of[r.signal_date] < B.KNOWN_AFTER}
        cands = B.ordered(mask[w], score[w])
        pick = next((j for j in cands if tickers[j] not in open_names), None)
        row = {c: np.nan for c in COLS}
        row.update(signal_date=day, logged_at_utc=now_utc.strftime("%Y-%m-%d %H:%M"), n_pass=len(cands),
                   market_wins=M["market"][w], market_on=float(M["market"][w] >= B.MIN_MKT), status="NO_PICK")
        if pick is not None:
            t = tickers[pick]
            row.update(ticker=t, name=info.at[t, "name"], sector=info.at[t, "sector"], status="PENDING_ENTRY",
                       stock_wins=M["stock"][w, pick], same_wins=M["same"][w, pick])
        new = pd.DataFrame([row], columns=COLS)
        log = new if not len(log) else pd.concat([log, new], ignore_index=True)
        for c in TEXT_COLS:
            log[c] = log[c].astype(object)
    return log


def fill_and_resolve(log, spy, x, raw, fx):
    dates = spy.index
    for i, r in log.iterrows():
        if r.status == "PENDING_ENTRY":
            logged = pd.Timestamp(r.logged_at_utc, tz="UTC")
            for d in dates[dates > pd.Timestamp(r.signal_date)]:
                close_time = pd.Timestamp(f"{d.date()} 16:00", tz=NY)
                if close_time > logged:                     # first close AFTER the pick was written down
                    px = raw.at[d, r.ticker]
                    if not np.isfinite(px):
                        continue
                    rate = float(fx.at[d])
                    shares = max(1, math.floor(B.BUDGET_SGD / (px * rate)))
                    log.loc[i, ["entry_date", "status"]] = [str(d.date()), "OPEN"]
                    log.loc[i, ["entry_px_usd", "usdsgd_entry", "shares", "cost_sgd"]] = [
                        round(float(px), 4), round(rate, 5), shares, round(shares * px * rate, 2)]
                    break
        r = log.loc[i]
        if r.status == "OPEN":
            e = dates.get_loc(pd.Timestamp(r.entry_date))
            if e + B.HOLD < len(dates):
                d0, d1 = dates[e], dates[e + B.HOLD]
                s = x[r.ticker].loc[:d1].dropna()
                gross = float(s.iloc[-1] / x.at[d0, r.ticker])
                fxr = float(fx.at[d1] / r.usdsgd_entry)
                ret = gross - 1 - B.COST
                log.loc[i, ["exit_date", "status"]] = [str(d1.date()), "RESOLVED"]
                log.loc[i, ["return_pct", "win", "pnl_sgd", "spy_pnl_sgd"]] = [
                    round(100 * ret, 3), float(ret > 0), round(r.cost_sgd * (gross * fxr - 1 - B.COST), 2),
                    round(r.cost_sgd * (float(spy.at[d1] / spy.at[d0]) * fxr - 1 - B.COST), 2)]
    return log


def positions(log, spy, x, fx):
    """Daily paper P&L in S$ of every bought pick and of the same money put into SPY on the same days."""
    bought = log[log.status.isin(["OPEN", "RESOLVED"])]
    if not len(bought):
        return bought.assign(now_pnl=[], now_spy=[], now_ret=[], days_held=[]), None
    first = pd.Timestamp(bought.entry_date.min())
    idx = spy.index[spy.index >= first]
    total, total_spy, extra = pd.Series(0.0, idx), pd.Series(0.0, idx), []
    for i, r in bought.iterrows():
        d0 = pd.Timestamp(r.entry_date)
        d1 = pd.Timestamp(r.exit_date) if r.status == "RESOLVED" else idx[-1]
        span = idx[(idx >= d0) & (idx <= d1)]
        fxr = fx.reindex(span) / r.usdsgd_entry
        gross = x[r.ticker].reindex(span).ffill() / x.at[d0, r.ticker]
        pnl = r.cost_sgd * (gross * fxr - 1 - B.COST)
        sp = r.cost_sgd * (spy.reindex(span) / spy.at[d0] * fxr - 1 - B.COST)
        total = total.add(pnl.reindex(idx).ffill().fillna(0.0))
        total_spy = total_spy.add(sp.reindex(idx).ffill().fillna(0.0))
        done = r.status == "RESOLVED"
        extra.append((i, r.pnl_sgd if done else float(pnl.iloc[-1]), r.spy_pnl_sgd if done else float(sp.iloc[-1]),
                      r.return_pct if done else 100 * (float(gross.iloc[-1]) - 1 - B.COST), len(span) - 1))
    ex = pd.DataFrame(extra, columns=["i", "now_pnl", "now_spy", "now_ret", "days_held"]).set_index("i")
    return bought.join(ex), pd.DataFrame({"picks": total, "spy": total_spy})


# ---------------------------------------------------------------- page
def money(v, sign=True):
    return f"{'+' if v >= 0 else '&minus;'}S${abs(v):,.2f}" if sign else f"S${v:,.2f}"


def col(v):
    return "var(--green)" if v >= 0 else "var(--red)"


def day(s):
    return pd.Timestamp(s).strftime("%d %b %Y")


def chart(curve):
    w, h, l, r_, t, b = 900, 240, 74, 14, 14, 26
    if curve is None or len(curve) < 2:
        return '<div class="empty">The profit line starts once a pick has been bought and a later close is in.</div>'
    lo, hi = min(0.0, curve.values.min()), max(0.0, curve.values.max())
    span = (hi - lo) or 1.0
    n = len(curve)
    xa = lambda i: l + i / (n - 1) * (w - l - r_)
    ya = lambda v: h - b - (v - lo) / span * (h - t - b)
    line = lambda c, colr: (f'<polyline points="{" ".join(f"{xa(i):.1f},{ya(v):.1f}" for i, v in enumerate(curve[c]))}" '
                            f'fill="none" stroke="{colr}" stroke-width="2"/>')
    ticks = sorted({0.0, lo, hi})
    labels = "".join(f'<text x="{l-8}" y="{ya(v)+4:.1f}" text-anchor="end" font-size="11" fill="#7A8F7A">{"+" if v > 0 else "&minus;" if v < 0 else ""}S${abs(v):,.0f}</text>'
                     for v in ticks if v == 0 or abs(ya(v) - ya(0)) > 13)
    ends = (f'<text x="{l}" y="{h-6}" font-size="11" fill="#7A8F7A">{day(curve.index[0])}</text>'
            f'<text x="{w-r_}" y="{h-6}" text-anchor="end" font-size="11" fill="#7A8F7A">{day(curve.index[-1])}</text>')
    return (f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:auto;" role="img" aria-label="Net paper profit over time">'
            f'<line x1="{l}" y1="{ya(0):.1f}" x2="{w-r_}" y2="{ya(0):.1f}" stroke="#2C302C" stroke-dasharray="3,3"/>'
            f'{labels}{ends}{line("spy", "#5B8FD6")}{line("picks", "#C9A84C")}</svg>'
            '<div class="legend"><span style="color:#C9A84C">&#9644;</span> Rule B picks &nbsp; '
            '<span style="color:#5B8FD6">&#9644;</span> same money in the market (SPY)</div>')


def table(head, rows, empty):
    if not rows:
        return f'<div class="empty">{empty}</div>'
    return ('<div class="scroll"><table><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr>"
            + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table></div>")


def render(log, pos, curve, M, mask, score, tickers, info, raw, fx, spy, now_utc):
    w = len(M["dates"]) - 1
    sig = M["dates"][w]
    left = max(1, 5 - (len(spy) - 1 - M["iw"][w]))
    mkt = M["market"][w]
    on = mkt >= B.MIN_MKT
    this = log[log.signal_date == str(sig.date())]
    pick = this.iloc[-1] if len(this) else None

    bought = pos
    invested = float(bought.cost_sgd.sum()) if len(bought) else 0.0
    open_ = bought[bought.status == "OPEN"] if len(bought) else bought
    done = bought[bought.status == "RESOLVED"] if len(bought) else bought
    pend = log[log.status == "PENDING_ENTRY"]
    net = float(bought.now_pnl.sum()) if len(bought) else 0.0
    net_spy = float(bought.now_spy.sum()) if len(bought) else 0.0
    realised = float(done.now_pnl.sum()) if len(done) else 0.0
    open_value = float((open_.cost_sgd + open_.now_pnl).sum()) if len(open_) else 0.0
    wins = int(done.win.sum()) if len(done) else 0

    if pick is None or pick.status == "NO_PICK":
        week = (f'<div class="big">No pick this week</div><div class="muted">'
                f'{"No stock passes all three checks, or every passing stock already has an open pick." if on else "The market check is off, so nothing can qualify."}</div>')
    else:
        px = raw[pick.ticker].dropna().iloc[-1]
        sh = max(1, math.floor(B.BUDGET_SGD / (px * fx.iloc[-1])))
        buy = (f"Bought on paper {day(pick.entry_date)}: {int(pick.shares)} share(s) at US${pick.entry_px_usd:,.2f} "
               f"= S${pick.cost_sgd:,.2f}" if isinstance(pick.entry_date, str) else
               f"To be bought on paper at the first close after {pick.logged_at_utc} UTC "
               f"(about {sh} share(s), S${sh*px*fx.iloc[-1]:,.2f} at the latest price)")
        week = (f'<div class="big"><span class="gold">{escape(pick.ticker)}</span> {escape(str(pick["name"]))}</div>'
                f'<div class="muted">{escape(str(pick.sector))} &middot; signal {day(pick.signal_date)} &middot; held 252 trading days</div>'
                f'<div class="stats"><div><label>Stock record</label>{int(pick.stock_wins)}/{B.N_STOCK} <small>needs {B.MIN_STOCK}</small></div>'
                f'<div><label>Same conditions</label>{int(pick.same_wins)}/{B.N_SAME} <small>needs {B.MIN_SAME}</small></div>'
                f'<div><label>Market record</label>{int(pick.market_wins)}/{B.N_MKT} <small>needs {B.MIN_MKT}</small></div></div>'
                f'<div class="note">{buy}.</div>')

    pending_rows = [[f"<b>{escape(r.ticker)}</b> <small>{escape(str(r['name']))}</small>", day(r.signal_date),
                     "waiting for its buying close", "&ndash;", "&ndash;", "&ndash;", "&ndash;", "&ndash;"]
                    for _, r in pend.iterrows()]
    open_rows = [[f"<b>{escape(r.ticker)}</b> <small>{escape(str(r['name']))}</small>", day(r.signal_date),
                  f"{day(r.entry_date)} @ US${r.entry_px_usd:,.2f}", f"{int(r.shares)}", f"S${r.cost_sgd:,.2f}",
                  f'<span style="color:{col(r.now_pnl)}">{money(r.now_pnl)}</span> <small>({r.now_ret:+.1f}% in US$)</small>',
                  money(r.now_spy), f"{int(r.days_held)}/{B.HOLD}"] for _, r in open_.iterrows()] if len(open_) else []
    done_rows = [[f"<b>{escape(r.ticker)}</b>", f"{day(r.entry_date)} &rarr; {day(r.exit_date)}", f"S${r.cost_sgd:,.2f}",
                  f'<span style="color:{col(r.return_pct)}">{"WIN" if r.win else "LOSS"}</span>', f"{r.return_pct:+.1f}%",
                  f'<span style="color:{col(r.pnl_sgd)}">{money(r.pnl_sgd)}</span>', money(r.spy_pnl_sgd)]
                 for _, r in done.sort_values("exit_date", ascending=False).iterrows()] if len(done) else []
    taken = set(log[log.status.isin(["OPEN", "PENDING_ENTRY"])].ticker)
    passing = [[f"{n}", f"<b>{tickers[j]}</b> <small>{escape(str(info.at[tickers[j], 'name']))}</small>",
                f"{int(M['stock'][w, j])}/{B.N_STOCK}", f"{int(M['same'][w, j])}/{B.N_SAME}",
                f"US${raw[tickers[j]].dropna().iloc[-1]:,.2f}", "already picked" if tickers[j] in taken else ""]
               for n, j in enumerate(B.ordered(mask[w], score[w]), 1)]
    history = [[day(r.signal_date), escape(r.ticker) if isinstance(r.ticker, str) else "no pick", f"{int(r.n_pass)}",
                r.status.replace("_", " ").lower()] for _, r in log.sort_values("signal_date", ascending=False).iterrows()]

    updated = now_utc.tz_convert(SGT).strftime("%d %b %Y, %H:%M SGT")
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rule B Stock Picks</title>
<style>
 :root{{--bg:#0C0E0D;--card:#141614;--card2:#1B1E1B;--border:#2C302C;--text:#DDE8DD;--muted:#7A8F7A;--gold:#C9A84C;--green:#4DB87A;--red:#E05555;
   --mono:'IBM Plex Mono',ui-monospace,monospace}}
 *{{box-sizing:border-box;margin:0;padding:0}} body{{background:var(--bg);color:var(--text);font:14px/1.5 Inter,system-ui,sans-serif}}
 .page{{max-width:1000px;margin:0 auto;padding:32px 16px 70px}}
 .card{{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:20px 22px}}
 h1{{font:400 28px 'DM Serif Display',Georgia,serif}} h1 em{{color:var(--gold)}}
 h2{{font:600 10px var(--mono);letter-spacing:.18em;text-transform:uppercase;color:var(--muted);margin:28px 0 12px}}
 .muted,small{{color:var(--muted);font-size:12px}} .gold{{color:var(--gold)}} .big{{font-size:22px;font-weight:600}}
 .stats{{display:flex;flex-wrap:wrap;gap:22px;margin-top:14px;font-family:var(--mono);font-size:14px}}
 .stats label{{display:block;font-size:9px;letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}}
 .note{{margin-top:12px;font-size:12px;color:var(--muted)}} .empty{{color:var(--muted);padding:10px 0;text-align:center}}
 .scroll{{overflow-x:auto}} table{{width:100%;border-collapse:collapse;font-size:12px}}
 th{{font:600 9px var(--mono);letter-spacing:.1em;text-transform:uppercase;color:var(--muted);text-align:left;padding:8px 10px;border-bottom:2px solid var(--border);white-space:nowrap}}
 td{{padding:9px 10px;border-bottom:1px solid var(--border);vertical-align:top}} tr:last-child td{{border-bottom:none}}
 .legend{{font-size:11px;color:var(--muted);margin-top:6px}} details summary{{cursor:pointer;color:var(--gold)}}
</style></head><body><div class="page">
<div class="card"><h1>Rule B <em>Stock Picks</em></h1>
<div class="muted">Paper portfolio only, no real money &middot; locked 28 Nov 2026 &middot; updated {updated} &middot; prices to {day(spy.index[-1])} &middot; {len(tickers)} S&amp;P 500 stocks scanned</div></div>

<h2>This week's pick</h2><div class="card">{week}
<div class="note">Market check this week: <b style="color:{col(1 if on else -1)}">{"ON" if on else "OFF"}</b> ({int(mkt)}/{B.N_MKT}). Next weekly signal in {left} trading day(s).</div></div>

<h2>Paper portfolio</h2><div class="card">
<div class="stats" style="margin-top:0">
 <div><label>Picks bought</label>{len(bought)}</div><div><label>Money put in</label>{money(invested, False)}</div>
 <div><label>Value of open picks</label>{money(open_value, False)}</div>
 <div><label>Net profit</label><span style="color:{col(net)}">{money(net)}{f" ({net/invested:+.1%})" if invested else ""}</span></div>
 <div><label>Closed profit</label>{money(realised)}</div>
 <div><label>Average return per pick</label>{f"{bought.now_ret.mean():+.1f}%" if len(bought) else "&ndash;"} <small>in US$, every pick counted equally</small></div>
 <div><label>Same money in market</label>{money(net_spy)}</div>
 <div><label>Results</label>{wins} won, {len(done)-wins} lost</div>
 <div><label>Hit rate</label>{f"{wins/len(done):.0%}" if len(done) else "none finished"} <small>past test 83%</small></div>
</div><div style="margin-top:14px">{chart(curve)}</div>
<div class="note">Each pick buys as many whole shares as about S${B.BUDGET_SGD:.0f} covers, or 1 share if one costs more. Profit includes dividends, the USD/SGD move and a 0.05% cost. A win or loss is judged on the US$ return, so a win can still show a small S$ loss.</div></div>

<h2>Picks we are on</h2><div class="card">{table(["Stock", "Signal", "Bought", "Shares", "Cost", "Profit now", "Market, same money", "Days held"], pending_rows + open_rows, "No open picks.")}</div>

<h2>Finished picks</h2><div class="card">{table(["Stock", "Held", "Cost", "Result", "Return", "Profit", "Market, same money"], done_rows, "The first result arrives 252 trading days after the first buy.")}</div>

<h2>All stocks passing on {day(sig)}</h2><div class="card">{table(["Rank", "Stock", "Stock record", "Same conditions", "Latest price", ""], passing, "No stock passes this week.")}</div>

<h2>Weekly log</h2><div class="card">{table(["Signal day", "Pick", "Stocks passing", "Status"], history, "Nothing logged yet.")}</div>

<h2>How the rule works</h2><div class="card">
<p>A <b>match</b>: buy at the next day's close and hold 252 trading days. Higher at the end is a <b>win</b>, otherwise a <b>loss</b>. A new match starts every week; only finished matches count.</p>
<p style="margin-top:8px">A stock qualifies when all three are true: it won {B.MIN_STOCK}+ of its last {B.N_STOCK} matches; it won {B.MIN_SAME}+ of its last {B.N_SAME} matches that began with the market on today's side of its 200-day average; and the market itself won {B.MIN_MKT}+ of its last {B.N_MKT} matches. The best-ranked one without an open pick becomes the week's pick (exact ties go alphabetically).</p>
<h2 style="margin-top:18px">Past test (not the live record)</h2>
{table(["Period", "Picks", "Wins", "Win rate", "Any stock, same weeks"], [["2008&ndash;2016", "171", "142", "83.0%", "77.1%"], ["2017 onward", "35", "29", "82.9%", "67.4%"]], "")}
<div class="note">The past test flatters the rule: it was selected after checking later years, and it covers only companies that are in the S&amp;P 500 today. It looks at price records only, has no stop-loss, and can stay silent for years. The weekly log above is its first clean test. Nothing here is investment advice and nothing is traded.</div></div>
</div></body></html>"""
    HTML_PATH.write_text(html, encoding="utf-8")


def main():
    universe = pd.read_csv(HERE / "rule_b_universe.csv", parse_dates=["added"])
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
    log = log_new_weeks(load_log(), M, mask, score, tickers, info, spy, now)
    log = fill_and_resolve(log, spy, x, raw, fx)
    log.to_csv(LOG_PATH, index=False)
    pos, curve = positions(log, spy, x, fx)
    render(log, pos, curve, M, mask, score, tickers, info, raw, fx, spy, now)
    last = log.iloc[-1]
    print(f"Rule B: prices to {spy.index[-1].date()} | signal {M['dates'][-1].date()} | {int(mask[-1].sum())} passing | "
          f"latest pick {last.ticker if isinstance(last.ticker, str) else 'none'} ({last.status}) | log {len(log)} rows")


if __name__ == "__main__":
    main()
