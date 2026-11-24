"""Monitoring report for a pipeline run, built from the warehouse itself (runs/pipeline/report.html)."""
from __future__ import annotations

import html
from pathlib import Path

CSS = """
:root{--bg:#f5f6f4;--card:#fff;--ink:#1c1f23;--muted:#5f656d;--line:#dde0dc;--bar:#2f6fb5;--ok:#1f7a45;--bad:#b23a24;--warn:#946c00}
@media (prefers-color-scheme:dark){:root{--bg:#14171a;--card:#1d2126;--ink:#eceef0;--muted:#a3a9b0;--line:#30353b;--bar:#78a6e6;--ok:#57c182;--bad:#ef7d65;--warn:#e0bb4e}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1060px;margin:0 auto;padding:24px 16px 48px}h1{font-size:26px;margin:0}h2{font-size:17px;margin:28px 0 10px}
.sub{color:var(--muted);margin:4px 0 18px}.pill{display:inline-block;padding:2px 10px;border-radius:99px;font-weight:600;font-size:13px;color:#fff}
.ok{background:var(--ok)}.bad{background:var(--bad)}.warn{background:var(--warn)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}
.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.tile b{display:block;font-size:28px;font-variant-numeric:tabular-nums}.tile span{color:var(--muted);font-size:13px}
.wrap{overflow-x:auto;background:var(--card);border:1px solid var(--line);border-radius:10px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:7px 12px;text-align:left;border-bottom:1px solid var(--line);white-space:nowrap}
th{font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted)}tr:last-child td{border-bottom:0}
td.num{text-align:right}.bar{height:10px;background:var(--bar);border-radius:3px;min-width:2px}
.funnel td:last-child{width:45%}code{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:10px 12px;display:block;white-space:pre;overflow-x:auto;font-size:13px}
"""


def _table(head: list[str], rows: list[list], num: set[int] = frozenset(), cls: str = "") -> str:
    th = "".join(f"<th>{html.escape(h)}</th>" for h in head)
    body = "".join("<tr>" + "".join(
        f'<td class="num">{c}</td>' if i in num else f"<td>{c}</td>" for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="wrap"><table class="{cls}"><tr>{th}</tr>{body}</table></div>'


def _esc(x) -> str:
    return html.escape("" if x is None else str(x))


def write_report(con, run_id: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    run = con.execute("SELECT started_at, seconds, status, git_commit, n_loaded, n_unchanged, n_quarantined "
                      "FROM runs WHERE run_id = ?", [run_id]).fetchone()
    total = con.execute("SELECT count(*) FROM records").fetchone()[0]
    gates = con.execute("SELECT source, origin, passed, total, rate, ok FROM gates WHERE run_id = ? ORDER BY source",
                        [run_id]).fetchall()
    stages = con.execute("SELECT source, stage, n_in, n_out, seconds FROM stage_log WHERE run_id = ?",
                         [run_id]).fetchall()
    by = {(s, st): (i, o, sec) for s, st, i, o, sec in stages}
    q = con.execute("SELECT record_id, reason FROM quarantine WHERE run_id = ? ORDER BY record_id", [run_id]).fetchall()
    splits = con.execute("SELECT source, split, count(*), sum(n_actions) FROM records GROUP BY 1, 2 ORDER BY 1, 2").fetchall()
    procs = con.execute("SELECT procedure, count(*), round(avg(n_actions), 1), round(avg(area_ratio), 3) FROM records "
                        "WHERE source = 'sim' GROUP BY 1 ORDER BY 1").fetchall()
    has_batches = con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = 'batches'").fetchone()[0]
    batches = con.execute("SELECT source, batch, n_episodes, n_loaded, n_quarantined, coalesce(n_deferred, 0), "
                          "seconds FROM batches "
                          "WHERE run_id = ? ORDER BY finished_at", [run_id]).fetchall() if has_batches else []
    hist = con.execute("SELECT run_id, started_at, seconds, n_loaded, n_unchanged, n_quarantined, status, git_commit "
                       "FROM runs ORDER BY started_at DESC LIMIT 10").fetchall()

    status_pill = '<span class="pill ok">All gates passed</span>' if run[2] == "ok" else \
        '<span class="pill bad">Gate failed</span>'
    tiles = "".join(f'<div class="tile"><b>{v}</b><span>{k}</span></div>' for k, v in [
        ("records in warehouse", total), ("loaded this run", run[4]),
        ("unchanged, skipped", run[5]), ("quarantined this run", run[6]), ("run time (s)", run[1])])

    funnel_rows, peak = [], max([i for i, _, _ in by.values()] or [1])
    for src, origin, passed, tot, rate, ok in gates:
        ing = by.get((src, "ingest"), (0, 0, 0))[0]
        load_in, load_out, _ = by.get((src, "transform+load"), (0, 0, 0))
        for label, n in [("ingested", ing), ("passed validation", passed), ("loaded (new or changed)", load_out),
                         ("unchanged, skipped", load_in - load_out)]:
            funnel_rows.append([f"<b>{_esc(src)}</b>" if label == "ingested" else "", label, n,
                                f'<div class="bar" style="width:{100 * n / peak:.1f}%"></div>'])
    gate_rows = [[_esc(s), _esc(o), f"{p}/{t}", f"{r:.0%}",
                  '<span class="pill ok">PASS</span>' if ok else '<span class="pill bad">FAIL</span>']
                 for s, o, p, t, r, ok in gates]
    stage_rows = [[_esc(s), _esc(st), i, o, f"{sec:.2f}"] for s, st, i, o, sec in stages]
    q_rows = [[_esc(r), _esc(m)] for r, m in q] or [["none", "every record passed"]]
    hist_rows = [[_esc(r), _esc(str(t)[:19]), f"{s:.1f}", n, u, qq,
                  '<span class="pill ok">ok</span>' if st == "ok" else '<span class="pill bad">gate failed</span>', _esc(g)]
                 for r, t, s, n, u, qq, st, g in hist]

    body = f"""<main>
<h1>ZUPA Data Pipeline Monitor</h1>
<p class="sub">Run {_esc(run_id)} · {_esc(str(run[0])[:19])} UTC · commit {_esc(run[3])} · {status_pill}</p>
<div class="tiles">{tiles}</div>
<h2>Source → warehouse, this run</h2>
{_table(["Source", "Stage", "Records", ""], funnel_rows, {2}, "funnel")}
{"<h2>Batches, this run</h2>" + _table(["Source", "Batch", "Episodes", "Loaded", "Quarantined", "Deferred", "Seconds"],
    [[_esc(a), b, c, d, e, g, f"{f:.1f}"] for a, b, c, d, e, g, f in batches], {1, 2, 3, 4, 5, 6}) if batches else ""}
<h2>Quality gates (≥ 90% of records must pass)</h2>
{_table(["Source", "Origin", "Passed", "Rate", "Gate"], gate_rows, {2, 3})}
<h2>Quarantined this run</h2>
{_table(["Record", "Reason"], q_rows)}
<h2>Warehouse contents</h2>
{_table(["Source", "Split", "Records", "Actions"], [[_esc(a), _esc(b), c, d or 0] for a, b, c, d in splits], {2, 3})}
<h2>Simulator episodes by procedure</h2>
{_table(["Procedure", "Episodes", "Mean actions", "Mean fold-area ratio"], [[_esc(p), n, a, r] for p, n, a, r in procs], {1, 2, 3})}
<h2>Stage timings</h2>
{_table(["Source", "Stage", "In", "Out", "Seconds"], stage_rows, {2, 3, 4})}
<h2>Run history</h2>
{_table(["Run", "Started (UTC)", "Seconds", "Loaded", "Unchanged", "Quarantined", "Status", "Commit"], hist_rows, {2, 3, 4, 5})}
<h2>Query the warehouse</h2>
<code>import duckdb
con = duckdb.connect("data/warehouse/zupa.duckdb", read_only=True)
con.sql("SELECT source, split, count(*) FROM records GROUP BY ALL").show()</code>
</main>"""
    page = (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>Pipeline Monitor</title><style>{CSS}</style>'
            f"</head><body>{body}</body></html>")
    path = out_dir / "report.html"
    path.write_text(page)
    return path
