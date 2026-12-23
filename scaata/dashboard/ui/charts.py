"""Plotly figures for the HANSEI dashboard. Each takes a frame from
`ui.data` and returns a figure; none touches Streamlit or the network."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from scaata.dashboard.ui import theme as T
from scaata.dashboard.ui.data import ADVISORS, short

CONFIG = {"displayModeBar": False, "scrollZoom": False}


def _layout(fig: go.Figure, height: int = 360, legend: bool = True, unified: bool = True) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=8, r=18, t=14, b=8), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(family=T.FONT, color=T.SOFT, size=12),
        hovermode="x unified" if unified else "closest",
        hoverlabel=dict(bgcolor=T.RAISED, bordercolor=T.LINE, font=dict(family=T.MONO, color=T.INK, size=12)),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)",
                    font=dict(color=T.SOFT)),
        dragmode=False)
    fig.update_xaxes(showgrid=False, linecolor=T.LINE, tickcolor=T.LINE, tickfont=dict(color=T.MUTED, family=T.MONO,
                     size=11), zeroline=False, showspikes=True, spikecolor=T.MUTED, spikethickness=1,
                     spikedash="dot", spikemode="across")
    fig.update_yaxes(gridcolor="#143238", linecolor="rgba(0,0,0,0)", tickfont=dict(color=T.MUTED, family=T.MONO,
                     size=11), zeroline=False)
    return fig


def empty(message: str, height: int = 220) -> go.Figure:
    fig = _layout(go.Figure(), height, legend=False)
    fig.add_annotation(text=message, showarrow=False, font=dict(color=T.MUTED, size=13))
    fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
    return fig


def _end_label(fig: go.Figure, x, y, text: str, colour: str, row: int | None = None) -> None:
    kwargs = dict(row=row, col=1) if row else {}
    fig.add_annotation(x=x, y=y, text=text, showarrow=False, xanchor="left", xshift=8,
                       font=dict(color=colour, size=12, family=T.FONT), **kwargs)


def race(equity: pd.DataFrame, trades: pd.DataFrame, mode: str = "value") -> go.Figure:
    """HANSEI against just holding. `mode`: "value" (rupees), "gap" (percentage points
    of the starting ₹10,000) or "drawdown" (fall from each one's own peak)."""
    if len(equity) < 2:
        return empty("The chart appears after the second session.")
    fig = go.Figure()
    x = equity["date"]
    if mode == "gap":
        gap = equity["gap"] * 100
        fig.add_trace(go.Scatter(x=x, y=gap.clip(lower=0), mode="lines", line=dict(width=0), fill="tozeroy",
                                 fillcolor="rgba(47,155,184,.28)", hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=x, y=gap.clip(upper=0), mode="lines", line=dict(width=0), fill="tozeroy",
                                 fillcolor="rgba(229,96,79,.28)", hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=x, y=gap, mode="lines", name="HANSEI minus holding",
                                 line=dict(color=T.INK, width=2), hovertemplate="%{y:+.2f} pts<extra></extra>"))
        fig.add_hline(y=0, line=dict(color=T.MUTED, width=1))
        fig.update_yaxes(ticksuffix=" pts")
        return _layout(fig, 380, legend=False)
    if mode == "drawdown":
        for column, name, colour in (("hold_dd", "Just holding", T.HOLD), ("hansei_dd", "HANSEI", T.HANSEI)):
            fig.add_trace(go.Scatter(x=x, y=equity[column] * 100, mode="lines", name=name,
                                     line=dict(color=colour, width=2), fill="tozeroy",
                                     fillcolor=_alpha(colour, .16),
                                     hovertemplate=name + " %{y:.2f}%<extra></extra>"))
        fig.update_yaxes(ticksuffix="%")
        return _layout(fig, 380)
    for column, name, colour in (("hold", "Just holding", T.HOLD), ("hansei", "HANSEI", T.HANSEI)):
        fig.add_trace(go.Scatter(x=x, y=equity[column], mode="lines", name=name, line=dict(color=colour, width=2.4),
                                 hovertemplate=name + " ₹%{y:,.0f}<extra></extra>"))
        _end_label(fig, x.iloc[-1], equity[column].iloc[-1], name, colour)
    if len(trades):
        level = equity.set_index("date")["hansei"]
        marks = trades[trades["date"].isin(level.index)]
        for action, symbol in (("BUY", "triangle-up"), ("SELL", "triangle-down")):
            part = marks[marks["action"] == action]
            if part.empty:
                continue
            fig.add_trace(go.Scatter(
                x=part["date"], y=level.loc[part["date"]].values, mode="markers", name=action.title(),
                marker=dict(symbol=symbol, size=11, color=T.ACTION_COLOURS[action], line=dict(color=T.BG, width=2)),
                customdata=part[["symbol", "qty", "price"]].assign(symbol=part["symbol"].map(short)).values,
                hovertemplate=action.title() + " %{customdata[1]} × %{customdata[0]} @ ₹%{customdata[2]:,.2f}"
                              "<extra></extra>"))
    fig.update_yaxes(tickprefix="₹", tickformat=",.0f")
    fig.update_layout(margin=dict(r=96))
    return _layout(fig, 380).update_layout(margin=dict(l=8, r=96, t=14, b=8))


def _alpha(colour: str, alpha: float) -> str:
    r, g, b = (int(colour[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


def waterfall(story: dict) -> go.Figure:
    """Holding's return, then what being under-invested cost, then what stock choice added."""
    steps = [("Just holding", story["hold"], "absolute"), ("Not fully invested", story["exposure"], "relative"),
             ("Which stocks it held", story["selection"], "relative"), ("HANSEI", story["hansei"], "total")]
    fig = go.Figure(go.Waterfall(
        x=[s[0] for s in steps], y=[s[1] * 100 for s in steps], measure=[s[2] for s in steps],
        text=[f"{s[1]:+.2%}" for s in steps], textposition="outside", textfont=dict(family=T.MONO, color=T.INK),
        connector=dict(line=dict(color=T.LINE, width=1)),
        increasing=dict(marker=dict(color=T.UP)), decreasing=dict(marker=dict(color=T.DOWN)),
        totals=dict(marker=dict(color=T.HANSEI)), width=0.5,
        hovertemplate="%{x}: %{y:+.2f}%<extra></extra>", cliponaxis=False))
    fig.update_yaxes(ticksuffix="%")
    fig = _layout(fig, 320, legend=False, unified=False)
    fig.update_xaxes(showspikes=False)
    return fig


def allocation_bar(parts: list[tuple[str, float]]) -> go.Figure:
    total = sum(v for _, v in parts) or 1.0
    fig = go.Figure()
    shades = ["#2F9BB8", "#3FA9C5", "#57B6CF", "#74C3D8", "#93D0E1"]
    for i, (label, value) in enumerate(parts):
        cash = label == "Liquid fund"
        colour = "#3B5257" if cash else shades[i % len(shades)]
        fig.add_trace(go.Bar(y=[""], x=[value], orientation="h", name=label,
                             marker=dict(color=colour, line=dict(color=T.PANEL, width=2)),
                             text=f"{label}<br>{value / total:.0%}", textposition="inside", textangle=0, insidetextanchor="middle",
                             textfont=dict(color=T.INK if cash else "#04161A", size=12, family=T.FONT),
                             hovertemplate=f"{label}: ₹%{{x:,.0f}} ({value / total:.1%})<extra></extra>"))
    fig.update_layout(barmode="stack")
    fig = _layout(fig, 120, legend=False, unified=False)
    fig.update_xaxes(visible=False, showspikes=False); fig.update_yaxes(visible=False)
    return fig


def exposure_map(decisions: pd.DataFrame) -> go.Figure:
    """Stock × session: how much of its share HANSEI held, with its trades marked."""
    if decisions.empty:
        return empty("No decisions yet.")
    grid = decisions.pivot(index="symbol", columns="session", values="held")
    reasons = decisions.pivot(index="symbol", columns="session", values="reason")
    labels = [short(s) for s in grid.index]
    x = [d.strftime("%d %b") for d in grid.columns]
    fig = go.Figure(go.Heatmap(
        z=grid.values, x=x, y=labels, zmin=0, zmax=1.2, colorscale=T.SEQUENTIAL, xgap=2, ygap=2,
        customdata=reasons.values, hovertemplate="%{y} · %{x}<br>held %{z:.0%} of its share<br>%{customdata}"
                                                 "<extra></extra>",
        colorbar=dict(title=dict(text="held", font=dict(color=T.MUTED, size=11)), tickformat=".0%", thickness=10,
                      len=0.9, tickfont=dict(color=T.MUTED, family=T.MONO, size=10), outlinewidth=0)))
    acted = decisions[decisions["action"] != "HOLD"]
    for action, symbol in (("BUY", "triangle-up"), ("SELL", "triangle-down"), ("REBALANCE", "diamond")):
        part = acted[acted["action"] == action]
        if part.empty:
            continue
        fig.add_trace(go.Scatter(x=[d.strftime("%d %b") for d in part["session"]], y=part["symbol"].map(short),
                                 mode="markers", name=action.title(), hoverinfo="skip",
                                 marker=dict(symbol=symbol, size=9, color=T.INK, line=dict(color=T.BG, width=1))))
    fig = _layout(fig, 300, unified=False)
    fig.update_xaxes(showspikes=False, type="category", nticks=12); fig.update_yaxes(showgrid=False, autorange="reversed")
    return fig


def views_map(decisions: pd.DataFrame, symbol: str) -> go.Figure:
    """One stock: each advisor's view on every session, −1 (get out) to +1 (own it)."""
    part = decisions[decisions["symbol"] == symbol].sort_values("session")
    if part.empty:
        return empty("No views recorded for this stock yet.")
    x = [d.strftime("%d %b") for d in part["session"]]
    fig = go.Figure(go.Heatmap(
        z=[part[a].values for a in ADVISORS], x=x, y=[T.ADVISOR_LABELS[a] for a in ADVISORS], zmin=-1, zmax=1,
        colorscale=T.DIVERGING, xgap=2, ygap=2, hovertemplate="%{y} · %{x}<br>view %{z:+.2f}<extra></extra>",
        colorbar=dict(tickvals=[-1, 0, 1], ticktext=["get out", "no view", "own it"], thickness=10, len=0.9,
                      tickfont=dict(color=T.MUTED, size=10), outlinewidth=0)))
    fig = _layout(fig, 230, legend=False, unified=False)
    fig.update_xaxes(showspikes=False, type="category", nticks=12); fig.update_yaxes(showgrid=False, autorange="reversed")
    return fig


def trust_lines(trust: pd.DataFrame, lessons: pd.DataFrame) -> go.Figure:
    if trust.empty:
        return empty("Trust is equal (25% each) until the first lesson.")
    fig = go.Figure()
    fig.add_hline(y=25, line=dict(color=T.MUTED, width=1, dash="dot"),
                  annotation_text="equal trust · 25%", annotation_position="bottom left",
                  annotation_font=dict(color=T.MUTED, size=11))
    for advisor in ADVISORS:
        colour = T.ADVISOR_COLOURS[advisor]
        fig.add_trace(go.Scatter(x=trust["session"], y=trust[advisor] * 100, mode="lines",
                                 name=T.ADVISOR_LABELS[advisor], line=dict(color=colour, width=2.4),
                                 hovertemplate=T.ADVISOR_LABELS[advisor] + " %{y:.1f}%<extra></extra>"))
        _end_label(fig, trust["session"].iloc[-1], trust[advisor].iloc[-1] * 100, T.ADVISOR_LABELS[advisor], colour)
    if len(lessons):
        first = lessons["learned_on"].min()
        fig.add_vline(x=first, line=dict(color=T.TAN, width=1, dash="dash"))
        fig.add_annotation(x=first, y=1, yref="paper", text="first lesson", showarrow=False, xanchor="left", xshift=6,
                           font=dict(color=T.TAN, size=11))
    fig.update_yaxes(ticksuffix="%")
    return _layout(fig, 360).update_layout(margin=dict(l=8, r=96, t=14, b=8))


def lessons_strip(lessons: pd.DataFrame) -> go.Figure:
    """Each lesson, as how far it moved trust in each advisor."""
    if lessons.empty:
        return empty("No lessons yet: the first judgement comes 20 sessions after the first belief.")
    fig = go.Figure()
    x = [d.strftime("%d %b") for d in lessons["about_day"]]
    for advisor in ADVISORS:
        fig.add_trace(go.Bar(x=x, y=lessons[f"d_{advisor}"] * 100, name=T.ADVISOR_LABELS[advisor],
                             marker=dict(color=T.ADVISOR_COLOURS[advisor], line=dict(color=T.PANEL, width=1)),
                             hovertemplate=T.ADVISOR_LABELS[advisor] + " %{y:+.2f} pts<extra></extra>"))
    fig.update_layout(barmode="relative", bargap=0.35)
    fig.add_hline(y=0, line=dict(color=T.MUTED, width=1))
    fig.update_yaxes(ticksuffix=" pts")
    fig = _layout(fig, 300)
    fig.update_xaxes(type="category", title=dict(text="the day the judged beliefs were formed",
                                                 font=dict(color=T.MUTED, size=11)))
    return fig


def hit_rates(advisor_scores: dict) -> go.Figure:
    """Share of each advisor's opinions that pointed the right way, at two horizons."""
    fig = go.Figure()
    fig.add_vline(x=50, line=dict(color=T.MUTED, width=1, dash="dot"))
    names = [a for a in (*ADVISORS, "relstr", "rebound")]
    for horizon, label, symbol in (("5_sessions", "after 5 sessions", "circle"),
                                   ("20_sessions", "after 20 sessions", "diamond")):
        scores = advisor_scores.get(horizon, {})
        rows = [(a, scores[a]) for a in names if scores.get(a, {}).get("hit_rate") is not None]
        if not rows:
            continue
        fig.add_trace(go.Scatter(
            x=[r["hit_rate"] * 100 for _, r in rows], y=[T.ADVISOR_LABELS[a] for a, _ in rows], mode="markers",
            name=label, marker=dict(symbol=symbol, size=13, color=[T.ADVISOR_COLOURS[a] for a, _ in rows],
                                    line=dict(color=T.BG, width=2)),
            customdata=[r["judged"] for _, r in rows],
            hovertemplate="%{y} · " + label + "<br>right %{x:.0f}% of %{customdata} opinions<extra></extra>"))
    fig.update_xaxes(range=[20, 80], ticksuffix="%", showspikes=False)
    fig.update_yaxes(showgrid=True, autorange="reversed")
    fig.add_annotation(x=50, y=1.02, yref="paper", text="coin flip", showarrow=False, yanchor="bottom",
                       font=dict(color=T.MUTED, size=11))
    return _layout(fig, 300, unified=False).update_layout(margin=dict(l=8, r=18, t=44, b=8),
                                                           legend=dict(y=1.12))


def beliefs_map(beliefs: pd.DataFrame) -> go.Figure:
    """Every belief on file: judged ones coloured by what the stock did next, pending ones hollow."""
    if beliefs.empty:
        return empty("No beliefs recorded yet.")
    judged = beliefs[beliefs["judged"]]
    pending = beliefs[~beliefs["judged"]]
    fig = go.Figure()
    if len(judged):
        fig.add_trace(go.Scatter(
            x=judged["date"], y=judged["symbol"].map(short), mode="markers", name="judged",
            marker=dict(symbol="square", size=13, color=judged["forward_return"] * 100, cmin=-15, cmax=15,
                        colorscale=T.DIVERGING,
                        colorbar=dict(title=dict(text="next 20 sessions", font=dict(color=T.MUTED, size=11)),
                                      ticksuffix="%", thickness=10, len=0.9, outlinewidth=0,
                                      tickfont=dict(color=T.MUTED, family=T.MONO, size=10))),
            hovertemplate="%{y} · believed on %{x|%d %b}<br>then %{marker.color:+.1f}% vs a liquid fund"
                          "<extra></extra>"))
    if len(pending):
        fig.add_trace(go.Scatter(
            x=pending["date"], y=pending["symbol"].map(short), mode="markers", name="waiting to be judged",
            marker=dict(symbol="square-open", size=12, color=T.MUTED, line=dict(width=1.5)),
            hovertemplate="%{y} · believed on %{x|%d %b}<br>not yet 20 sessions old<extra></extra>"))
    fig = _layout(fig, 280, unified=False)
    fig.update_xaxes(showspikes=False); fig.update_yaxes(showgrid=False, autorange="reversed")
    return fig


def news_bubbles(news: pd.DataFrame) -> go.Figure:
    """Every material story: when, about whom, how good or bad, how much it mattered."""
    if news.empty:
        return empty("No material stories recorded yet.")
    frame = news.dropna(subset=["published"])
    wrapped = frame["title"].str.wrap(46).str.replace("\n", "<br>")
    fig = go.Figure(go.Scatter(
        x=frame["published"], y=frame["symbol"].map(short), mode="markers",
        marker=dict(size=(9 + 14 * frame["material"] + 3 * frame["count"].clip(upper=5)).tolist(),
                    color=frame["sentiment"], cmin=-1, cmax=1, colorscale=T.DIVERGING, opacity=0.9,
                    line=dict(color=T.BG, width=2),
                    colorbar=dict(tickvals=[-1, 0, 1], ticktext=["bad", "neutral", "good"], thickness=10, len=0.9,
                                  outlinewidth=0, tickfont=dict(color=T.MUTED, size=10))),
        customdata=list(zip(wrapped, frame["source"], frame["material"], frame["count"])),
        hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]} · %{x|%d %b}<br>sentiment %{marker.color:+.2f} · "
                      "materiality %{customdata[2]:.1f} · %{customdata[3]} outlet(s)<extra></extra>"))
    fig = _layout(fig, 380, legend=False, unified=False)
    fig.update_xaxes(showspikes=False); fig.update_yaxes(showgrid=True, autorange="reversed")
    return fig


def news_views(decisions: pd.DataFrame) -> go.Figure:
    """The news advisor's view per stock per session."""
    if decisions.empty:
        return empty("No news views yet.")
    grid = decisions.pivot(index="symbol", columns="session", values="news")
    fig = go.Figure(go.Heatmap(
        z=grid.values, x=[d.strftime("%d %b") for d in grid.columns], y=[short(s) for s in grid.index],
        zmin=-1, zmax=1, colorscale=T.DIVERGING, xgap=2, ygap=2,
        hovertemplate="%{y} · %{x}<br>news view %{z:+.2f}<extra></extra>",
        colorbar=dict(tickvals=[-1, 0, 1], ticktext=["bad", "silent", "good"], thickness=10, len=0.9,
                      outlinewidth=0, tickfont=dict(color=T.MUTED, size=10))))
    fig = _layout(fig, 260, legend=False, unified=False)
    fig.update_xaxes(showspikes=False, type="category", nticks=12); fig.update_yaxes(showgrid=False, autorange="reversed")
    return fig


def backtest(curve: pd.DataFrame) -> go.Figure:
    """Top: both equity curves. Bottom: each one's fall from its own peak. Shared time axis."""
    if curve.empty:
        return empty("Run `python -m scaata.agent.backtest` to produce the replay.")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.64, 0.36], vertical_spacing=0.05)
    for column, name, colour in (("hold", "Just holding", T.HOLD), ("hansei", "HANSEI", T.HANSEI)):
        fig.add_trace(go.Scatter(x=curve["date"], y=curve[column], mode="lines", name=name, legendgroup=name,
                                 line=dict(color=colour, width=2),
                                 hovertemplate=name + " ₹%{y:,.0f}<extra></extra>"), row=1, col=1)
        fig.add_trace(go.Scatter(x=curve["date"], y=curve[f"{column}_dd"] * 100, mode="lines", name=name,
                                 legendgroup=name, showlegend=False, line=dict(color=colour, width=1.6),
                                 fill="tozeroy", fillcolor=_alpha(colour, .16),
                                 hovertemplate=name + " %{y:.1f}% below peak<extra></extra>"), row=2, col=1)
    fig = _layout(fig, 520)
    fig.update_yaxes(tickprefix="₹", tickformat=",.0f", row=1, col=1)
    fig.update_yaxes(ticksuffix="%", row=2, col=1)
    fig.update_xaxes(rangeslider=dict(visible=False))
    fig.update_layout(dragmode="zoom")
    return fig


def drawdown_dumbbell(blocks: pd.DataFrame) -> go.Figure:
    """Worst fall in each multi-year block: HANSEI's dot against holding's."""
    if blocks.empty:
        return empty("Run `python -m scaata.agent.backtest --long` to produce the blocks.")
    fig = go.Figure()
    for _, row in blocks.iterrows():
        fig.add_trace(go.Scatter(x=[row["hold_dd"] * 100, row["hansei_dd"] * 100], y=[row["block"]] * 2, mode="lines",
                                 line=dict(color=T.LINE, width=4), hoverinfo="skip", showlegend=False))
    for column, name, colour in (("hold_dd", "Just holding", T.HOLD), ("hansei_dd", "HANSEI", T.HANSEI)):
        fig.add_trace(go.Scatter(x=blocks[column] * 100, y=blocks["block"], mode="markers", name=name,
                                 marker=dict(size=14, color=colour, line=dict(color=T.BG, width=2)),
                                 hovertemplate=name + " · %{y}<br>worst fall %{x:.1f}%<extra></extra>"))
    fig.update_xaxes(ticksuffix="%", showspikes=False)
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, 320, unified=False)


def return_bars(blocks: pd.DataFrame) -> go.Figure:
    """Yearly return difference in each block: above zero HANSEI won, below it lost."""
    if blocks.empty:
        return empty("Run `python -m scaata.agent.backtest --long` to produce the blocks.")
    values = blocks["cagr_diff"] * 100
    fig = go.Figure(go.Bar(
        x=blocks["block"], y=values, width=0.5, marker=dict(color=[T.UP if v >= 0 else T.DOWN for v in values]),
        text=[f"{v:+.1f}" for v in values], textposition="outside", cliponaxis=False,
        textfont=dict(family=T.MONO, color=T.INK),
        hovertemplate="%{x}<br>HANSEI minus holding: %{y:+.2f}% a year<extra></extra>"))
    fig.add_hline(y=0, line=dict(color=T.MUTED, width=1))
    fig.update_yaxes(ticksuffix="%")
    fig = _layout(fig, 320, legend=False, unified=False)
    fig.update_xaxes(showspikes=False, type="category")
    return fig


def knob_grid(grid: list[dict]) -> go.Figure:
    """Sharpe edge over holding for every setting of the two tuning knobs."""
    if not grid:
        return empty("No settings grid in the backtest report.")
    frame = pd.DataFrame(grid)
    table = frame.pivot(index="act_threshold", columns="min_hold_days", values="sharpe_diff")
    bound = max(0.3, float(frame["sharpe_diff"].abs().max()))
    fig = go.Figure(go.Heatmap(
        z=table.values, x=[f"wait {d} sessions" for d in table.columns],
        y=[f"act on a {t:.0%} gap" for t in table.index], zmin=-bound, zmax=bound, colorscale=T.DIVERGING,
        xgap=3, ygap=3, text=[[f"{v:+.2f}" for v in row] for row in table.values], texttemplate="%{text}",
        textfont=dict(family=T.MONO, color=T.INK, size=13), showscale=False,
        hovertemplate="%{y}, %{x}<br>Sharpe edge over holding %{z:+.2f}<extra></extra>"))
    fig = _layout(fig, 260, legend=False, unified=False)
    fig.update_xaxes(showspikes=False, side="bottom"); fig.update_yaxes(showgrid=False)
    return fig


def forest(signals: pd.DataFrame) -> go.Figure:
    """Each advisor's return spread with its 95% interval. An interval crossing zero is not evidence."""
    if signals.empty:
        return empty("Run `python -m scaata.agent.signal_study` to produce the study.")
    fig = go.Figure()
    fig.add_vline(x=0, line=dict(color=T.MUTED, width=1))
    splits = list(dict.fromkeys(signals["split"]))
    for split, symbol in zip(splits, ("circle", "diamond", "square")):
        part = signals[signals["split"] == split]
        fig.add_trace(go.Scatter(
            x=part["spread"] * 100, y=[T.ADVISOR_LABELS.get(a, a) for a in part["advisor"]], mode="markers",
            name=split, marker=dict(symbol=symbol, size=11, color=[T.ADVISOR_COLOURS.get(a, T.MUTED)
                                                                   for a in part["advisor"]],
                                    line=dict(color=T.BG, width=2)),
            error_x=dict(type="data", symmetric=False, array=(part["high"] - part["spread"]) * 100,
                         arrayminus=(part["spread"] - part["low"]) * 100, color=T.MUTED, thickness=1.4, width=4),
            customdata=list(zip(part["low"] * 100, part["high"] * 100, part["opinions"])),
            hovertemplate="%{y} · " + split + "<br>spread %{x:+.2f}% (95% CI %{customdata[0]:+.2f} to "
                          "%{customdata[1]:+.2f})<br>%{customdata[2]:,} opinions<extra></extra>"))
    fig.update_layout(scattermode="group", scattergap=0.5)
    fig.update_xaxes(ticksuffix="%", showspikes=False)
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, 300, unified=False)


def market(prices: pd.DataFrame, days: int) -> go.Figure:
    """The five stocks and the Nifty, rebased to 100 at the start of the window."""
    window = prices.tail(days).dropna(how="all")
    if len(window) < 2:
        return empty("Not enough price history.")
    fig = go.Figure()
    shades = ["#2F9BB8", "#3FA873", "#B26BC9", "#C4822B", "#E5604F"]
    stocks = [c for c in window.columns if not str(c).startswith("^")]
    for column in [c for c in window.columns if str(c).startswith("^")] + stocks:
        series = window[column].dropna()
        if series.empty:
            continue
        rebased = series / series.iloc[0] * 100
        index = str(column).startswith("^")
        colour = T.INK if index else shades[stocks.index(column) % len(shades)]
        fig.add_trace(go.Scatter(x=rebased.index, y=rebased, mode="lines", name=short(column),
                                 line=dict(color=colour, width=1.6 if index else 2, dash="dot" if index else "solid"),
                                 hovertemplate=short(column) + " %{y:.1f}<extra></extra>"))
    fig.add_hline(y=100, line=dict(color=T.LINE, width=1))
    return _layout(fig, 380)


VERDICT_COLOURS = {"supported": "#3FA873", "not_supported": T.DOWN, "inconclusive": T.HOLD,
                   "failed_review": "#B26BC9", "ran": T.MUTED, "registered": T.MUTED}
VERDICT_WORDS = {"supported": "Supported", "not_supported": "Not supported", "inconclusive": "Inconclusive",
                 "failed_review": "Failed review", "ran": "Awaiting review", "registered": "Filed, not run"}


def evidence_map(records: list[dict]) -> go.Figure:
    """Each Sharpe-based experiment as a dot: its effect in the tuning years against its effect
    in the years the rule was never tuned on. Only the top-right or bottom-left corner is a
    consistent result."""
    rows = []
    for r in records:
        primary = (r.get("results") or {}).get("primary") or {}
        values = primary.get("values") or {}
        if "tune" in values and "holdout" in values and primary.get("label", "").startswith("Sharpe"):
            verdict = (r.get("review") or {}).get("verdict", "ran")
            rows.append((r["title"], values["tune"], values["holdout"], verdict, primary["label"]))
    if not rows:
        return empty("No experiments with a result in both spans yet.")
    bound = max(0.25, max(max(abs(x), abs(y)) for _, x, y, _, _ in rows) * 1.35)
    fig = go.Figure()
    for x0, x1, y0, y1 in ((0, bound, 0, bound), (-bound, 0, -bound, 0)):
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, fillcolor="rgba(47,155,184,.07)", line=dict(width=0),
                      layer="below")
    fig.add_hline(y=0, line=dict(color=T.MUTED, width=1)); fig.add_vline(x=0, line=dict(color=T.MUTED, width=1))
    for text, x, y, ax, ay in (("better in both spans", bound, bound, "right", "top"),
                               ("worse in both spans", -bound, -bound, "left", "bottom"),
                               ("only in the tuning years", bound, -bound, "right", "bottom"),
                               ("only in the later years", -bound, bound, "left", "top")):
        fig.add_annotation(x=x, y=y, text=text, showarrow=False, xanchor=ax, yanchor=ay,
                           font=dict(color=T.MUTED, size=11), xshift=-6 if ax == "right" else 6,
                           yshift=-4 if ay == "top" else 4)
    for verdict in dict.fromkeys(v for *_, v, _ in rows):
        part = [r for r in rows if r[3] == verdict]
        fig.add_trace(go.Scatter(
            x=[r[1] for r in part], y=[r[2] for r in part], mode="markers+text", name=VERDICT_WORDS[verdict],
            text=[r[0] for r in part], textposition="top center", textfont=dict(color=T.SOFT, size=11),
            marker=dict(size=16, color=VERDICT_COLOURS[verdict], line=dict(color=T.BG, width=2)),
            customdata=[r[4] for r in part],
            hovertemplate="<b>%{text}</b><br>%{customdata}<br>2007–2019: %{x:+.3f}<br>2020 on: %{y:+.3f}"
                          "<extra></extra>"))
    fig.update_xaxes(range=[-bound, bound], showspikes=False,
                     title=dict(text="effect in 2007–2019 (the years the rule was tuned on)",
                                font=dict(color=T.MUTED, size=11)))
    fig.update_yaxes(range=[-bound, bound], title=dict(text="effect in 2020 onward (never tuned on)",
                                                       font=dict(color=T.MUTED, size=11)))
    return _layout(fig, 440, unified=False)


def regime_bars(table: list[dict]) -> go.Figure:
    """HANSEI's yearly return minus holding's, inside each market condition, per span."""
    if not table:
        return empty("The market-condition study has not been run.")
    names = {"up": "Basket rising", "down": "Basket falling", "calm": "Calm", "choppy": "Choppy"}
    spans = {"tune": ("2007–2019", "circle", 0.55), "holdout": ("2020 onward", "diamond", 1.0)}
    fig = go.Figure()
    for period, (label, _, opacity) in spans.items():
        part = [r for r in table if r["period"] == period]
        values = [r["difference"] * 100 for r in part]
        fig.add_trace(go.Bar(
            x=[names.get(r["regime"], r["regime"]) for r in part], y=values, name=label, opacity=opacity,
            marker=dict(color=[T.UP if v >= 0 else T.DOWN for v in values], line=dict(color=T.PANEL, width=2)),
            text=[f"{v:+.1f}" for v in values], textposition="outside", cliponaxis=False,
            textfont=dict(family=T.MONO, color=T.INK, size=11),
            customdata=[(r["sessions"], r["hansei"] * 100, r["holding"] * 100) for r in part],
            hovertemplate="%{x} · " + label + "<br>HANSEI %{customdata[1]:+.1f}% a year, holding "
                          "%{customdata[2]:+.1f}%<br>%{customdata[0]:,} sessions<extra></extra>"))
    fig.add_hline(y=0, line=dict(color=T.MUTED, width=1))
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
    fig.update_yaxes(ticksuffix="%")
    fig = _layout(fig, 360, unified=False)
    fig.update_xaxes(showspikes=False, type="category")
    return fig


def experiment_curves(curves: dict, period: str, same: bool) -> go.Figure:
    """One experiment's equity curves over one span: the variant, the live rule, and holding."""
    curve = (curves or {}).get(period)
    if not curve:
        return empty("No curve stored for this span.")
    fig = go.Figure()
    series = [("holding", "Just holding", T.HOLD, "solid")]
    series += [("variant", "The live rule", T.HANSEI, "solid")] if same else [
        ("baseline", "The live rule", T.HANSEI, "solid"), ("variant", "This variant", T.INK, "dot")]
    for key, name, colour, dash in series:
        fig.add_trace(go.Scatter(x=pd.to_datetime(curve["dates"]), y=curve[key], mode="lines", name=name,
                                 line=dict(color=colour, width=2, dash=dash),
                                 hovertemplate=name + " ₹%{y:,.0f}<extra></extra>"))
    fig.update_yaxes(tickprefix="₹", tickformat=",.0f")
    return _layout(fig, 300)


def news_events(news: pd.DataFrame, labels: dict) -> go.Figure:
    """How many material stories of each kind it has read, split by whether they were good or bad."""
    if news.empty:
        return empty("No material stories recorded yet.")
    tone = pd.cut(news["sentiment"], [-2, -0.15, 0.15, 2], labels=["bad", "neutral", "good"])
    table = pd.crosstab(news["event"], tone).reindex(columns=["bad", "neutral", "good"], fill_value=0)
    table = table.loc[table.sum(axis=1).sort_values().index]
    fig = go.Figure()
    for column, colour in (("bad", T.DOWN), ("neutral", T.FLAT), ("good", T.UP)):
        fig.add_trace(go.Bar(y=[labels.get(e, e) for e in table.index], x=table[column], orientation="h",
                             name=column.capitalize(), marker=dict(color=colour, line=dict(color=T.PANEL, width=2)),
                             hovertemplate="%{y}: %{x} " + column + " stories<extra></extra>"))
    fig.update_layout(barmode="stack", bargap=0.3)
    fig = _layout(fig, max(260, 34 * len(table) + 80), unified=False)
    fig.update_xaxes(showspikes=False); fig.update_yaxes(showgrid=False)
    return fig


def event_study(table: list[dict], horizon: int = 20, span: str = "all") -> go.Figure:
    """Each stock's return over the next sessions, minus the five-stock basket, after each kind of
    good or bad news. An interval that crosses zero is not evidence of anything."""
    rows = [r for r in table if r["span"] == span and f"h{horizon}" in r]
    if not rows:
        return empty("Not enough events of any kind in this span to say anything.")
    rows.sort(key=lambda r: (r["label"], r["tone"]))
    fig = go.Figure()
    fig.add_vline(x=0, line=dict(color=T.MUTED, width=1))
    for tone, colour, symbol in (("good", T.UP, "circle"), ("bad", T.DOWN, "diamond")):
        part = [r for r in rows if r["tone"] == tone]
        if not part:
            continue
        h = [r[f"h{horizon}"] for r in part]
        fig.add_trace(go.Scatter(
            x=[x["mean"] * 100 for x in h], y=[r["label"] for r in part], mode="markers",
            name=f"after {tone} news", marker=dict(symbol=symbol, size=12, color=colour, line=dict(color=T.BG, width=2),
                                                   opacity=[1.0 if x["reliable"] else 0.45 for x in h]),
            error_x=dict(type="data", symmetric=False, array=[(x["high"] - x["mean"]) * 100 for x in h],
                         arrayminus=[(x["mean"] - x["low"]) * 100 for x in h], color=T.MUTED, thickness=1.4, width=4),
            customdata=[(x["low"] * 100, x["high"] * 100, r["events"], r["weeks"]) for x, r in zip(h, part)],
            hovertemplate="%{y} · " + tone + " news<br>%{x:+.2f}% vs the basket (95% interval %{customdata[0]:+.2f} to "
                          "%{customdata[1]:+.2f})<br>%{customdata[2]} events over %{customdata[3]} weeks<extra></extra>"))
    fig.update_layout(scattermode="group", scattergap=0.5)
    fig.update_xaxes(ticksuffix="%", showspikes=False)
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, max(300, 44 * len({r["label"] for r in rows}) + 90), unified=False)


def evidence_meter(meter: dict, which: str = "selection") -> go.Figure:
    """The running evidence (an e-process) that HANSEI differs from an equally invested holder, on a log
    scale. Evidence above the dashed line (20 to 1) is a 5% result however often it has been looked at."""
    e = meter["e_selection"] if which == "selection" else meter["e_downside"]
    dates = pd.to_datetime(meter["dates"])
    fig = go.Figure()
    fig.add_hline(y=meter["threshold"], line=dict(color=T.TAN, width=1.5, dash="dash"),
                  annotation_text="20 to 1: a result", annotation_position="top left",
                  annotation_font=dict(color=T.TAN, size=11))
    fig.add_hline(y=1, line=dict(color=T.MUTED, width=1))
    fig.add_trace(go.Scatter(x=dates, y=e["down"], mode="lines", name="evidence HANSEI is worse",
                             line=dict(color=T.DOWN, width=2.2),
                             hovertemplate="worse: %{y:.2f} to 1<extra></extra>"))
    fig.add_trace(go.Scatter(x=dates, y=e["up"], mode="lines", name="evidence HANSEI is better",
                             line=dict(color=T.UP, width=2.2),
                             hovertemplate="better: %{y:.2f} to 1<extra></extra>"))
    fig.update_yaxes(type="log", range=[np.log10(0.5), np.log10(max(40.0, float(max(e["up"].max(), e["down"].max())) * 1.5))],
                     tickvals=[0.5, 1, 2, 5, 10, 20, 40], ticktext=["½", "1", "2", "5", "10", "20", "40"])
    return _layout(fig, 300)


def dsr_bars(rows: list[dict], span: str) -> go.Figure:
    """For each variant: the chance its Sharpe truly beats holding's, before and after counting the variants tried."""
    part = [r for r in rows if r["span"] == span]
    if not part:
        return empty("No experiments with a replay in this span yet.")
    fig = go.Figure()
    for key, name, colour in (("psr_vs_benchmark", "taken alone", T.MUTED), ("dsr", "after counting the tries", T.HANSEI)):
        fig.add_trace(go.Bar(y=[r["title"] for r in part], x=[r[key] * 100 for r in part], orientation="h", name=name,
                             marker=dict(color=colour, line=dict(color=T.PANEL, width=2)),
                             text=[f"{r[key]:.0%}" for r in part], textposition="outside", cliponaxis=False,
                             textfont=dict(family=T.MONO, color=T.INK, size=11),
                             hovertemplate="%{y}<br>" + name + ": %{x:.0f}% chance it truly beats holding<extra></extra>"))
    fig.add_vline(x=50, line=dict(color=T.MUTED, width=1, dash="dot"))
    fig.add_vline(x=95, line=dict(color=T.TAN, width=1.2, dash="dash"))
    fig.update_layout(barmode="group", bargap=0.35)
    fig.update_xaxes(range=[0, 112], ticksuffix="%", showspikes=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return _layout(fig, max(300, 56 * len(part) + 80), unified=False)


def reliability_diagram(study: dict, span: str) -> go.Figure:
    """What the blended view implied against how often the stock really beat cash. On the diagonal = honest."""
    bins = ((study.get("calibration") or {}).get("equal blend") or {}).get("reliability", {}).get(span) or []
    if not bins:
        return empty("Not enough judged predictions in this span.")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0.3, 0.8], y=[0.3, 0.8], mode="lines", name="perfectly reliable",
                             line=dict(color=T.MUTED, width=1, dash="dot"), hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=[b["predicted"] for b in bins], y=[b["observed"] for b in bins], mode="lines+markers", name="what happened",
        line=dict(color=T.HANSEI, width=2), marker=dict(size=[6 + 14 * b["n"] / max(x["n"] for x in bins) for b in bins],
                                                         color=T.HANSEI, line=dict(color=T.BG, width=2)),
        customdata=[b["n"] for b in bins],
        hovertemplate="implied %{x:.0%}, happened %{y:.0%}<br>%{customdata:,} predictions<extra></extra>"))
    fig.update_xaxes(range=[0.3, 0.8], tickformat=".0%", showspikes=False, title=dict(text="probability the view implied",
                     font=dict(color=T.MUTED, size=11)))
    fig.update_yaxes(range=[0.3, 0.8], tickformat=".0%", title=dict(text="how often the stock beat cash",
                     font=dict(color=T.MUTED, size=11)))
    return _layout(fig, 340, unified=False)


def learner_scoreboard(study: dict, metric: str) -> go.Figure:
    """Each way of learning trust, scored against plain equal trust, with 95% intervals. Right of zero = better."""
    rows = study.get("learners") or []
    if not rows:
        return empty("Phase A has not been run.")
    names = {"live": "The live learner", "hedge": "Plain Hedge", "sleeping": "Sleeping advisors", "adahedge": "AdaHedge",
             "delay": "Delay-aware", "shrunk": "Live, shrunk toward equal"}
    scale = 1000 if metric == "brier" else 100
    fig = go.Figure()
    fig.add_vline(x=0, line=dict(color=T.MUTED, width=1))
    for span, symbol, colour in (("all", "circle", T.HANSEI), ("tune", "diamond", T.HOLD), ("holdout", "square", T.TAN)):
        part = [r for r in rows if r[metric][span]["improvement"] is not None]
        fig.add_trace(go.Scatter(
            x=[r[metric][span]["improvement"] * scale for r in part], y=[names.get(r["kind"], r["kind"]) for r in part],
            mode="markers", name={"all": "all years", "tune": "2007–2019", "holdout": "2020 on"}[span],
            marker=dict(symbol=symbol, size=11, color=colour, line=dict(color=T.BG, width=2)),
            error_x=dict(type="data", symmetric=False,
                         array=[(r[metric][span]["high"] - r[metric][span]["improvement"]) * scale for r in part],
                         arrayminus=[(r[metric][span]["improvement"] - r[metric][span]["low"]) * scale for r in part],
                         color=T.MUTED, thickness=1.2, width=3),
            visible=True if span == "all" else "legendonly",
            hovertemplate="%{y}<br>%{x:+.2f} vs equal trust<extra></extra>"))
    fig.update_xaxes(showspikes=False, title=dict(text=("Brier improvement ×1000" if metric == "brier" else
                                                        "percentage points of return per 20-session period"
                                                        ) + " (right = better than equal trust)",
                                                  font=dict(color=T.MUTED, size=11)))
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, 330, unified=False)


def rebound_capture(study: dict) -> go.Figure:
    """For each fall: of the gain holding made from its own low, how much the live rule and the rebound rule made."""
    rows = [r for r in study.get("episodes", []) if r.get("capture_live") is not None]
    if not rows:
        return empty("Phase B has not been run.")
    fig = go.Figure()
    for key, name, colour in (("capture_live", "the live rule", T.HANSEI), ("capture_rebound", "with the rebound rule", T.TAN)):
        fig.add_trace(go.Bar(y=[r["title"] for r in rows], x=[r[key] * 100 for r in rows], orientation="h", name=name,
                             marker=dict(color=colour, line=dict(color=T.PANEL, width=2)),
                             text=[f"{r[key]:.0%}" for r in rows], textposition="outside", cliponaxis=False,
                             textfont=dict(family=T.MONO, color=T.INK, size=11),
                             hovertemplate="%{y}<br>" + name + ": %{x:.0f}% of holding's rebound<extra></extra>"))
    fig.add_vline(x=100, line=dict(color=T.MUTED, width=1, dash="dot"))
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.06)
    fig.update_xaxes(ticksuffix="%", range=[0, 118], showspikes=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return _layout(fig, max(320, 62 * len(rows) + 90), unified=False)


_WIDE = {"learned": ("The model that learned", T.HANSEI), "features": ("Plain average of the features", T.TAN),
         "momentum": ("Plain momentum", "#3FA873"), "universe": ("Every stock, equal-weighted", T.HOLD)}


def wide_book(state: dict) -> go.Figure:
    """The four wide-book sleeves as growth of 100 since the book began."""
    fig = go.Figure()
    for key, (name, colour) in _WIDE.items():
        hist = state.get("sleeves", {}).get(key, {}).get("history", [])
        if not hist:
            continue
        x = [state["started"]] + [h["date"] for h in hist]
        y = [100.0] + [h["equity"] / state["initial"] * 100 for h in hist]
        fig.add_trace(go.Scatter(x=x, y=y, name=name, mode="lines", line=dict(color=colour, width=2.4 if key == "learned" else 1.8),
                                 hovertemplate=name + ": %{y:.2f}<extra></extra>"))
    if not fig.data:
        return empty("The book has not seen a session yet.")
    return _layout(fig, 330)


def universe_ic(study: dict) -> go.Figure:
    """Running average of the weekly rank correlation (information coefficient) for the learned model and its baselines."""
    w = study.get("weekly", {})
    days = w.get("days", [])
    if not days:
        return empty("The universe study has not been run.")
    fig = go.Figure()
    for key, (name, colour) in (("ic_ridge", ("The model that learned", T.HANSEI)), ("ic_equal", ("Plain average of the features", T.TAN)),
                                ("ic_mom_12_1", ("Plain momentum", "#3FA873"))):
        s = pd.Series([np.nan if v is None else v for v in w.get(key, [])], index=pd.to_datetime(days))
        fig.add_trace(go.Scatter(x=s.index, y=s.expanding().mean(), name=name, mode="lines", line=dict(color=colour, width=2),
                                 hovertemplate=name + ": %{y:+.3f}<extra></extra>"))
    fig.add_hline(y=0, line=dict(color=T.MUTED, width=1, dash="dot"))
    return _layout(fig, 300)


def money_forest(report: dict | None, sets: dict[str, str], rules: dict[str, str]) -> go.Figure:
    """How much faster each rule grew than just holding, a year, in each market it was tried on fresh."""
    if not report:
        return empty("Run `python -m scaata.research fees run` to produce this test.")
    fig = go.Figure()
    style = {"live": (T.HANSEI, "circle"), "frugal": ("#3FA873", "square"), "steady": (T.TAN, "diamond")}
    for j, (rule, label) in enumerate(rules.items()):
        colour, symbol = style[rule]
        rows = [report["pooled"][rule]["holding"] if k == "pooled" else report["sets"][k]["rules"][rule]["holding"] for k in sets]
        fig.add_trace(go.Scatter(
            y=[i + (j - 1) * 0.22 for i in range(len(sets))], x=[r["gap"] * 100 for r in rows], name=label, mode="markers",
            marker=dict(color=colour, size=10, symbol=symbol),
            error_x=dict(type="data", symmetric=False, array=[(r["high"] - r["gap"]) * 100 for r in rows],
                         arrayminus=[(r["gap"] - r["low"]) * 100 for r in rows], color=colour, thickness=1.6, width=4),
            customdata=[[name, r["low"] * 100, r["high"] * 100] for name, r in zip(sets.values(), rows)],
            hovertemplate="%{customdata[0]}: %{x:+.1f}% a year (%{customdata[1]:+.1f} to %{customdata[2]:+.1f})<extra>"
                          + label + "</extra>"))
    fig.add_vline(x=0, line=dict(color=T.MUTED, width=1, dash="dot"))
    fig = _layout(fig, 80 * len(sets) + 70, unified=False)
    fig.update_xaxes(showspikes=False, tickangle=0, ticksuffix="%", nticks=7)
    fig.update_yaxes(tickvals=list(range(len(sets))), ticktext=list(sets.values()), showgrid=False,
                     range=[len(sets) - 0.4, -0.6], tickfont=dict(color=T.SOFT, family=T.FONT, size=12))
    return fig


def ideas_forest(report: dict | None, names: dict[str, str]) -> go.Figure:
    """Every idea's change in Sharpe against the live rule, with its 95% interval, in the years before and after 2020."""
    if not report:
        return empty("Run `python -m scaata.research ideas run` to produce this test.")
    keys = list(report["ideas"])
    fig = go.Figure()
    for span, label, colour, shift in (("choose", "2007-2019", T.TAN, -0.17), ("check", "2020 on", T.HANSEI, 0.17)):
        rows = [report["ideas"][k][span]["vs_live"] for k in keys]
        fig.add_trace(go.Scatter(
            y=[i + shift for i in range(len(keys))], x=[r["sharpe"] for r in rows], name=label, mode="markers",
            marker=dict(color=colour, size=9, symbol="circle" if span == "check" else "diamond"),
            error_x=dict(type="data", symmetric=False, array=[r["sharpe_high"] - r["sharpe"] for r in rows],
                         arrayminus=[r["sharpe"] - r["sharpe_low"] for r in rows], color=colour, thickness=1.6, width=4),
            customdata=[[names.get(k, k), r["sharpe_low"], r["sharpe_high"]] for k, r in zip(keys, rows)],
            hovertemplate="%{customdata[0]}: %{x:+.3f} (%{customdata[1]:+.3f} to %{customdata[2]:+.3f})<extra>"
                          + label + "</extra>"))
    fig.add_vline(x=0, line=dict(color=T.MUTED, width=1, dash="dot"))
    fig = _layout(fig, 40 * len(keys) + 60, unified=False)
    ticks = [-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3]
    fig.update_xaxes(showspikes=False, tickangle=0, tickvals=ticks, ticktext=["0" if v == 0 else f"{v:+.1f}" for v in ticks])
    fig.update_yaxes(tickvals=list(range(len(keys))), ticktext=[names.get(k, k) for k in keys], showgrid=False,
                     range=[len(keys) - 0.4, -0.6], tickfont=dict(color=T.SOFT, family=T.FONT, size=12))
    return fig


def rates_forest(study: dict) -> go.Figure:
    """Each stock's response to a 1-point rise in bond yields, with its 95% interval, for both yield measures."""
    fig = go.Figure()
    for measure, label, colour in (("india", "Indian 5-year yield (since 2021)", T.HANSEI), ("us", "US 10-year yield (since 2007)", T.TAN)):
        s = study.get("studies", {}).get(measure)
        if not s:
            continue
        rows = s["table"]
        fig.add_trace(go.Scatter(
            y=[r["name"] for r in rows], x=[r["beta"] * 100 for r in rows], name=label, mode="markers",
            marker=dict(color=colour, size=11, symbol=["circle" if r["reliable"] else "circle-open" for r in rows],
                        line=dict(color=colour, width=2)),
            error_x=dict(type="data", symmetric=False, array=[(r["high"] - r["beta"]) * 100 for r in rows],
                         arrayminus=[(r["beta"] - r["low"]) * 100 for r in rows], color=colour, thickness=1.6, width=5),
            hovertemplate="%{y}: %{x:+.1f}% per +1 point<extra>" + label + "</extra>"))
    fig.add_vline(x=0, line=dict(color=T.MUTED, width=1, dash="dot"))
    fig.update_xaxes(ticksuffix="%", showspikes=False)
    fig.update_yaxes(autorange="reversed", showgrid=True)
    return _layout(fig, 340, unified=False)


def generated_family(study: dict) -> go.Figure:
    """Each self-proposed candidate's Sharpe against the live rule on the tuning years."""
    rows = sorted(study.get("candidates", []), key=lambda r: r["sharpe_vs_baseline"])
    if not rows:
        return empty("No batch has been run.")
    fig = go.Figure(go.Bar(
        y=[r["id"] for r in rows], x=[r["sharpe_vs_baseline"] for r in rows], orientation="h",
        marker=dict(color=[T.UP if r["sharpe_vs_baseline"] > 0 else T.DOWN for r in rows], line=dict(color=T.PANEL, width=2)),
        text=[f"{r['sharpe_vs_baseline']:+.3f}" for r in rows], textposition="outside", cliponaxis=False,
        textfont=dict(family=T.MONO, color=T.INK, size=11),
        customdata=[[r["cagr_vs_baseline"] * 100, r["drawdown_vs_baseline"] * 100, r["extra_trades"] * 100] for r in rows],
        hovertemplate="%{y}<br>Sharpe %{x:+.3f} · return %{customdata[0]:+.2f}%/yr · worst fall %{customdata[1]:+.1f} pts · "
                      "trades %{customdata[2]:+.0f}%<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=T.MUTED, width=1, dash="dot"))
    fig.update_yaxes(showgrid=False)
    fig.update_xaxes(showspikes=False)
    return _layout(fig, max(300, 34 * len(rows) + 80), legend=False, unified=False)


_RACE_COLOURS = {"frozen": T.MUTED, "live": T.HANSEI, "rebound": T.TAN, "learn-0.02": "#3FA873", "share-0.05": "#B26BC9"}


def promotion_race(block: dict, mode: str = "value") -> go.Figure:
    """The promotion race. mode "value": growth of 100 for each entrant and holding. mode "meter": each challenger's
    e-process against the frozen baseline on a log scale, with the promotion line at 20."""
    if not block or len(block["days"]) < 3:
        return empty("The race has too few sessions to draw.")
    fig = go.Figure()
    days = block["days"]
    if mode == "value":
        fig.add_trace(go.Scatter(x=days, y=block["holding"], name="Just holding", mode="lines",
                                 line=dict(color=T.HOLD, width=1.6, dash="dot"), hovertemplate="holding %{y:.1f}<extra></extra>"))
        for e in block["entrants"]:
            fig.add_trace(go.Scatter(x=days, y=e["curve"], name=e["label"], mode="lines",
                                     line=dict(color=_RACE_COLOURS.get(e["id"], T.SOFT), width=2.2 if e["id"] in ("frozen", "live") else 1.6),
                                     hovertemplate=e["label"] + " %{y:.1f}<extra></extra>"))
        return _layout(fig, 340)
    for e in block["entrants"]:
        if e["role"] != "challenger":
            continue
        fig.add_trace(go.Scatter(x=days[1:], y=e["e_path_up"], name=e["label"], mode="lines",
                                 line=dict(color=_RACE_COLOURS.get(e["id"], T.SOFT), width=2),
                                 hovertemplate=e["label"] + ": evidence %{y:.2f}<extra></extra>"))
    fig.add_hline(y=20, line=dict(color=T.UP, width=1.2, dash="dash"), annotation_text="promote at 20",
                  annotation_font=dict(color=T.UP, size=11))
    fig.add_hline(y=1, line=dict(color=T.MUTED, width=1, dash="dot"))
    fig.update_yaxes(type="log", range=[np.log10(0.3), np.log10(40)])
    return _layout(fig, 300)


# ------------------------------------------------------- the three checks
def fall_split(split: dict | None) -> go.Figure:
    """Worst fall: holding, what holding cash alone buys, what is left, and HANSEI. Bars hang from zero;
    the two middle bars show how you get from one to the other."""
    if not split:
        return empty("Run `python -m scaata.research mix-control` to produce this check.")
    hold, cash, rest, own = (split[k] * 100 for k in ("holding", "cash", "advisors", "hansei"))
    bars = [("Just holding", 0.0, hold, T.HOLD, f"{hold:.1f}%"),
            ("Holding some cash", hold, cash, "#5F7C80", f"{cash:+.1f}"),
            ("The advisors", hold + cash, rest, T.UP if rest >= 0 else T.DOWN, f"{rest:+.1f}"),
            ("HANSEI", 0.0, own, T.HANSEI, f"{own:.1f}%")]
    fig = go.Figure()
    for name, base, height, colour, label in bars:
        fig.add_trace(go.Bar(x=[name], y=[height], base=[base], width=0.56, marker=dict(color=colour),
                             text=[label], textposition="outside", cliponaxis=False,
                             textfont=dict(family=T.MONO, color=T.INK, size=14),
                             hovertemplate=f"{name}: {label}<extra></extra>"))
    fig.add_hline(y=0, line=dict(color=T.MUTED, width=1))
    lowest = min(hold, own, hold + cash)
    fig.update_yaxes(ticksuffix="%", range=[lowest * 1.2, abs(lowest) * 0.08], title=dict(
        text="worst fall from a peak", font=dict(color=T.MUTED, size=11)))
    fig = _layout(fig, 360, legend=False, unified=False)
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(showspikes=False)
    return fig


def headroom_strip(row: dict | None) -> go.Figure:
    """What each way of trusting the advisors earned per 20 sessions, against the spread of random mixes.
    Each row's name sits above its dot rather than on the axis, so the chart stays readable on a phone."""
    if not row:
        return empty("Run `python -m scaata.research headroom` to produce this check.")
    points = [("Best mix, picked with hindsight", row["best_mix"], T.HOLD, "diamond"),
              ("What luck alone would find", row["equal"] + row["luck"], T.MUTED, "diamond-open"),
              (f"Best single advisor ({row['best_single_name']})", row["best_single"], T.TAN, "circle"),
              ("Equal trust, never changed", row["equal"], T.INK, "circle"),
              ("The live learner", row["live"], "#58C2DE", "circle"),
              ("One advisor picked at random", row["one_at_random"], "#5F7C80", "circle")]
    fig = go.Figure()
    fig.add_vrect(x0=row["band_low"] * 100, x1=row["band_high"] * 100, fillcolor="rgba(126,154,156,.16)",
                  line_width=0, annotation_text="random mixes", annotation_position="bottom left",
                  annotation_font=dict(color=T.MUTED, size=11))
    fig.add_vline(x=row["equal"] * 100, line=dict(color=T.MUTED, width=1, dash="dot"))
    for i, (name, value, colour, symbol) in enumerate(points):
        fig.add_trace(go.Scatter(x=[value * 100], y=[i], mode="markers+text", text=[f"{value * 100:+.2f}%"],
                                 textposition="middle right", textfont=dict(family=T.MONO, color=T.INK, size=12),
                                 marker=dict(size=15, color=colour, symbol=symbol, line=dict(color=colour, width=2)),
                                 cliponaxis=False, hovertemplate=name + ": %{x:+.3f}%<extra></extra>"))
        fig.add_annotation(xref="paper", x=0, y=i, yshift=19, text=name, showarrow=False, xanchor="left",
                           font=dict(color=T.SOFT, size=12, family=T.FONT), bgcolor="rgba(11,36,42,.85)")
    values = [p[1] * 100 for p in points] + [row["band_low"] * 100, row["band_high"] * 100]
    span = max(values) - min(values) or 0.1
    fig.update_xaxes(ticksuffix="%", showspikes=False, tickangle=0, nticks=6,
                     range=[min(values) - 0.08 * span, max(values) + 0.24 * span])
    fig.update_yaxes(range=[len(points) - 0.2, -0.65], showticklabels=False, showgrid=False)
    return _layout(fig, 400, legend=False, unified=False)


REPLAY_STATUS = {"exact": (0, "#1F6B78", "matches past prices exactly"),
                 "one_day_old": (1, T.TAN, "one day old: that day's price had not arrived"),
                 "differs": (2, T.DOWN, "does not match, cause unknown")}


def replay_heatmap(frame: pd.DataFrame) -> go.Figure:
    """Stock by session: did the views the agent wrote down come from past prices only?"""
    if frame.empty:
        return empty("Run `python -m scaata.research live-replay` to produce this check.")
    frame = frame.assign(code=frame["status"].map(lambda s: REPLAY_STATUS[s][0]),
                         words=frame["status"].map(lambda s: REPLAY_STATUS[s][2]))
    codes = frame.pivot(index="symbol", columns="session", values="code")
    extra = [[[frame.words[(frame.symbol == s) & (frame.session == d)].iloc[0],
               frame.gap[(frame.symbol == s) & (frame.session == d)].iloc[0]] for d in codes.columns]
             for s in codes.index]
    scale = []
    for i, (_, colour, _) in enumerate(REPLAY_STATUS.values()):
        scale += [[i / 3, colour], [(i + 1) / 3, colour]]
    fig = go.Figure(go.Heatmap(
        z=codes.values, x=[d.strftime("%d %b") for d in codes.columns], y=[short(s) for s in codes.index],
        zmin=-0.5, zmax=2.5, colorscale=scale, showscale=False, xgap=2, ygap=2, customdata=extra,
        hovertemplate="%{y} · %{x}<br>%{customdata[0]}<br>largest difference %{customdata[1]:.3f}<extra></extra>"))
    for _, colour, words in REPLAY_STATUS.values():          # a legend for the three colours
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=words.split(":")[0].split(",")[0],
                                 marker=dict(size=11, symbol="square", color=colour)))
    fig = _layout(fig, 290, unified=False)
    fig.update_xaxes(showspikes=False, type="category", nticks=12)
    fig.update_yaxes(showgrid=False, autorange="reversed")
    return fig
