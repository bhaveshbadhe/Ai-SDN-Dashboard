"""AI SDN Packet Monitoring Dashboard.

Usage:
    python dashboard.py [--data-dir Analysis/CSV] [--model models/rf_model.joblib]
                        [--retrain] [--host 127.0.0.1] [--port 8050] [--debug]

Loads the saved model from train_rf_model.py, or trains one on start-up if
none is found, and serves the dashboard at http://127.0.0.1:8050.
"""

from __future__ import annotations

import argparse

import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, Input, Output, dash_table, dcc, html

import sdn_pipeline as sp

SUSPICIOUS = "⚠️ Suspicious"
TABLE_ROWS = 500  # rows sent to the alerts table; the full set can be 300k+
GRAPH_EDGES = 40  # busiest suspicious connections drawn in the network graph
COLORS = {"Benign": "#2dd4bf", "Malicious": "#f87171", "✅ Safe": "#2dd4bf", SUSPICIOUS: "#f87171"}

CARD = "bg-gray-800 p-4 rounded-2xl"
PANEL = "w-full max-w-6xl bg-gray-800 p-6 rounded-2xl shadow-lg mb-6"


# ----------------------------------------------------------------------------
# Data + model
# ----------------------------------------------------------------------------
def prepare(data_dir=None, model_path=sp.DEFAULT_MODEL_PATH, retrain=False, nrows=None):
    """Load packets, then load or train the model and score every packet."""
    df = sp.load_dataset(data_dir, nrows=nrows)
    bundle = None if retrain else sp.load_bundle(model_path)
    if bundle is None:
        print("[*] No compatible saved model; training one now ...")
        bundle = sp.train_model(df)
        print(f"[+] Saved model to {sp.save_bundle(bundle, model_path)}")
    scored = sp.predict(bundle, df)
    scored["t"] = (scored["timestamp"] - scored["timestamp"].min()).dt.total_seconds()
    return scored, bundle, sp.data_quality_warnings(df)


def filter_frame(df, protocols=None, src_ips=None, dst_ips=None, t_range=None, split="all"):
    mask = pd.Series(True, index=df.index)
    if protocols:
        mask &= df["protocol"].isin(protocols)
    if src_ips:
        mask &= df["src_ip"].isin(src_ips)
    if dst_ips:
        mask &= df["dst_ip"].isin(dst_ips)
    if t_range:
        mask &= df["t"].between(t_range[0], t_range[1])
    if split == "test":
        mask &= df["split"] == "test"
    return df[mask]


# ----------------------------------------------------------------------------
# Figures (aggregated in pandas so the browser never receives raw rows)
# ----------------------------------------------------------------------------
def _style(fig, title):
    fig.update_layout(
        title=title, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig


def _empty(title):
    fig = _style(go.Figure(), title)
    fig.add_annotation(text="No packets match the filters", showarrow=False, font=dict(size=14))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def fig_protocols(d):
    counts = d.groupby(["protocol", "label"]).size().reset_index(name="packets")
    fig = px.bar(counts, x="protocol", y="packets", color="label", barmode="group",
                 color_discrete_map=COLORS, log_y=True)
    return _style(fig, "Protocol Distribution (log scale)")


def fig_packet_sizes(d):
    fig = go.Figure()
    for alert, g in d.groupby("alert"):
        q1, med, q3 = g["packet_size"].quantile([0.25, 0.5, 0.75])
        iqr = q3 - q1
        lo = g["packet_size"][g["packet_size"] >= q1 - 1.5 * iqr].min()
        hi = g["packet_size"][g["packet_size"] <= q3 + 1.5 * iqr].max()
        fig.add_trace(go.Box(name=alert, x=[alert], q1=[q1], median=[med], q3=[q3], lowerfence=[lo], upperfence=[hi],
                             marker_color=COLORS.get(alert)))
    fig.update_yaxes(title="bytes")
    return _style(fig, "Packet Size: Safe vs Suspicious")


def fig_probabilities(d):
    counts, edges = np.histogram(d["prob_malicious"], bins=50, range=(0, 1))
    fig = go.Figure(go.Bar(x=(edges[:-1] + edges[1:]) / 2, y=counts, width=0.02, marker_color="#a78bfa"))
    fig.add_vline(x=sp.ALERT_THRESHOLD, line_dash="dash", line_color="#fbbf24",
                  annotation_text="alert threshold")
    fig.update_xaxes(title="predicted probability of malicious")
    fig.update_yaxes(title="packets", type="log")
    return _style(fig, "Predicted Malicious Probability")


def _bin_freq(span_seconds):
    for seconds, freq in ((60, "100ms"), (600, "1s"), (3600, "10s"), (86400, "1min")):
        if span_seconds <= seconds:
            return freq
    return "1h"


def fig_timeline(d):
    span = (d["timestamp"].max() - d["timestamp"].min()).total_seconds()
    freq = _bin_freq(span)
    ts = d.groupby([pd.Grouper(key="timestamp", freq=freq), "alert"]).size().reset_index(name="packets")
    ts = ts[ts["packets"] > 0]
    fig = px.scatter(ts, x="timestamp", y="packets", color="alert", color_discrete_map=COLORS, log_y=True)
    fig.update_traces(mode="markers", marker=dict(size=5))
    return _style(fig, f"Packets per {freq} (Safe vs Suspicious)")


def fig_top(d, column, title):
    top = d.loc[d["alert"] == SUSPICIOUS, column].value_counts().nlargest(10)
    if top.empty:
        return _empty(title)
    fig = go.Figure(go.Bar(x=top.index, y=top.values, marker_color=COLORS[SUSPICIOUS]))
    fig.update_xaxes(type="category")
    return _style(fig, title)


def fig_confusion(d):
    test = d[d["split"] == "test"]
    title = f"Confusion Matrix (held-out packets, n={len(test):,})"
    if test.empty:
        return _empty(title)
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(test["label"], test["predicted"], labels=list(sp.LABELS))
    fig = px.imshow(cm, text_auto=",", x=list(sp.LABELS), y=list(sp.LABELS),
                    labels=dict(x="Predicted", y="Actual", color="packets"), color_continuous_scale="Teal")
    return _style(fig, title)


def fig_network(d):
    title = f"Suspicious Network Graph (top {GRAPH_EDGES} connections)"
    edges = (d[d["alert"] == SUSPICIOUS].groupby(["src_ip", "dst_ip"]).size()
             .nlargest(GRAPH_EDGES).reset_index(name="packets"))
    if edges.empty:
        return _empty(title)
    G = nx.from_pandas_edgelist(edges, "src_ip", "dst_ip", ["packets"], create_using=nx.DiGraph)
    pos = nx.spring_layout(G, seed=42)

    fig = go.Figure()
    max_packets = edges["packets"].max()
    for u, v, attrs in G.edges(data=True):
        (x0, y0), (x1, y1) = pos[u], pos[v]
        fig.add_trace(go.Scatter(
            x=[x0, x1], y=[y0, y1], mode="lines", hoverinfo="text",
            text=f"{u} → {v}: {attrs['packets']:,} packets",
            line=dict(color=COLORS[SUSPICIOUS], width=1 + 5 * attrs["packets"] / max_packets),
        ))
    nodes = list(G.nodes())
    degree = dict(G.degree())
    fig.add_trace(go.Scatter(
        x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers+text",
        text=nodes, textposition="top center", hoverinfo="text",
        marker=dict(size=[12 + 4 * degree[n] for n in nodes], color="#fbbf24", line=dict(width=1, color="#111827")),
    ))
    fig.update_layout(showlegend=False)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _style(fig, title)


def build_outputs(d, bundle):
    """Return every figure, the KPI cards and the alerts table for a filtered frame."""
    titles = ["Protocol Distribution", "Packet Size: Safe vs Suspicious", "Predicted Malicious Probability",
              "Packets over time", "Top Suspicious Source IPs", "Top Suspicious Destination IPs"]
    if d.empty:
        figs = [_empty(t) for t in titles] + [fig_confusion(d), fig_network(d)]
    else:
        figs = [
            fig_protocols(d), fig_packet_sizes(d), fig_probabilities(d), fig_timeline(d),
            fig_top(d, "src_ip", titles[4]), fig_top(d, "dst_ip", titles[5]),
            fig_confusion(d), fig_network(d),
        ]
    table = (d.nlargest(TABLE_ROWS, "prob_malicious")
             [["timestamp", "src_ip", "dst_ip", "protocol", "packet_size", "label", "predicted",
               "prob_malicious", "alert"]]
             .assign(timestamp=lambda x: x["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S.%f"),
                     prob_malicious=lambda x: x["prob_malicious"].round(3))
             .to_dict("records"))
    return figs, kpi_cards(d, bundle), table


def kpi_cards(d, bundle):
    m = bundle["metrics"]
    counts = d["label"].value_counts()
    top_protocol = d["protocol"].mode().iat[0] if len(d) else "—"

    def card(title, value, sub=None):
        children = [html.H3(title, className="text-gray-400 text-sm"),
                    html.P(value, className="text-2xl font-semibold")]
        if sub:
            children.append(html.P(sub, className="text-gray-400 text-xs"))
        return html.Div(className=CARD, children=children)

    return [
        card("Total Packets", f"{len(d):,}"),
        card("Benign / Malicious", f"{counts.get('Benign', 0):,} / {counts.get('Malicious', 0):,}", "by capture label"),
        card("Alerts", f"{(d['alert'] == SUSPICIOUS).sum():,}", f"probability > {sp.ALERT_THRESHOLD}"),
        card("Unique IPs", f"{d['src_ip'].nunique():,} / {d['dst_ip'].nunique():,}", "sources / destinations"),
        card("Top Protocol", top_protocol),
        card("Model Accuracy", f"{m['accuracy']:.1%}", f"F1 {m['f1']:.2f} on {m['n_test']:,} held-out packets"),
    ]


# ----------------------------------------------------------------------------
# App
# ----------------------------------------------------------------------------
def _options(series):
    return [{"label": v, "value": v} for v in sorted(series.unique())]


def create_app(df, bundle, warnings=()):
    t_max = float(np.ceil(df["t"].max())) if len(df) else 1.0
    start = df["timestamp"].min()
    marks = {float(s): {"label": (start + pd.Timedelta(seconds=float(s))).strftime("%H:%M:%S"),
                        "style": {"color": "#9ca3af"}}
             for s in np.linspace(0, t_max, 6).round()}

    app = Dash(__name__, external_scripts=["https://cdn.tailwindcss.com"])
    app.title = "AI SDN Packet Dashboard"

    def graph(graph_id):
        return html.Div(className=PANEL, children=[dcc.Graph(id=graph_id)])

    app.layout = html.Div(
        className="min-h-screen bg-gray-900 text-gray-100 p-6 flex flex-col items-center",
        children=[
            html.H1("AI SDN Packet Monitoring Dashboard", className="text-3xl font-bold mb-4 text-teal-400"),
            *[html.Div(f"⚠️ Data quality: {w}", className="w-full max-w-6xl bg-yellow-900 text-yellow-100 "
                       "p-4 rounded-2xl mb-4 text-sm") for w in warnings],

            html.Div(className="w-full max-w-6xl grid grid-cols-4 gap-4 mb-4", children=[
                html.Div([html.Label("Protocol", className="text-gray-200"),
                          dcc.Dropdown(id="protocol-filter", className="text-gray-900", options=_options(df["protocol"]), multi=True,
                                       placeholder="All protocols")]),
                html.Div([html.Label("Source IP", className="text-gray-200"),
                          dcc.Dropdown(id="srcip-filter", className="text-gray-900", options=_options(df["src_ip"]), multi=True,
                                       placeholder="All sources")]),
                html.Div([html.Label("Destination IP", className="text-gray-200"),
                          dcc.Dropdown(id="dstip-filter", className="text-gray-900", options=_options(df["dst_ip"]), multi=True,
                                       placeholder="All destinations")]),
                html.Div([html.Label("Packets", className="text-gray-200"),
                          dcc.RadioItems(id="split-filter", className="text-gray-200",
                                         options=[{"label": " All", "value": "all"},
                                                  {"label": " Held-out only", "value": "test"}],
                                         value="all", inline=True, inputStyle={"margin-left": "12px"},
                                         labelStyle={"color": "#e5e7eb"})]),
            ]),
            html.Div(className="w-full max-w-6xl mb-6", children=[
                html.Label("Time range", className="text-gray-200"),
                dcc.RangeSlider(id="time-filter", min=0, max=t_max, value=[0, t_max], marks=marks,
                                allow_direct_input=False),
            ]),

            html.Div(id="kpi-cards", className="w-full max-w-6xl grid grid-cols-3 lg:grid-cols-6 gap-4 mb-6"),

            graph("protocol-histogram"),
            graph("packet-size-boxplot"),
            graph("malicious-prob-histogram"),
            graph("time-series-packets"),
            html.Div(className="grid grid-cols-2 gap-4 mb-6 w-full max-w-6xl", children=[
                html.Div(className="bg-gray-800 p-6 rounded-2xl shadow-lg", children=[dcc.Graph(id="top-src")]),
                html.Div(className="bg-gray-800 p-6 rounded-2xl shadow-lg", children=[dcc.Graph(id="top-dst")]),
            ]),
            graph("conf-matrix"),
            graph("network-graph"),

            html.Div(className=PANEL, children=[
                html.H2(f"Packet Alerts Table (top {TABLE_ROWS} by probability)",
                        className="text-xl font-bold mb-2 text-red-400"),
                dash_table.DataTable(
                    id="alerts-table",
                    columns=[{"name": n, "id": i} for n, i in [
                        ("Timestamp", "timestamp"), ("Source IP", "src_ip"), ("Destination IP", "dst_ip"),
                        ("Protocol", "protocol"), ("Packet Size", "packet_size"), ("Capture Label", "label"),
                        ("Predicted Label", "predicted"), ("Malicious Probability", "prob_malicious"),
                        ("Alert", "alert")]],
                    data=[], page_size=25, sort_action="native",
                    style_table={"overflowX": "auto"},
                    style_cell={"textAlign": "center", "padding": "5px"},
                    style_header={"backgroundColor": "#1F2937", "color": "white"},
                    style_data={"backgroundColor": "#111827", "color": "white"},
                ),
            ]),
            html.Footer("Built with Dash + Tailwind", className="mt-6 text-gray-500 text-sm"),
        ],
    )

    @app.callback(
        Output("protocol-histogram", "figure"),
        Output("packet-size-boxplot", "figure"),
        Output("malicious-prob-histogram", "figure"),
        Output("time-series-packets", "figure"),
        Output("top-src", "figure"),
        Output("top-dst", "figure"),
        Output("conf-matrix", "figure"),
        Output("network-graph", "figure"),
        Output("kpi-cards", "children"),
        Output("alerts-table", "data"),
        Input("protocol-filter", "value"),
        Input("srcip-filter", "value"),
        Input("dstip-filter", "value"),
        Input("time-filter", "value"),
        Input("split-filter", "value"),
    )
    def update(protocols, src_ips, dst_ips, t_range, split):
        d = filter_frame(df, protocols, src_ips, dst_ips, t_range, split)
        figs, cards, table = build_outputs(d, bundle)
        return (*figs, cards, table)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", help="folder with the benign and malicious CSVs (default: Analysis/CSV or $SDN_DATA_DIR)")
    parser.add_argument("--model", default=str(sp.DEFAULT_MODEL_PATH), help="saved model to load or create")
    parser.add_argument("--retrain", action="store_true", help="train a fresh model even if one is saved")
    parser.add_argument("--nrows", type=int, help="read at most this many rows from each CSV")
    parser.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to allow other machines to connect")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--debug", action="store_true", help="enable Dash debug mode (local use only)")
    args = parser.parse_args()

    df, bundle, warnings = prepare(args.data_dir, args.model, args.retrain, args.nrows)
    for w in warnings:
        print(f"[!] {w}")
    app = create_app(df, bundle, warnings)
    app.run(debug=args.debug, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
