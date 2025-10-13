import pandas as pd
import numpy as np
from dash import Dash, html, dcc, Input, Output, dash_table
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
import networkx as nx

# ===== Load Data =====
benign_path = "/home/kali/sdn_dataset/analysis/csv/benign_sample.csv"
malicious_path = "/home/kali/sdn_dataset/analysis/csv/malicious.csv"

def load_data(path, label):
    try:
        df = pd.read_csv(path, nrows=100000)
        df["label"] = label
        return df
    except Exception as e:
        print(f"Error loading {path}: {e}")
        return pd.DataFrame()

benign_df = load_data(benign_path, "Benign")
malicious_df = load_data(malicious_path, "Malicious")
df = pd.concat([benign_df, malicious_df], ignore_index=True)

# ===== Ensure required columns exist =====
for col in ["protocol", "packet_size", "src_ip", "dst_ip"]:
    if col not in df.columns:
        df[col] = np.random.randint(1, 100, size=len(df))  # dummy data

# ===== Safe timestamp handling =====
if "timestamp" not in df.columns:
    df["timestamp"] = pd.Timestamp("2025-01-01") + pd.to_timedelta(np.arange(len(df)), unit='s')
else:
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["timestamp"].fillna(pd.Timestamp("2025-01-01"), inplace=True)

# ===== AI Model =====
feature_cols = [col for col in df.columns if col != "label"]
X = df[feature_cols].copy()

# Encode non-numeric features
for col in X.select_dtypes(include=['object']).columns:
    X[col] = X[col].astype('category').cat.codes

# Convert timestamp to numeric
if 'timestamp' in X.columns:
    X['timestamp'] = X['timestamp'].astype(np.int64) // 10**9

y = df["label"]
model = RandomForestClassifier(n_estimators=100)
model.fit(X, y)
df["predicted"] = model.predict(X)
df["prob_malicious"] = model.predict_proba(X)[:,1]
df["alert"] = df['prob_malicious'].apply(lambda x: "⚠️ Suspicious" if x>0.5 else "✅ Safe")

# ===== Dash App =====
app = Dash(__name__, external_scripts=["https://cdn.tailwindcss.com"])
app.title = "AI SDN Packet Dashboard"

# ===== Layout =====
app.layout = html.Div(
    className="min-h-screen bg-gray-900 text-gray-100 p-6 flex flex-col items-center",
    children=[
        html.H1("AI SDN Packet Monitoring Dashboard", className="text-3xl font-bold mb-4 text-teal-400"),

        # ===== Filters =====
        html.Div(className="w-full max-w-6xl grid grid-cols-4 gap-4 mb-6", children=[
            html.Div(children=[
                html.Label("Protocol", className="text-gray-200"), 
                dcc.Dropdown(
                    id='protocol-filter',
                    options=[{"label": p, "value": p} for p in sorted(df['protocol'].unique())],
                    multi=True,
                    placeholder="Select Protocol(s)"
                )
            ]),
            html.Div(children=[
                html.Label("Source IP", className="text-gray-200"), 
                dcc.Dropdown(
                    id='srcip-filter',
                    options=[{"label": ip, "value": ip} for ip in sorted(df['src_ip'].unique())],
                    multi=True,
                    placeholder="Select Source IP(s)"
                )
            ]),
            html.Div(children=[
                html.Label("Destination IP", className="text-gray-200"), 
                dcc.Dropdown(
                    id='dstip-filter',
                    options=[{"label": ip, "value": ip} for ip in sorted(df['dst_ip'].unique())],
                    multi=True,
                    placeholder="Select Destination IP(s)"
                )
            ]),
            html.Div(children=[
                html.Label("Time Range", className="text-gray-200"),
                dcc.DatePickerRange(
                    id='time-range-filter',
                    min_date_allowed=df['timestamp'].min().date(),
                    max_date_allowed=df['timestamp'].max().date(),
                    start_date=df['timestamp'].min().date(),
                    end_date=df['timestamp'].max().date()
                )
            ])
        ]),

        # ===== Overview Cards =====
        html.Div(className="grid grid-cols-5 gap-4 mb-6", children=[
            html.Div(className="bg-gray-800 p-4 rounded-2xl", children=[
                html.H3("Total Packets"), html.P(f"{len(df)}")
            ]),
            html.Div(className="bg-gray-800 p-4 rounded-2xl", children=[
                html.H3("Benign vs Malicious"),
                html.P(f"Benign: {len(df[df['label']=='Benign'])}, Malicious: {len(df[df['label']=='Malicious'])}")
            ]),
            html.Div(className="bg-gray-800 p-4 rounded-2xl", children=[
                html.H3("Total Alerts"),
                html.P(f"{len(df[df['alert']=='⚠️ Suspicious'])}")
            ]),
            html.Div(className="bg-gray-800 p-4 rounded-2xl", children=[
                html.H3("Unique IPs"),
                html.P(f"{df['src_ip'].nunique()} sources / {df['dst_ip'].nunique()} destinations")
            ]),
            html.Div(className="bg-gray-800 p-4 rounded-2xl", children=[
                html.H3("Top Protocol"), html.P(f"{df['protocol'].mode()[0]}")
            ]),
        ]),

        # ===== Graphs =====
        html.Div(className="w-full max-w-6xl bg-gray-800 p-6 rounded-2xl shadow-lg mb-6", children=[
            dcc.Graph(id="protocol-histogram")
        ]),
        html.Div(className="w-full max-w-6xl bg-gray-800 p-6 rounded-2xl shadow-lg mb-6", children=[
            dcc.Graph(id="packet-size-boxplot")
        ]),
        html.Div(className="w-full max-w-6xl bg-gray-800 p-6 rounded-2xl shadow-lg mb-6", children=[
            dcc.Graph(id="malicious-prob-histogram")
        ]),
        html.Div(className="w-full max-w-6xl bg-gray-800 p-6 rounded-2xl shadow-lg mb-6", children=[
            dcc.Graph(id="time-series-packets")
        ]),
        html.Div(className="grid grid-cols-2 gap-4 mb-6 w-full max-w-6xl", children=[
            html.Div(className="bg-gray-800 p-6 rounded-2xl shadow-lg", children=[
                dcc.Graph(id="top-src")
            ]),
            html.Div(className="bg-gray-800 p-6 rounded-2xl shadow-lg", children=[
                dcc.Graph(id="top-dst")
            ]),
        ]),
        html.Div(className="w-full max-w-6xl bg-gray-800 p-6 rounded-2xl shadow-lg mb-6", children=[
            dcc.Graph(id="conf-matrix")
        ]),
        html.Div(className="w-full max-w-6xl bg-gray-800 p-6 rounded-2xl shadow-lg mb-6", children=[
            dcc.Graph(id="network-graph")
        ]),

        # ===== Alerts Table =====
        html.Div(className="w-full max-w-6xl bg-gray-800 p-6 rounded-2xl shadow-lg mb-6", children=[
            html.H2("Packet Alerts Table", className="text-xl font-bold mb-2 text-red-400"),
            dash_table.DataTable(
                id='alerts-table',
                columns=[
                    {"name": "Timestamp", "id": "timestamp"},
                    {"name": "Source IP", "id": "src_ip"},
                    {"name": "Destination IP", "id": "dst_ip"},
                    {"name": "Protocol", "id": "protocol"},
                    {"name": "Packet Size", "id": "packet_size"},
                    {"name": "Predicted Label", "id": "predicted"},
                    {"name": "Malicious Probability", "id": "prob_malicious"},
                    {"name": "Alert", "id": "alert"}
                ],
                data=[],
                style_table={'overflowX': 'auto', 'height':'400px', 'overflowY':'scroll'},
                style_cell={'textAlign':'center', 'padding':'5px'},
                style_header={'backgroundColor':'#1F2937','color':'white'},
                style_data={'backgroundColor':'#111827','color':'white'}
            )
        ]),

        html.Footer("Built with Dash + Tailwind", className="mt-6 text-gray-500 text-sm")
    ]
)

# ===== Callback with Filters =====
@app.callback(
    Output("protocol-histogram", "figure"),
    Output("packet-size-boxplot", "figure"),
    Output("malicious-prob-histogram", "figure"),
    Output("time-series-packets", "figure"),
    Output("top-src", "figure"),
    Output("top-dst", "figure"),
    Output("conf-matrix", "figure"),
    Output("network-graph", "figure"),
    Output("alerts-table", "data"),
    Input("protocol-filter", "value"),
    Input("srcip-filter", "value"),
    Input("dstip-filter", "value"),
    Input("time-range-filter", "start_date"),
    Input("time-range-filter", "end_date")
)
def update_filtered_plots(protocols, src_ips, dst_ips, start_date, end_date):
    filtered_df = df.copy()
    
    if protocols:
        filtered_df = filtered_df[filtered_df['protocol'].isin(protocols)]
    if src_ips:
        filtered_df = filtered_df[filtered_df['src_ip'].isin(src_ips)]
    if dst_ips:
        filtered_df = filtered_df[filtered_df['dst_ip'].isin(dst_ips)]
    
    filtered_df = filtered_df[(filtered_df['timestamp'] >= pd.to_datetime(start_date)) &
                              (filtered_df['timestamp'] <= pd.to_datetime(end_date))]
    
    # Figures
    fig1 = px.histogram(filtered_df, x="protocol", color="label", title="Protocol Distribution")
    fig2 = px.box(filtered_df, x="label", y="packet_size", color="label", title="Packet Size Distribution")
    fig3 = px.histogram(filtered_df, x="prob_malicious", nbins=50, title="Predicted Malicious Probability")
    ts = filtered_df.groupby([pd.Grouper(key='timestamp', freq='1T'), 'alert']).size().unstack(fill_value=0)
    fig4 = px.line(ts, title="Packets Over Time (Safe vs Suspicious)")
    top_src = filtered_df[filtered_df['alert']=='⚠️ Suspicious']['src_ip'].value_counts().nlargest(10)
    fig5 = px.bar(top_src, x=top_src.index, y=top_src.values, title="Top Suspicious Source IPs")
    top_dst = filtered_df[filtered_df['alert']=='⚠️ Suspicious']['dst_ip'].value_counts().nlargest(10)
    fig6 = px.bar(top_dst, x=top_dst.index, y=top_dst.values, title="Top Suspicious Destination IPs")
    cm = confusion_matrix(filtered_df['label'], filtered_df['predicted'], labels=["Benign","Malicious"])
    fig7 = px.imshow(cm, text_auto=True, labels=dict(x="Predicted", y="Actual"), 
                     x=["Benign","Malicious"], y=["Benign","Malicious"], title="Confusion Matrix")
    G = nx.from_pandas_edgelist(filtered_df[filtered_df['alert']=='⚠️ Suspicious'], 'src_ip', 'dst_ip', ['label'])
    edge_x, edge_y = [], []
    for edge in G.edges():
        edge_x += [edge[0], edge[1], None]
        edge_y += [edge[0], edge[1], None]
    fig8 = go.Figure()
    fig8.add_trace(go.Scatter(x=edge_x, y=edge_y, mode='lines', line=dict(color='red')))
    fig8.update_layout(title="Suspicious Network Graph", showlegend=False)
    table_data = filtered_df[['timestamp','src_ip','dst_ip','protocol','packet_size','predicted','prob_malicious','alert']]\
        .sort_values(by='prob_malicious', ascending=False).to_dict('records')
    
    return fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, table_data

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=8050)
