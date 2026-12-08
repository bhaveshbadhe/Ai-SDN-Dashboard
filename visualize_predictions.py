"""Quick look at the captures: summary statistics and a protocol breakdown chart.

Usage:
    python visualize_predictions.py [--data-dir Analysis/CSV] [--out protocols.html]
"""

import argparse

import plotly.express as px

import sdn_pipeline as sp


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", help="folder with the benign and malicious CSVs")
    parser.add_argument("--out", help="save the chart to this HTML file instead of opening a browser")
    args = parser.parse_args()

    df = sp.load_dataset(args.data_dir)

    print("=== First 5 rows ===")
    print(df[["timestamp", "src_ip", "dst_ip", "protocol", "packet_size", "label"]].head())

    print("\n=== Summary ===")
    print(f"Total packets: {len(df):,}")
    print(df.groupby("label").agg(packets=("protocol", "size"), mean_size=("packet_size", "mean"),
                                  median_rate_pps=("pkts_last_1s", "median")).round(1))
    for warning in sp.data_quality_warnings(df):
        print(f"[!] {warning}")

    counts = df.groupby(["label", "protocol"]).size().reset_index(name="packets")
    print("\n=== Packets by protocol ===")
    print(counts.to_string(index=False))

    fig = px.bar(counts, x="protocol", y="packets", color="label", barmode="group", log_y=True,
                 title="Packets by protocol and capture label (log scale)")
    if args.out:
        fig.write_html(args.out)
        print(f"\n[+] Chart saved to {args.out}")
    else:
        fig.show()


if __name__ == "__main__":
    main()
