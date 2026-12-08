"""Train the Random Forest packet classifier and save it for the dashboard.

Usage:
    python train_rf_model.py [--data-dir Analysis/CSV] [--model models/rf_model.joblib]
"""

import argparse

import sdn_pipeline as sp


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", help="folder with the benign and malicious CSVs (default: Analysis/CSV or $SDN_DATA_DIR)")
    parser.add_argument("--model", default=str(sp.DEFAULT_MODEL_PATH), help="where to save the trained model")
    parser.add_argument("--nrows", type=int, help="read at most this many rows from each CSV")
    parser.add_argument("--trees", type=int, default=100, help="number of trees in the forest")
    args = parser.parse_args()

    data_dir = sp.resolve_data_dir(args.data_dir)
    print(f"[*] Loading CSVs from {data_dir} ...")
    df = sp.load_dataset(data_dir, nrows=args.nrows)
    print(f"[+] {len(df):,} packets: " + ", ".join(f"{k} {v:,}" for k, v in df["label"].value_counts().items()))

    for warning in sp.data_quality_warnings(df):
        print(f"[!] {warning}")

    print("[*] Training Random Forest (last 30% of each capture held out) ...")
    bundle = sp.train_model(df, n_estimators=args.trees)
    m = bundle["metrics"]

    (tn, fp), (fn, tp) = m["confusion_matrix"]
    print(f"\nHeld-out evaluation on {m['n_test']:,} packets (trained on {m['n_train']:,}):")
    print(f"  accuracy  {m['accuracy']:.3f}")
    print(f"  precision {m['precision']:.3f}")
    print(f"  recall    {m['recall']:.3f}")
    print(f"  F1        {m['f1']:.3f}")
    print("\n                 predicted Benign  predicted Malicious")
    print(f"  actual Benign    {tn:>14,}  {fp:>18,}")
    print(f"  actual Malicious {fn:>14,}  {tp:>18,}")
    print("\nFeature importance:")
    for name, value in sorted(m["feature_importance"].items(), key=lambda kv: -kv[1]):
        print(f"  {name:<14} {value:.3f}")

    path = sp.save_bundle(bundle, args.model)
    print(f"\n[+] Model saved to {path}")


if __name__ == "__main__":
    main()
