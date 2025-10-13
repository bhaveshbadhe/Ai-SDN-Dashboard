import pandas as pd
import plotly.express as px

# CSV file paths
benign_csv = "analysis/csv/benign_sample.csv"
malicious_csv = "analysis/csv/malicious.csv"

# Load CSVs
df_benign = pd.read_csv(benign_csv)
df_malicious = pd.read_csv(malicious_csv)

# Combine datasets
df = pd.concat([df_benign, df_malicious], ignore_index=True)

# Display first 5 rows
print("=== First 5 rows ===")
print(df.head())

# Summary statistics
total_packets = len(df)
total_columns = df.shape[1]

print("\n=== Summary Statistics ===")
print(f"Total Packets: {total_packets}")
print(f"Total Columns: {total_columns}")

# Pick the first column to show counts
first_col = df.columns[0]
counts_df = df[first_col].value_counts().reset_index()
counts_df.columns = [first_col, "count"]

print(f"\n=== Counts of '{first_col}' ===")
print(counts_df)

# Plot pie chart
fig = px.pie(
    counts_df,
    names=first_col,
    values="count",
    title=f"Distribution of '{first_col}'",
    color_discrete_sequence=px.colors.qualitative.Set2
)
fig.show()
