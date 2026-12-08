# AI SDN Dashboard

## Overview

The **AI SDN Dashboard** is an interactive monitoring tool for Software-Defined Networks (SDN). It uses a **Random Forest** model to classify packets as benign or malicious, scores how likely each packet is to be malicious, and shows the results as charts, a network graph and an alerts table. It is built in **Python** with **Dash**, **Plotly** and **scikit-learn**.

It is aimed at network engineers, security researchers and students who want hands-on experience building an AI-driven SDN monitoring system.

![Dashboard](Screenshots/Dashboard-updated.png)

---

## Features

### 1. AI-powered detection
- A **Random Forest classifier** labels each packet `Benign` or `Malicious` and gives a **malicious probability**.
- Packets above the 0.5 threshold raise an **alert** (`⚠️ Suspicious`, otherwise `✅ Safe`).
- The model is scored on **held-out traffic**: the last 30% of each capture, in time order, is never used for training.

### 2. Interactive dashboard
- Built with **Dash** and styled with **Tailwind CSS**.
- Every chart, the summary cards and the alerts table follow the filters.
- A **data-quality banner** warns when the labelled captures look unreliable (see [Data quality](#data-quality)).

### 3. Visualizations
- **Protocol distribution** for benign and malicious packets.
- **Packet size** box plots for safe and suspicious packets.
- **Malicious probability** histogram with the alert threshold marked.
- **Packets over time**, safe versus suspicious.
- **Top talkers**: the busiest suspicious source and destination IPs.
- **Confusion matrix** on held-out packets only.
- **Suspicious network graph** of the busiest suspicious connections.

### 4. Alerts table
The 500 packets with the highest malicious probability, with timestamp, source and destination IP, protocol, packet size, capture label, predicted label, probability and alert. Columns are sortable.

### 5. Filters
Filter by **protocol**, **source IP**, **destination IP** and **time range**, or show **held-out packets only**.

---

## Installation

### 1. Clone the repository
```bash
git clone https://github.com/bhaveshbadhe/Ai-SDN-Dashboard.git
cd Ai-SDN-Dashboard
```

### 2. Create and activate a virtual environment (recommended)
```bash
python3 -m venv venv
source venv/bin/activate   # Linux/macOS
venv\Scripts\activate      # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Train the model (optional)
```bash
python3 train_rf_model.py
```
This prints held-out accuracy, precision, recall, F1, the confusion matrix and feature importance, then saves the model to `models/rf_model.joblib`. If you skip this step, the dashboard trains a model on its first start.

### 5. Run the dashboard
```bash
python3 dashboard.py
```
Open http://127.0.0.1:8050 in your browser.

Useful options:

| Option | Purpose |
|---|---|
| `--data-dir PATH` | Folder with your CSVs (also settable with the `SDN_DATA_DIR` environment variable) |
| `--retrain` | Train a fresh model instead of loading the saved one |
| `--nrows N` | Read at most N rows from each CSV, for a quick look at big captures |
| `--host 0.0.0.0` | Let other machines on your network open the dashboard |
| `--debug` | Dash debug mode with hot reload (keep this local) |

`python3 visualize_predictions.py` prints a summary of the captures and charts packets by protocol (`--out chart.html` saves the chart instead of opening it).

---

## Dataset

The dashboard reads two CSV exports from Wireshark/tshark in `Analysis/CSV/`:

| File | Contents |
|---|---|
| `benign_sample.csv` (or `benign.csv`) | Normal traffic |
| `malicious_sample.csv` (or `malicious.csv`) | Attack traffic (here, a TCP SYN flood) |

Expected columns (the export headers are mapped automatically):

| CSV column | Meaning |
|---|---|
| `Timestamp` | Packet time (required) |
| `Src`, `Dst` | Source and destination address (required) |
| `Proto` | Protocol name (required) |
| `Length` | Packet size in bytes (required) |
| `SrcPort`, `DstPort` | Ports, blank for non-TCP/UDP packets |
| `Epoch`, `Info` | Optional, not used by the model |

To use your own captures, put CSVs with these columns in a folder and pass it with `--data-dir`.

The capture scripts are in the companion repository [SDN-Dataset-Phase1](https://github.com/bhaveshbadhe/SDN-Dataset-Phase1).

---

## AI model

- **Algorithm:** Random Forest (100 trees, balanced class weights).
- **Features:**
  - `protocol_code`: the protocol, encoded.
  - `packet_size`: bytes.
  - `service_port`: the lower of the two ports, for example 80 for HTTP in either direction.
  - `iat`: seconds since the previous packet from the same source, capped at 1.
  - `pkts_last_1s`: packets from the same source in the preceding second.
- **Left out on purpose:** timestamps, IP addresses and raw ports. In the lab captures, benign and attack traffic were recorded at different times between the same hosts. A flood's source port also rises by one with every packet. All of these fields identify *which capture* a packet came from rather than *how it behaves*. Including them let earlier versions reach about 100% on random splits while failing on new traffic.
- **Evaluation:** the last 30% of each capture, by time, is held out. The dashboard's confusion matrix and accuracy card use only those packets.

---

## Data quality

The training script and the dashboard check the data before trusting it. With the sample data in this repository they report:

> 97% of 'Benign' packets (97,482 of 100,000) arrive at more than 1,000 packets/s from one source, starting 2025-09-05 10:04:16.

The last 1.4 seconds of `benign_sample.csv` contain 49,746 identical 54-byte SYN packets from `192.168.1.113` to port 80, plus the replies, exactly like the attack capture. The attack was most likely still running while the benign traffic was recorded. As a result, most "benign" training rows are really attack traffic, and the held-out score (82.8% accuracy, F1 0.85) measures agreement with these labels rather than true detection performance.

To fix it, recapture benign traffic with the attack stopped, or trim `benign_sample.csv` to packets before 10:04:16.

---

## Project structure

```
Ai-SDN-Dashboard/
├─ dashboard.py              # Dash app
├─ train_rf_model.py         # Train, evaluate and save the model
├─ visualize_predictions.py  # Quick summary and protocol chart of the captures
├─ sdn_pipeline.py           # Shared loading, features, data checks and model code
├─ Analysis/
│   └─ CSV/
│       ├─ benign_sample.csv
│       └─ malicious_sample.csv
├─ models/                   # Saved model (created by training, not committed)
├─ tests/                    # pytest suite
├─ Screenshots/
├─ requirements.txt
└─ requirements-dev.txt      # Adds pytest
```

Run the tests with:
```bash
pip install -r requirements-dev.txt
python3 -m pytest
```

---

## Future improvements
- Recapture clean benign traffic, and add more attack types (ARP spoofing, port scans, UDP floods).
- Real-time packet streaming from SDN controllers.
- Integration with Mininet or other SDN simulators for live monitoring.
- Flow-level features (per-connection counts, SYN/ACK ratios) once TCP flags are exported.
- Deployment on cloud servers for network-wide monitoring.
- User authentication for secure access.

## License
This project is open-source.

## Author
**Bhavesh Badhe**
Final Year IT Student | Manipal University Jaipur

GitHub: https://github.com/bhaveshbadhe
LinkedIn: https://www.linkedin.com/in/bhavesh-badhe/
