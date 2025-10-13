****# AI SDN Dashboard

## Overview

The **AI SDN Dashboard** is a comprehensive, interactive monitoring tool designed for Software-Defined Networks (SDN). It leverages **AI/ML models** to detect malicious network traffic, classify packets as safe or suspicious, and provide real-time insights into network behavior. This project was built in **Python** using **Dash**, **Plotly**, and **Scikit-Learn**.

It is ideal for network engineers, cybersecurity researchers, or students who want a hands-on experience in building **AI-driven SDN monitoring systems**.

---

## Features

### 1. AI-Powered Detection
- Uses a **Random Forest classifier** to predict packet labels (`Benign` or `Malicious`).
- Calculates **malicious probability** for each packet.
- Generates **alerts** based on model predictions (`✅ Safe` or `⚠️ Suspicious`).

### 2. Interactive Dashboard
- Built with **Dash** and styled with **Tailwind CSS**.
- Visualizations update dynamically based on filters.

### 3. Visualizations
- **Protocol Distribution**: Histogram of protocols across benign and malicious packets.
- **Packet Size Distribution**: Boxplot of packet sizes for safe vs suspicious packets.
- **Malicious Probability**: Histogram of model-predicted malicious probabilities.
- **Packets Over Time**: Time series showing safe vs suspicious packets.
- **Top Talkers**: Bar charts for the top suspicious source and destination IPs.
- **Confusion Matrix**: Performance of the AI model.
- **Suspicious Network Graph**: Shows connections between suspicious hosts.

### 4. Alerts Table
- Displays critical information per packet:
  - Timestamp
  - Source IP / Destination IP
  - Protocol
  - Packet size
  - Predicted label
  - Malicious probability
  - Alert status
- Table updates dynamically based on filters.

### 5. Filters
- Filter by **Protocol**, **Source IP**, **Destination IP**, and **Time Range**.
- All graphs and the alerts table update in real-time based on the selected filters.

---

## Installation

### 1. Clone the repository
```bash
git clone https://github.com/bhaveshbadhe/Ai-SDN-Dashboard.git
cd Ai-SDN-Dashboard
2. Create and activate a virtual environment (recommended)
bash
Copy code
python3 -m venv venv
source venv/bin/activate   # On Linux/macOS
venv\Scripts\activate      # On Windows
3. Install dependencies
bash
Copy code
pip install -r requirements.txt
Dependencies include: Dash, Plotly, pandas, scikit-learn, networkx, numpy

4. Run the Dashboard
bash
Copy code
python3 dashboard.py
The dashboard will run on http://0.0.0.0:8050/ (accessible locally).

Open a browser and navigate to http://127.0.0.1:8050 to interact with the dashboard.

Dataset
The dashboard works with CSV network packet captures.

Required fields:

timestamp (datetime)

src_ip / dst_ip (IP addresses)

protocol (protocol name or number)

packet_size (in bytes)

You can replace the sample dataset in analysis/csv/ with your own .csv files.

AI Model
Algorithm: Random Forest Classifier

Features: All columns except label

Outputs:

predicted: model prediction (Benign / Malicious)

prob_malicious: predicted probability of being malicious

alert: ✅ Safe or ⚠️ Suspicious based on probability threshold (0.5)

Non-numeric features are automatically encoded, timestamps are converted to numeric for model training.

Project Structure
bash
Copy code
Ai-SDN-Dashboard/
├─ dashboard.py         # Main dashboard script
├─ analysis/
│   └─ csv/
│       ├─ benign_sample.csv
│       └─ malicious.csv
├─ requirements.txt
└─ README.md
Future Improvements
Real-time packet streaming from SDN controllers.

Integration with Mininet or other SDN simulators for live monitoring.

Deploy on cloud servers for network-wide monitoring.

Add user authentication for secure access.

Include advanced ML models for improved threat detection.

License
This project is open-source.

Author
Bhavesh Badhe

Final Year IT Student | Manipal University Jaipur

GitHub: https://github.com/bhaveshbadhe

LinkedIn: https://www.linkedin.com/in/bhavesh-badhe/****
