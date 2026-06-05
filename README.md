# CRIS_SLAM_PredictiveMaintenance_DashBoard

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688.svg)](https://fastapi.tiangolo.com/)
[![Next.js](https://img.shields.io/badge/Next.js-14-black.svg)](https://nextjs.org/)
[![TimescaleDB](https://img.shields.io/badge/TimescaleDB-PostgreSQL-FDB515.svg)](https://www.timescale.com/)

A full-stack industrial condition monitoring system built to ingest, process, and visualize massive amounts of locomotive telemetry. This platform processes over **1.3 million telemetry records** across 172 high-frequency sensors to predict equipment failures and provide LLM-driven Root Cause Analysis (RCA) for fleet engineers.

## Project Overview

Modern locomotives generate vast amounts of operational data, but translating that raw telemetry into actionable maintenance insights is a significant engineering challenge. This project simulates a complete, end-to-end predictive maintenance pipeline for a railway fleet. 

### Key Capabilities
* **High-Performance ETL:** Extracts and cleans raw sensor data from legacy SSMS systems, handling timestamp misalignment, sensor noise, and irregular polling frequencies.
* **Predictive Risk Modeling:** Transforms discrete fault events (7,500+ records) into continuous "Look-Ahead" time-windows to train models on pre-fault conditions.
* **"Performance-First" UI:** A Next.js frontend featuring interactive map tracking, live anomaly feeds, and dynamic health scores, designed with modern, minimalist aesthetics.

---

##  System Architecture

The platform follows a decoupled, highly scalable architecture optimized for time-series data handling.

```text
SSMS (SQL Server) [Raw Telemetry & Faults]
    │
    ▼
[ Python ETL Layer ]
    ├── data_ingestion.py      → PyODBC extraction & chunking
    ├── data_cleaning.py       → Resampling, denoising, interpolation
    ├── feature_engineering.py → Rolling stats & derivative features
    └── fault_labeling.py      → Time-window merging for ML targets
    │
    ▼
[ PostgreSQL / TimescaleDB ] ← Optimized Time-Series Storage
    │
    ▼
[ FastAPI Backend ]
    ├── /api/fleet             → Live loco geospatial status
    ├── /api/health-score      → Aggregated subsystem health
    ├── /api/predictions       → Impending fault probabilities
    ├── /api/anomalies         → Real-time anomaly feed
    └── /api/rca/{fault_id}    → LLM-generated Root Cause Analysis
    │
    ▼
[ Next.js Frontend ] 
    ├── Fleet Map (MapLibre)
    ├── Health Score Dashboard
    ├── Fault Prediction Panel
    └── RCA Chat Interface
