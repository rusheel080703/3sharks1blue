# Product Requirements Document (PRD): Project 3sharks1blue

---

## 1. Executive Summary

**Project 3sharks1blue** is an end-to-end, high-performance ML pipeline and decision support system. It bypasses off-the-shelf generative APIs to implement a custom **Spatio-Temporal Graph Neural Network (GNN)**. By synthesizing 40 years of sea surface height (SSH) simulations with real-time chemical and biological data, 3sharks1blue predicts "Ecological Dead Zones" (hypoxia and acidification events) with high spatial resolution to protect marine ecosystems and commercial fisheries.

---

## 2. Problem Statement

Oceanic environments are dynamic fluids where changes in one area (e.g., a heat spike in the Gulf) inevitably flow into others. Standard ML models treat data points as independent, failing to capture the **fluid-dynamic connectivity** of the ocean. Furthermore, existing monitoring systems lack the infrastructure to scale from historical "cold" data to "hot" real-time sensor streams.

---

## 3. Target Audience

| Persona                     | Key Need                                                                                       |
| :-------------------------- | :--------------------------------------------------------------------------------------------- |
| **Environmental Engineer**  | A "sturdy," scalable pipeline that can handle massive NetCDF datasets without crashing.        |
| **Marine Biologist**        | Precise correlation between physical current shifts and biological larvae migration/mortality. |
| **Commercial Fishery Lead** | 72-hour "Hazard Maps" to redirect fleets away from low-oxygen/high-acid zones.                 |

---

## 4. Functional Requirements

### 4.1 Data Engineering & Infrastructure (Cloud Track)

- **Multi-Modal Ingestion:** Build a pipeline capable of ingesting:
    - **NetCDF (Argo/SSH):** High-volume multidimensional arrays.
    - **CSV/API (CCE Mooring):** Real-time telemetry streams.
- **Sturdy Pipeline (AWS):** Use **AWS EventBridge + Lambda** for scheduled stream ingestion and **AWS Glue** for schema mapping to ensure the system handles "growing ecosystem needs" as required by the sponsor.
- **Spatial Interpolation:** Implement a custom **Kriging or IDW (Inverse Distance Weighting)** algorithm to fill gaps in sparse Argo float data.

### 4.2 Machine Learning (ML/AI & Impulse Track)

- **Custom GNN Architecture:** Develop a Graph Neural Network where:
    - **Nodes ($V$):** Physical locations of Argo floats, gliders, and moorings.
    - **Edges ($E$):** Dynamic weights calculated using Geostrophic Current equations derived from the **40-year SSH dataset**.
- **Impulse MLE Integration:** Utilize the **Impulse MLE Agent** to:
    - Automate hyperparameter tuning for the GNN layers.
    - Perform automated feature selection to determine which salinity/temp depths are most predictive of biological larvae health (CalCOFI).
- **Evaluation:** The model must be judged on its ability to minimize Mean Squared Error (MSE) for dissolved oxygen levels 72 hours into the future.

### 4.3 Command Dashboard (The Demo)

- **4D Visualization:** A WebGL-powered map showing historical SSH animations with an overlay of predicted "Risk Heatmaps."
- **Real-time Alerts:** A dashboard component that "lights up" when the **CCE Mooring** data triggers an inference request that exceeds the hypoxia threshold.
- **Model Lineage:** A technical view showing the Impulse MLE Agent’s iterative improvements to the custom model.

---

## 5. Technical Specifications

### 5.1 The Stack

- **Data Lake:** Amazon S3 (Raw/Cleaned partitions).
- **Compute:** AWS SageMaker (Model Training) & AWS Lambda (ETL).
- **ML Framework:** PyTorch / PyTorch Geometric (for the GNN).
- **Sponsor Tool:** Impulse MLE Agent for model optimization.
- **Database:** GCP BigQuery (for historical SSH lookup).

### 5.2 Core Formula for Feature Engineering

To link the datasets, the system will derive current velocity from Sea Surface Height ($\eta$):
$$u = -\frac{g}{f} \frac{\partial \eta}{\partial y}, \quad v = \frac{g}{f} \frac{\partial \eta}{\partial x}$$
_These velocities serve as the "edges" in the ML Graph, dictating how information flows between nodes._

---

## 6. Project Roadmap & Success Metrics

### 6.1 Success Metrics

1.  **Engineering Quality:** Zero data loss in the Lambda-to-S3 pipeline.
2.  **Model Performance:** Achieving an $R^2 > 0.85$ on the CalCOFI biological validation set.
3.  **Demo Impact:** A seamless "Live Trigger" demo where a manual change in simulated mooring data immediately updates the predicted hazard map.

### 6.2 Development Milestones

- **Phase 1 (Ingestion):** Set up the S3 data lake and AWS Glue crawlers for the NetCDF files.
- **Phase 2 (ML Development):** Define the GNN class in PyTorch and initialize training with Impulse.
- **Phase 3 (Cloud Integration):** Connect the SageMaker inference endpoint to the live dashboard.
- **Phase 4 (Final Polish):** Optimize the 4D visualization for "cool and creative" judge interaction.
