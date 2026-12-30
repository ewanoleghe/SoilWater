# SoilHydraPredict

**Machine-learning prediction of saturated hydraulic conductivity (Ksat) with calibrated prediction intervals, soil hydraulic characterization, and screening-level contaminant-transport analysis.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)

---

## What it does

SoilHydraPredict is an integrated scientific software platform that:

- Predicts **saturated hydraulic conductivity (Ksat)** from six soil properties (sand, silt, clay, bulk density, organic matter, pH) using an **equal-weight Random Forest–XGBoost–LightGBM ensemble**.
- Provides **split-conformal prediction intervals** with empirical coverage assessment.
- Characterizes **soil-water retention** and **unsaturated hydraulic conductivity** using the van Genuchten–Mualem formulation.
- Runs **screening-level 1D contaminant-transport scenarios** (dissolved ADR, simplified particle attachment, NAPL phase categories).
- Records **model versions, SHA-256 dataset/model fingerprints, and machine-readable manifests** for reproducibility.

The web interface (Streamlit) and programmatic API (FastAPI) share the same scientific core. Docker deployment is supported.

---

## Screenshots and figures

### Interactive application

![SoilHydraPredict interactive interface](docs/images/screenshot_app.png)

*The Streamlit interface — single-sample prediction, Ksat class badge, K(h) curve, and 3D texture surface.*

### Software architecture

![SoilHydraPredict software architecture](docs/images/fig1_architecture.png)

*Three-layer architecture: core scientific package + Streamlit UI + FastAPI service, with model registry and reproducibility manifest.*

### Soil hydraulic characterization

![Illustrative soil-water retention and hydraulic conductivity curves](docs/images/fig2_hydraulic_curves.png)

*van Genuchten water-retention curve (left) and Mualem–van Genuchten hydraulic-conductivity curve (right), with illustrative parameters θr = 0.02, θs = 0.45, α = 0.02 cm⁻¹, n = 1.5, Ksat = 1.0 cm h⁻¹.*

### Model evaluation

![Observed versus predicted Ksat on the outer held-out partition](docs/images/fig5_parity.png)

*Observed versus predicted Ksat on the outer held-out partition (n = 1,746, R² = 0.415, RMSE = 22.67 cm h⁻¹). Log₁₀ scale; dashed line is the 1:1 reference.*

### Prediction-interval calibration

![Prediction-interval calibration and interval width](docs/images/fig6_calibration.png)

*Empirical versus nominal coverage (left) and mean interval width (right), shown separately for the outer held-out partition and the 5-fold out-of-fold evaluation.*

### Model interpretation

![Feature importance and partial dependence](docs/images/fig4_model_interpretation.png)

*Native tree importance, permutation importance (ΔRMSE), and partial-dependence plots for the three texture predictors (sand, silt, clay).*

### Contaminant transport

![Illustrative dissolved-solute transport scenario](docs/images/fig3_transport_scenario.png)

*Illustrative screening-level 1D advection–dispersion–reaction scenario (breakthrough curve and concentration profile). Not experimentally validated.*

---

## Setup (VS Code / WSL)

```bash
git clone https://github.com/ewanoleghe/SoilWater.git
cd SoilWater

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
<<<<<<< HEAD
python train_demo.py
streamlit run app/streamlit_app.py

:::writing{variant="standard" id="62419"}
## License

SoilHydraPredict is released under the MIT License. See the [LICENSE](LICENSE) file for details.
:::
=======
pip install -r requirements-api.txt      # optional — API only

# Train the model (uses SoilKsatDB-derived data/my_soil_data.csv)
python train_data.py --cv 5 --label soilksatdb-6feat-imputed-cv5-clean

# Launch the Streamlit interface
streamlit run app/streamlit_app.py
>>>>>>> b0c49e2 (Add images to README (architecture, figures, screenshot) and fix setup instructions)
