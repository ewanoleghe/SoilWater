# SoilHydraPredict

ML-based prediction of soil hydraulic properties (Ksat, retention curves)
with calibrated prediction intervals and dynamic 2D/3D visualization.

## Setup (VS Code / WSL)

```bash
cd ~/projects/SoilWater
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train_demo.py
streamlit run app/streamlit_app.py

:::writing{variant="standard" id="62419"}
## License

SoilHydraPredict is released under the MIT License. See the [LICENSE](LICENSE) file for details.
:::
