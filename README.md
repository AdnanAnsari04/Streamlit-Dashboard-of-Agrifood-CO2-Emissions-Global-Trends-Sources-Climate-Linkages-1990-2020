# 🌍 Agrofood CO₂ EDA Dashboard

An interactive Streamlit dashboard for exploring global agrifood CO₂ emissions (1990–2020) across 224 countries, featuring 10 EDA sections with interactive Plotly charts.

---

## Requirements

- Python 3.8+

---

## Setup

**1. Install dependencies**

```bash
pip install streamlit pandas numpy plotly seaborn matplotlib scikit-learn
```

**2. Place your dataset**

Put `Agrofood_co2_emission.csv` in the same folder as `eda_dashboard.py`.  
The file is uploaded via the sidebar once the app is running — no hardcoded path needed.

---

## Run the dashboard

```bash
streamlit run eda_dashboard.py
```

Then open your browser at **http://localhost:8501**

---

## How to use it

1. **Upload the CSV** using the file uploader in the left sidebar.
2. **Navigate** between sections using the sidebar radio buttons.
3. **Interact** with charts — hover, zoom, filter, and adjust sliders/dropdowns on each page.

---

## Dashboard sections

| Section | Description |
|---|---|
| 📊 Dataset Overview | Data preview, statistics, and missing value report |
| 📈 All EDA Visualizations | All 10 charts in a single 2×5 grid with global filters |
| 6A · Long-Term Trends | Normalized emission, temperature & urban population trends |
| 6B · Emission vs Temperature | Interactive bubble scatter by country |
| 6C · Global Relationship | OLS trendline — emissions vs temperature over time |
| 6D · Correlation Heatmap | Pearson r matrix across key features |
| 6E · Temperature Box Plots | Temperature distribution by year and continent |
| 6F · 3D Scatter | Rotatable 3D chart — year × temperature × CO₂ |
| 6G · Top 15 Countries | Horizontal bar chart of highest-emitting countries |
| 6H · Per-Capita KDE | Kernel density of per-capita emissions by continent |
| 6I · Continental Dual-Axis | Bar + line chart comparing total and per-capita emissions |
| 6J · Scatter Matrix | Pairplot of emission sources vs temperature |

---

## Notes

- The **"All EDA Visualizations"** page has a global filter bar (continents, year range, aggregation, top-N) that updates all 10 charts simultaneously.
- Individual section pages have their own independent controls for deeper exploration.
- Countries not matched to a continent are labelled `"Other"` and excluded from continent-level charts.
