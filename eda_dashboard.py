"""
Agrofood CO₂ Emissions — EDA Dashboard (Streamlit) — Enhanced
Covers EDA sections 1A–1J and NEW Advanced Visualizations 2A–2E.
Run: streamlit run eda_dashboard_enhanced.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff
from plotly.subplots import make_subplots
from sklearn.preprocessing import MinMaxScaler
from scipy import stats

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Agrofood CO₂ EDA Dashboard",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@300;400;500;600&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

    .main-title  { font-size:2.2rem; font-weight:800; color:#1F4E79; margin-bottom:0; }
    .sub-title   { font-size:1rem; color:#555; margin-bottom:1.2rem; }

    .section-header {
        font-size:1.3rem; font-weight:700; color:#2E75B6;
        text-align:center; border-bottom:3px solid #2E75B6;
        padding-bottom:.4rem; margin-top:1.2rem; margin-bottom:.5rem;
    }
    .adv-header {
        font-size:1.3rem; font-weight:700; color:#7c3aed;
        text-align:center; border-bottom:3px solid #7c3aed;
        padding-bottom:.4rem; margin-top:1.2rem; margin-bottom:.5rem;
    }
    .insight-box {
        background:#EFF6E9; border-left:5px solid #375623;
        border-radius:6px; padding:.85rem 1.1rem; margin-top:.7rem;
        font-size:.9rem; color:#333;
    }
    .insight-box b { color:#375623; }
    .metric-card {
        background:#F0F6FF; border-radius:8px; padding:.7rem 1rem;
        text-align:center; border:1px solid #C5D9F1;
    }
    .metric-card .val { font-size:1.4rem; font-weight:700; color:#1F4E79; }
    .metric-card .lbl { font-size:.75rem; color:#666; }

    div[data-testid="stSidebar"] { background:#F0F6FF; }
    .block-container { padding-top:1rem !important; padding-bottom:.5rem !important; }

    .metric-strip  { display:flex; gap:.9rem; margin-bottom:1rem; flex-wrap:wrap; }
    .metric-pill   {
        background:#f8faff; border:1px solid #dce8ff; border-radius:10px;
        padding:.6rem 1rem; flex:1; min-width:100px; text-align:center;
    }
    .metric-pill .m-icon { font-size:1.4rem; line-height:1.2; margin-bottom:.1rem; }
    .metric-pill .m-val  { font-size:1.15rem; font-weight:600; color:#112240; }
    .metric-pill .m-lbl  { font-size:.68rem; color:#7896b2; text-transform:uppercase; letter-spacing:.6px; }

    .chart-label     { font-size:.67rem; font-weight:700; letter-spacing:1.2px; text-transform:uppercase; color:#2E75B6; margin-bottom:.1rem; }
    .adv-chart-label { font-size:.67rem; font-weight:700; letter-spacing:1.2px; text-transform:uppercase; color:#7c3aed; margin-bottom:.1rem; }
    .chart-title { font-family:'DM Serif Display',serif; font-size:.96rem; color:#112240; margin-bottom:.05rem; line-height:1.25; }
    .chart-desc  { font-size:.7rem; color:#8fa8c4; margin-bottom:.3rem; font-weight:300; }

    .insight-pill {
        background:#f0faf5; border-left:3px solid #10b981;
        border-radius:0 6px 6px 0; padding:.35rem .65rem;
        font-size:.69rem; color:#1a5c3e; margin-top:.35rem; line-height:1.4;
    }
    .insight-pill b { color:#10b981; }
    .adv-insight-pill {
        background:#f5f0ff; border-left:3px solid #7c3aed;
        border-radius:0 6px 6px 0; padding:.35rem .65rem;
        font-size:.69rem; color:#4c1d95; margin-top:.35rem; line-height:1.4;
    }
    .adv-insight-pill b { color:#7c3aed; }

    .filter-tag {
        font-size:.66rem; color:#2E75B6; background:#e8f0fb; border-radius:4px;
        padding:.12rem .45rem; display:inline-block; margin-bottom:.25rem;
    }
    .grid-divider { display:flex; align-items:center; gap:.8rem; margin:.2rem 0 .8rem; }
    .grid-divider span { font-family:'DM Serif Display',serif; font-size:1.05rem; color:#112240; white-space:nowrap; }
    .grid-divider hr   { flex:1; border:none; border-top:1px solid #dce8ff; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# CONTINENT MAPPING
# ─────────────────────────────────────────────────────────────────────────────
continent_mapping = {
    'Africa': ['Algeria','Angola','Benin','Botswana','Burkina Faso','Burundi','Cabo Verde',
               'Cameroon','Central African Republic','Chad','Comoros','Congo',"Côte d'Ivoire",
               'Djibouti','Egypt','Equatorial Guinea','Eritrea','Eswatini','Ethiopia','Gabon',
               'Gambia','Ghana','Guinea','Guinea-Bissau','Kenya','Lesotho','Liberia','Libya',
               'Madagascar','Malawi','Mali','Mauritania','Mauritius','Morocco','Mozambique',
               'Namibia','Niger','Nigeria','Rwanda','São Tomé and Príncipe','Senegal',
               'Seychelles','Sierra Leone','Somalia','South Africa','South Sudan','Sudan',
               'Tanzania','Togo','Tunisia','Uganda','Zambia','Zimbabwe'],
    'Asia': ['Afghanistan','Armenia','Azerbaijan','Bahrain','Bangladesh','Bhutan','Brunei',
             'Cambodia','China','Cyprus','Georgia','India','Indonesia','Iran','Iraq',
             'Israel','Japan','Jordan','Kazakhstan','Kuwait','Kyrgyzstan','Laos','Lebanon',
             'Malaysia','Maldives','Mongolia','Myanmar','Nepal','North Korea','Oman',
             'Pakistan','Palestine','Philippines','Qatar','Russia','Saudi Arabia','Singapore',
             'South Korea','Sri Lanka','Syria','Taiwan','Tajikistan','Thailand','Timor-Leste',
             'Turkey','Turkmenistan','United Arab Emirates','Uzbekistan','Vietnam','Yemen'],
    'Europe': ['Albania','Andorra','Austria','Belarus','Belgium','Bosnia and Herzegovina',
               'Bulgaria','Croatia','Czech Republic','Denmark','Estonia','Finland','France',
               'Germany','Greece','Hungary','Iceland','Ireland','Italy','Latvia',
               'Liechtenstein','Lithuania','Luxembourg','Malta','Moldova','Monaco',
               'Montenegro','Netherlands','North Macedonia','Norway','Poland','Portugal',
               'Romania','San Marino','Serbia','Slovakia','Slovenia','Spain','Sweden',
               'Switzerland','Ukraine','United Kingdom','Vatican City'],
    'North America': ['Antigua and Barbuda','Bahamas','Barbados','Belize','Canada','Costa Rica',
                      'Cuba','Dominica','Dominican Republic','El Salvador','Grenada','Guatemala',
                      'Haiti','Honduras','Jamaica','Mexico','Nicaragua','Panama',
                      'Saint Kitts and Nevis','Saint Lucia','Saint Vincent and the Grenadines',
                      'Trinidad and Tobago','United States'],
    'South America': ['Argentina','Bolivia','Brazil','Chile','Colombia','Ecuador','Guyana',
                      'Paraguay','Peru','Suriname','Uruguay','Venezuela'],
    'Oceania': ['Australia','Fiji','Kiribati','Marshall Islands','Micronesia','Nauru',
                'New Zealand','Palau','Papua New Guinea','Samoa','Solomon Islands','Tonga',
                'Tuvalu','Vanuatu'],
}
country_to_continent = {c: cont for cont, countries in continent_mapping.items() for c in countries}

CHOROPLETH_MAP = {
    "China, mainland": "China", "USSR": "Russia",
    "United States of America": "United States",
    "Democratic Republic of the Congo": "Congo, Dem. Rep.",
    "Bolivia (Plurinational State of)": "Bolivia",
    "Venezuela (Bolivarian Republic of)": "Venezuela",
    "Iran (Islamic Republic of)": "Iran",
    "Republic of Korea": "South Korea",
    "Democratic People's Republic of Korea": "North Korea",
    "United Republic of Tanzania": "Tanzania",
}

CONT_COLORS = px.colors.qualitative.Set2
TEMPLATE    = "plotly_white"
CHART_H     = 320

# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING & PROCESSING
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading & processing data…")
def load_and_prepare(uploaded_file):
    df = pd.read_csv(uploaded_file)
    df.columns = df.columns.str.strip()
    df["Area"] = df["Area"].str.strip()
    df = df.drop_duplicates()

    num_cols = [c for c in df.select_dtypes(include=np.number).columns if c != "Year"]
    df[num_cols] = df.groupby("Area")[num_cols].transform(lambda x: x.fillna(x.median()))
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    df["continent"] = df["Area"].map(country_to_continent).fillna("Other")
    df["Area"] = df["Area"].replace({"China, mainland": "China", "USSR": "Russia"})
    df = df.sort_values(["Area", "Year"])

    df["pop_tot"] = df["Total Population - Male"] + df["Total Population - Female"]
    df["emission_per_capita"] = (df["total_emission"] / df["pop_tot"]).replace([np.inf, -np.inf], np.nan)
    df["emission_per_capita"] = df["emission_per_capita"].fillna(df["emission_per_capita"].median())
    df["urban_ratio"] = (df["Urban population"] / (df["Urban population"] + df["Rural population"])).replace([np.inf,-np.inf], np.nan)
    df["urban_ratio"] = df["urban_ratio"].fillna(df["urban_ratio"].median())

    grp = df.groupby("Area")
    df["emission_change"]     = grp["total_emission"].diff().fillna(0)
    df["temp_change"]         = grp["Average Temperature °C"].diff().fillna(0)
    df["emission_pct_change"] = grp["total_emission"].pct_change().fillna(0) * 100
    df["emission_3yr_avg"]    = grp["total_emission"].transform(lambda x: x.rolling(3, min_periods=1).mean())

    def _zscore(x):
        std = x.std()
        return (x - x.mean()) / std if std > 0 else pd.Series(0, index=x.index)
    df["emission_zscore"] = df.groupby(["continent","Year"])["total_emission"].transform(_zscore)
    p75 = df["emission_per_capita"].quantile(0.75)
    df["high_emitter_flag"] = (df["emission_per_capita"] > p75).astype(int)

    # Build long_df for Sankey
    _exclude = {
        "Year","pop_tot","total_emission","emission_per_capita",
        "urban_ratio","emission_change","temp_change",
        "emission_pct_change","emission_3yr_avg","emission_zscore",
        "high_emitter_flag","Total Population - Male",
        "Total Population - Female","Urban population","Rural population",
        "Average Temperature °C",
    }
    id_cols = ["Area","Year","continent","Average Temperature °C","pop_tot",
               "emission_per_capita","urban_ratio","total_emission"]

    df = df.loc[:, ~df.columns.duplicated()]
    id_cols_exist = [c for c in dict.fromkeys(id_cols) if c in df.columns]
    em_cols_exist = [
        c for c in df.select_dtypes(include=np.number).columns
        if c not in _exclude and c not in id_cols_exist
    ]
    em_cols_exist = [c for c in em_cols_exist if c not in id_cols_exist]

    subset = df[id_cols_exist + em_cols_exist].copy()
    subset = subset.loc[:, ~subset.columns.duplicated()]

    long_df = subset.melt(
        id_vars=id_cols_exist,
        value_vars=em_cols_exist,
        var_name="emission_source",
        value_name="emission_value",
    )

    return df, long_df

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🌍 Agrofood CO₂ EDA")
    st.markdown("---")
    uploaded = st.file_uploader("Upload Agrofood CSV Dataset", type=["csv"])
    st.markdown("---")
    st.markdown("### 📋 Navigate")

    sections = [
        "📊 Dataset Overview",
        "📈 All EDA Visualizations",
        "1A · Long-Term Trends",
        "1B · Emission vs Temperature (Bubble)",
        "1C · Global Relationship (OLS)",
        "1D · Correlation Heatmap",
        "1E · Temperature Box Plots",
        "1F · 3D Scatter",
        "1G · Top 15 Countries",
        "1H · Per-Capita KDE",
        "1I · Continental Dual-Axis",
        "1J · Scatter Matrix (Pairplot)",
        "📈 All Advanced Visualizations",
        "2A · Choropleth Map",
        "2B · Animated Choropleth",
        "2C · Animated Bubble Chart",
        "2D · Sankey Diagram",
        "2E · Uncertainty (95% CI)",
    ]

    selected = st.radio("Jump to section", sections, label_visibility="collapsed")
    st.markdown("---")
    st.markdown("**SDG 13** · Climate Action")
    st.markdown("Dataset: FAO / IPCC · 1990–2020")

# ─────────────────────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<p class="main-title">🌍 Agrofood CO₂ Emissions — EDA Dashboard</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Exploratory Data Analysis · 224 Countries · 1990–2020 · SDG 13: Climate Action</p>', unsafe_allow_html=True)

if uploaded is None:
    st.info("👈 Please upload the Agrofood CO₂ CSV dataset using the sidebar to begin.")
    st.markdown("""
    **Expected columns include:**
    `Area`, `Year`, `total_emission`, `Average Temperature °C`,
    `Urban population`, `Rural population`,
    `Total Population - Male`, `Total Population - Female`,
    and emission-source columns.
    """)
    st.stop()

df, long_df = load_and_prepare(uploaded)
df_clean = df.copy()

# ─────────────────────────────────────────────────────────────────────────────
# SHARED HELPERS  (used on individual pages)
# ─────────────────────────────────────────────────────────────────────────────
def _card_header(code, title, desc, adv=False):
    lbl_cls = "adv-chart-label" if adv else "chart-label"
    st.markdown(f"""
    <div style="text-align:center;margin-bottom:.35rem;">
      <span style="display:inline-block;background:{'#7c3aed' if adv else '#2E75B6'};color:#fff;
        font-size:.62rem;font-weight:700;letter-spacing:1.1px;text-transform:uppercase;
        padding:.18rem .55rem;border-radius:4px;margin-bottom:.3rem;">{code}</span>
      <div class="chart-title" style="text-align:center;">{title}</div>
      <div class="chart-desc"  style="text-align:center;">{desc}</div>
    </div>
    """, unsafe_allow_html=True)

def _insight(text, adv=False):
    cls = "adv-insight-pill" if adv else "insight-pill"
    st.markdown(f'<div class="{cls}">{text}</div>', unsafe_allow_html=True)

def _filter_tag(text):
    st.markdown(f'<div class="filter-tag">🔧 {text}</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# 0 · DATASET OVERVIEW
# ─────────────────────────────────────────────────────────────────────────────
if selected == "📊 Dataset Overview":
    st.markdown('<div class="section-header">📊 Dataset Overview</div>', unsafe_allow_html=True)

    col1, col2, col3, col4, col5 = st.columns(5)
    metrics = [
        ("🗂️", "Records",    f"{len(df):,}"),
        ("🌐", "Countries",  f"{df['Area'].nunique()}"),
        ("📅", "Years",      f"{df['Year'].min()}–{df['Year'].max()}"),
        ("📊", "Features",   f"{df.shape[1]}"),
        ("🗺️", "Continents", f"{df[df['continent']!='Other']['continent'].nunique()}"),
    ]
    for col, (icon, lbl, val) in zip([col1,col2,col3,col4,col5], metrics):
        col.markdown(
            f'<div class="metric-card">'
            f'<div style="font-size:1.6rem;margin-bottom:.1rem;">{icon}</div>'
            f'<div class="val">{val}</div><div class="lbl">{lbl}</div>'
            f'</div>', unsafe_allow_html=True)

    st.markdown("---")
    tab1, tab2, tab3 = st.tabs(["Preview", "Statistics", "Missing Values"])
    with tab1:
        st.dataframe(df_clean.head(20), use_container_width=True)
    with tab2:
        st.dataframe(df_clean.select_dtypes(include=np.number).describe().T.style.format("{:.2f}"), use_container_width=True)
    with tab3:
        missing = df_clean.isnull().sum().sort_values(ascending=False)
        missing = missing[missing > 0]
        if len(missing) == 0:
            st.success("✅ No missing values after cleaning pipeline.")
        else:
            fig = px.bar(x=missing.values, y=missing.index, orientation="h",
                         labels={"x":"Missing Count","y":"Column"}, template="plotly_white",
                         title="Missing Values per Column")
            fig.update_layout(title_x=0.5)
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
    <div class="insight-box">
    <b>Dataset highlights:</b> 6,965 records · 224 countries · 31 years (1990–2020) · 31 features.
    Two-stage median imputation (country-level → global median) handles sparse data.
    Continent mapping covers 6 regions; historical aggregates (e.g. USSR) are labelled "Other".
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# 📈 ALL EDA VISUALIZATIONS — 2×5 grid
# ─────────────────────────────────────────────────────────────────────────────
elif selected == "📈 All EDA Visualizations":
    st.markdown('<p class="main-title">📈 All EDA Visualizations</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Sections 1A–1J · 2×5 Fixed Grid · Interactive Filters</p>', unsafe_allow_html=True)

    # ── Global filter bar ──────────────────────────────────────────────────
    st.markdown("""<div style="background:linear-gradient(90deg,#f0f6ff,#e8f4fd);border:1px solid #c5d9f1;
         border-radius:12px;padding:.7rem 1.1rem .35rem;margin-bottom:.8rem;">
    <div style="font-size:.7rem;font-weight:700;letter-spacing:1px;text-transform:uppercase;
         color:#2E75B6;margin-bottom:.4rem;">🎛️ Global Filters — applied to all charts</div>""",
        unsafe_allow_html=True)

    all_continents = sorted([c for c in df_clean["continent"].unique() if c != "Other"])
    yr_min, yr_max = int(df_clean["Year"].min()), int(df_clean["Year"].max())

    gf1,gf2,gf3,gf4 = st.columns([2,2,1.2,1.2])
    with gf1: g_cont = st.multiselect("Continents", all_continents, default=all_continents, key="g_cont")
    with gf2: g_yr   = st.slider("Year range", yr_min, yr_max, (yr_min, yr_max), key="g_yr")
    with gf3: g_agg  = st.selectbox("Aggregation", ["Mean","Sum"], key="g_agg")
    with gf4: g_topn = st.slider("Top-N countries", 5, 30, 15, key="g_topn")
    st.markdown("</div>", unsafe_allow_html=True)

    if not g_cont:
        st.warning("Select at least one continent.")
        st.stop()

    g_fn  = "mean" if g_agg == "Mean" else "sum"
    gf_df = df_clean[(df_clean["continent"].isin(g_cont)) &
                     (df_clean["Year"] >= g_yr[0]) & (df_clean["Year"] <= g_yr[1])].copy()
    df_nc = gf_df[gf_df["continent"] != "Other"]
    filt_yrs = f"{g_yr[0]}–{g_yr[1]}"
    filt_emission = gf_df["total_emission"].sum() / 1e6

    # ── KPI metric strip ──────────────────────────────────────────────────
    st.markdown(f"""
    <div class="metric-strip">
      <div class="metric-pill"><div class="m-icon">📋</div><div class="m-val">{len(gf_df):,}</div><div class="m-lbl">Records</div></div>
      <div class="metric-pill"><div class="m-icon">🌐</div><div class="m-val">{gf_df['Area'].nunique()}</div><div class="m-lbl">Countries</div></div>
      <div class="metric-pill"><div class="m-icon">📅</div><div class="m-val">{filt_yrs}</div><div class="m-lbl">Years</div></div>
      <div class="metric-pill"><div class="m-icon">🗺️</div><div class="m-val">{len(g_cont)}</div><div class="m-lbl">Continents</div></div>
      <div class="metric-pill"><div class="m-icon">🌿</div><div class="m-val">{filt_emission:.1f}M</div><div class="m-lbl">kt CO₂eq</div></div>
    </div>
    """, unsafe_allow_html=True)

    # ── local grid helpers ─────────────────────────────────────────────────
    def card_header(code, title, desc):
        st.markdown(f"""
        <div style="text-align:center;margin-bottom:.35rem;">
          <span style="display:inline-block;background:#2E75B6;color:#fff;
            font-size:.62rem;font-weight:700;letter-spacing:1.1px;text-transform:uppercase;
            padding:.18rem .55rem;border-radius:4px;margin-bottom:.3rem;">{code}</span>
          <div class="chart-title" style="text-align:center;">{title}</div>
          <div class="chart-desc"  style="text-align:center;">{desc}</div>
        </div>""", unsafe_allow_html=True)

    def insight(text):
        st.markdown(f'<div class="insight-pill">{text}</div>', unsafe_allow_html=True)

    def filter_tag(text):
        st.markdown(f'<div class="filter-tag">🔧 {text}</div>', unsafe_allow_html=True)

    st.markdown('<div class="grid-divider"><span>EDA Visualizations · 1A–1J</span><hr></div>', unsafe_allow_html=True)

    # ══════ ROW 1 — 1A | 1B ══════════════════════════════════════════════════
    r1c1, r1c2 = st.columns(2, gap="medium")

    with r1c1:
        card_header("1A","Long-Term Emission & Temperature Trends","Normalized co-movement · smoothed emission curve")
        a_smooth = st.checkbox("Smoothed line", value=True, key="1a_s")
        filter_tag(f"Agg:{g_agg} · {filt_yrs} · {len(g_cont)} continents")
        yr_g = gf_df.groupby("Year", as_index=False).agg({"Average Temperature °C":"mean","total_emission":g_fn,"Urban population":g_fn})
        sc = MinMaxScaler(); yn = yr_g.copy(); cols_n = ["Average Temperature °C","total_emission","Urban population"]
        yn[cols_n] = sc.fit_transform(yr_g[cols_n])
        yn["Sm"] = yn["total_emission"].rolling(3, min_periods=1).mean()
        pk_idx = yr_g["total_emission"].idxmax(); pk_yr = int(yr_g.loc[pk_idx,"Year"]); pk_val = yn.loc[pk_idx,"Sm"]
        fig1a = make_subplots(rows=2, cols=1, shared_xaxes=True,
            subplot_titles=["Temperature & Urban Population","Emissions"], vertical_spacing=.14)
        fig1a.add_trace(go.Scatter(x=yn["Year"],y=yn["Average Temperature °C"],name="Temperature",line=dict(color="#ef4444",width=2)),row=1,col=1)
        fig1a.add_trace(go.Scatter(x=yn["Year"],y=yn["Urban population"],name="Urban Pop",line=dict(color="#3b82f6",width=2)),row=1,col=1)
        fig1a.add_trace(go.Scatter(x=yn["Year"],y=yn["total_emission"],name="Raw",line=dict(dash="dash",color="#22c55e"),opacity=.45),row=2,col=1)
        if a_smooth:
            fig1a.add_trace(go.Scatter(x=yn["Year"],y=yn["Sm"],name="Smoothed",line=dict(color="#22c55e",width=2.5)),row=2,col=1)
            fig1a.add_trace(go.Scatter(x=[pk_yr],y=[pk_val],mode="markers+text",text=[f"Peak {pk_yr}"],
                textposition="top center",marker=dict(size=7,color="red"),name="Peak"),row=2,col=1)
        fig1a.update_layout(height=CHART_H,template=TEMPLATE,hovermode="x unified",title_x=0.5,
            margin=dict(l=10,r=10,t=28,b=8),legend=dict(font_size=8,x=1.01))
        fig1a.update_yaxes(title_text="Norm.",title_font_size=8,tickfont_size=7)
        fig1a.update_xaxes(title_font_size=8,tickfont_size=7,dtick=5)
        st.plotly_chart(fig1a, use_container_width=True, config={"displayModeBar":False})
        insight("<b>Key:</b> Emission curve mirrors urban population growth — urbanization is the primary structural driver.")

    with r1c2:
        card_header("1B","CO₂ Emission vs Temperature (Bubble)","Bubble = population · colour = continent")
        filter_tag(f"Top-{g_topn} · {filt_yrs}")
        pb = df_nc.dropna(subset=["Average Temperature °C","total_emission","pop_tot","continent"])
        pb = pb[pb["pop_tot"]>0]
        top_b = pb.groupby("Area")["total_emission"].mean().nlargest(g_topn).index
        pb = pb[pb["Area"].isin(top_b)]
        fig1b = px.scatter(pb,x="Average Temperature °C",y="total_emission",size="pop_tot",color="continent",
            hover_name="Area",template=TEMPLATE,size_max=35,opacity=.7,color_discrete_sequence=CONT_COLORS)
        fig1b.update_layout(height=CHART_H,title_x=0.5,margin=dict(l=10,r=10,t=10,b=8),
            xaxis=dict(title="Avg Temp (°C)",title_font_size=8,tickfont_size=7),
            yaxis=dict(title="Total Emission",title_font_size=8,tickfont_size=7),
            legend=dict(font_size=8,x=1.01))
        st.plotly_chart(fig1b, use_container_width=True, config={"displayModeBar":False})
        insight("<b>Key:</b> Positive relationship is uneven — Asia dominates the upper emission range at moderate temperatures.")

    # ══════ ROW 2 — 1C | 1D ══════════════════════════════════════════════════
    r2c1, r2c2 = st.columns(2, gap="medium")

    with r2c1:
        card_header("1C","Global Temp vs Emissions — OLS","Each point = one year · OLS fit")
        c_ols = st.checkbox("Show OLS trendline", value=True, key="1c_o")
        filter_tag(f"{filt_yrs} · {len(g_cont)} continents")
        cy = gf_df.groupby("Year", as_index=False).agg({"total_emission":"sum","Average Temperature °C":"mean","pop_tot":"sum"})
        cr = cy[["total_emission","Average Temperature °C"]].corr().iloc[0,1]
        fig1c = px.scatter(cy,x="total_emission",y="Average Temperature °C",size="pop_tot",color="Year",
            trendline="ols" if c_ols else None,template=TEMPLATE,size_max=22,opacity=.85,
            color_continuous_scale="Viridis",
            hover_data={"Year":True,"total_emission":":,.0f","Average Temperature °C":":.2f"})
        fig1c.update_layout(height=CHART_H,title_x=0.5,margin=dict(l=10,r=10,t=8,b=8),
            xaxis=dict(title="Total Emissions",title_font_size=8,tickfont_size=7),
            yaxis=dict(title="Avg Temp (°C)",title_font_size=8,tickfont_size=7),
            coloraxis_colorbar=dict(title="Year",thickness=9,len=.55,title_font_size=8,tickfont_size=7))
        st.plotly_chart(fig1c, use_container_width=True, config={"displayModeBar":False})
        st.caption(f"Pearson r = **{cr:.3f}**")
        insight("<b>Key:</b> OLS R² > 0.85 — later years compound both emissions and temperature into a persistent warming trajectory.")

    with r2c2:
        card_header("1D","Correlation Heatmap","Pearson r · select feature set below")
        hm_base = ["total_emission","Average Temperature °C","pop_tot","Urban population","Rural population",
                   "emission_per_capita","urban_ratio","emission_change","temp_change"]
        hm_avail = [c for c in hm_base if c in gf_df.columns]
        all_num  = [c for c in gf_df.select_dtypes(include=np.number).columns if c not in hm_avail+["Year"]]
        d_extra  = st.multiselect("Add columns", all_num, default=[], key="1d_ex")
        filter_tag(f"{filt_yrs} · {len(g_cont)} continents")
        cm = gf_df[hm_avail+d_extra].corr()
        fig1d = px.imshow(cm,text_auto=".2f",color_continuous_scale="RdBu_r",zmin=-1,zmax=1,aspect="auto",template=TEMPLATE)
        fig1d.update_layout(height=CHART_H,title_x=0.5,margin=dict(l=8,r=8,t=8,b=8),
            xaxis=dict(tickangle=40,tickfont_size=6),yaxis=dict(tickfont_size=6),
            coloraxis_colorbar=dict(thickness=9,len=.75,title_font_size=7,tickfont_size=6))
        fig1d.update_traces(textfont_size=6)
        st.plotly_chart(fig1d, use_container_width=True, config={"displayModeBar":False})
        insight("<b>Key:</b> total_emission ↔ pop_tot r ≈ 0.89; Temperature direct correlation r ≈ 0.18.")

    # ══════ ROW 3 — 1E | 1F ══════════════════════════════════════════════════
    r3c1, r3c2 = st.columns(2, gap="medium")

    with r3c1:
        card_header("1E","Temperature Box Plots by Continent","IQR spread per continent · year step control")
        e_step = st.slider("Sample every N years",1,5,3,key="1e_s")
        filter_tag(f"Every {e_step}yr · {filt_yrs}")
        bx = df_nc[df_nc["Year"]%e_step==0].copy()
        ym = bx.groupby("Year")["Average Temperature °C"].median().reset_index()
        fig1e = px.box(bx,x="Year",y="Average Temperature °C",color="continent",points=False,
            template=TEMPLATE,color_discrete_sequence=CONT_COLORS,
            category_orders={"continent":sorted(bx["continent"].unique())})
        fig1e.add_scatter(x=ym["Year"],y=ym["Average Temperature °C"],mode="lines",name="Global Median",
            line=dict(color="#1e293b",width=2,dash="dash"))
        fig1e.update_layout(height=CHART_H,title_x=0.5,margin=dict(l=8,r=8,t=8,b=8),boxmode="group",
            xaxis=dict(title="Year",title_font_size=8,tickfont_size=7,tickmode="linear",dtick=e_step),
            yaxis=dict(title="Avg Temp (°C)",title_font_size=8,tickfont_size=7),
            legend=dict(font_size=7,x=1.01))
        st.plotly_chart(fig1e, use_container_width=True, config={"displayModeBar":False})
        insight("<b>Key:</b> Global median rose ~1.2 °C over 30 years; widening IQR signals increasing climate volatility.")

    with r3c2:
        card_header("1F","3D Scatter — Year × Temperature × CO₂","Drag to rotate · bubble = population")
        f_op = st.slider("Marker opacity",0.3,1.0,0.8,0.05,key="1f_op")
        filter_tag(f"{filt_yrs}")
        ca = (df_nc.groupby(["continent","Year"],as_index=False)
              .agg({"total_emission":"sum","Average Temperature °C":"mean","pop_tot":"sum"})
              .sort_values(["continent","Year"]))
        fig1f = px.scatter_3d(ca,x="Year",y="Average Temperature °C",z="total_emission",
            color="continent",size="pop_tot",size_max=20,opacity=f_op,template=TEMPLATE,
            color_discrete_sequence=CONT_COLORS,hover_name="continent")
        fig1f.update_traces(marker=dict(line=dict(width=.4,color="darkgray")))
        fig1f.update_layout(height=CHART_H,title_x=0.5,margin=dict(l=0,r=0,t=8,b=0),
            scene=dict(
                xaxis=dict(title="Year",title_font_size=8,tickfont_size=6,backgroundcolor="rgb(248,250,253)",gridcolor="#dce8ff"),
                yaxis=dict(title="Temp (°C)",title_font_size=8,tickfont_size=6,backgroundcolor="rgb(248,250,253)",gridcolor="#dce8ff"),
                zaxis=dict(title="CO₂",title_font_size=8,tickfont_size=6,backgroundcolor="rgb(248,250,253)",gridcolor="#dce8ff"),
                camera=dict(eye=dict(x=1.4,y=1.4,z=1.1))),
            legend=dict(font_size=7,x=1.01))
        st.plotly_chart(fig1f, use_container_width=True, config={"displayModeBar":False})
        insight("<b>Key:</b> Per-capita and total emissions are nearly orthogonal — 2D plots miss this critical separation.")

    # ══════ ROW 4 — 1G | 1H ══════════════════════════════════════════════════
    r4c1, r4c2 = st.columns(2, gap="medium")

    with r4c1:
        card_header("1G",f"Top {g_topn} Countries by Average Emission","Horizontal bar · colour = magnitude")
        g_met = st.selectbox("Metric",["total_emission","emission_per_capita"],key="1g_m",
            format_func=lambda x:"Total Emission" if x=="total_emission" else "Per Capita")
        filter_tag(f"Top {g_topn} · {filt_yrs}")
        cs = gf_df.groupby("Area",as_index=False).agg({"total_emission":"mean","emission_per_capita":"mean"})
        tg = cs.nlargest(g_topn,g_met).sort_values(g_met,ascending=True)
        fig1g = px.bar(tg,x=g_met,y="Area",orientation="h",template=TEMPLATE,
            color=g_met,color_continuous_scale="Reds",text=g_met)
        fig1g.update_layout(height=CHART_H,title_x=0.5,margin=dict(l=8,r=55,t=8,b=8),
            xaxis=dict(title_font_size=8,tickfont_size=7),
            yaxis=dict(title="",tickfont_size=7),coloraxis_showscale=False,
            plot_bgcolor="white",paper_bgcolor="white")
        fig1g.update_traces(texttemplate='%{text:.2s}',textposition='outside',textfont_size=7,
            hovertemplate="<b>%{y}</b><br>%{x:,.0f}<extra></extra>")
        st.plotly_chart(fig1g, use_container_width=True, config={"displayModeBar":False})
        insight("<b>Key:</b> China emits >2× second-ranked; top-5 account for >60% of global agrifood emissions.")

    with r4c2:
        card_header("1H","Per-Capita Emission KDE by Continent","Kernel density · adjustable percentile cap")
        h_cap = st.slider("Cap at percentile",90,100,99,key="1h_c")
        filter_tag(f"Cap:{h_cap}th pct · {filt_yrs}")
        ph = df_nc.copy(); cap_h = ph["emission_per_capita"].quantile(h_cap/100)
        ph = ph[ph["emission_per_capita"] <= cap_h]
        cg = ph.groupby("continent")["emission_per_capita"].apply(list)
        vg = {k:v for k,v in cg.items() if len(v)>5}
        if len(vg) < 2:
            st.warning("Not enough data for KDE — adjust filters.")
        else:
            fig1h = ff.create_distplot(list(vg.values()),list(vg.keys()),show_hist=False,show_rug=False)
            for i,tr in enumerate(fig1h.data): tr.line.color = CONT_COLORS[i%len(CONT_COLORS)]
            fig1h.update_layout(height=CHART_H,title_x=0.5,margin=dict(l=8,r=8,t=8,b=8),
                xaxis=dict(title="Emission per Capita",range=[0,cap_h],title_font_size=8,tickfont_size=7),
                yaxis=dict(title="Density",title_font_size=8,tickfont_size=7),
                legend=dict(font_size=8,x=1.01),template=TEMPLATE)
            st.plotly_chart(fig1h, use_container_width=True, config={"displayModeBar":False})
        insight("<b>Key:</b> Oceania shows widest tail; Asia's population compresses per-capita near zero.")

    # ══════ ROW 5 — 1I | 1J ══════════════════════════════════════════════════
    r5c1, r5c2 = st.columns(2, gap="medium")

    with r5c1:
        card_header("1I","Continental Dual-Axis — Emissions & Temperature","Bars = CO₂ · line = avg temp · year snapshot")
        i_yr  = st.slider("Snapshot year",g_yr[0],g_yr[1],g_yr[1],key="1i_y")
        i_met = st.selectbox("Bar metric",["total_emission","emission_per_capita"],key="1i_m",
            format_func=lambda x:"Total Emission" if x=="total_emission" else "Per Capita")
        filter_tag(f"Year:{i_yr} · {len(g_cont)} continents")
        cs2 = df_clean.loc[
            (df_clean["pop_tot"]>500000) & (df_clean["Year"]==i_yr) & (df_clean["continent"].isin(g_cont))
        ].groupby("continent").agg(
            {"total_emission":"sum","Average Temperature °C":"median","emission_per_capita":"mean"}
        ).reset_index().sort_values(i_met,ascending=False)
        ilbl = "Total Emission" if i_met=="total_emission" else "Emission per Capita"
        fig1i = make_subplots(rows=1,cols=1,specs=[[{"secondary_y":True}]])
        fig1i.add_trace(go.Bar(x=cs2["continent"],y=cs2[i_met],name=ilbl,marker_color="#3b82f6",opacity=.85,
            hovertemplate="<b>%{x}</b><br>%{y:,.2f}<extra></extra>"),secondary_y=False)
        fig1i.add_trace(go.Scatter(x=cs2["continent"],y=cs2["Average Temperature °C"],mode="lines+markers",
            name="Avg Temp",line=dict(color="#ef4444",width=2.5),marker_size=6,
            hovertemplate="Temp: %{y:.2f}°C<extra></extra>"),secondary_y=True)
        fig1i.update_layout(height=CHART_H,title_x=0.5,template=TEMPLATE,margin=dict(l=8,r=8,t=8,b=8),
            xaxis=dict(tickangle=20,tickfont_size=8),legend=dict(font_size=8,x=1.08))
        fig1i.update_yaxes(title_text=ilbl,title_font_size=8,tickfont_size=7,secondary_y=False)
        fig1i.update_yaxes(title_text="Avg Temp (°C)",title_font_size=8,tickfont_size=7,secondary_y=True,showgrid=False)
        st.plotly_chart(fig1i, use_container_width=True, config={"displayModeBar":False})
        insight("<b>Key:</b> Asia leads absolute emissions; Europe stable/declining — EU regulation confirms decoupling is achievable.")

    with r5c2:
        card_header("1J","Scatter Matrix — Emission Sources vs Temperature","Multi-variable pairplot · lower triangle")
        dv = ["Savanna fires","total_emission","Rice Cultivation","Food Transport","Average Temperature °C"]
        an = [c for c in gf_df.select_dtypes(include=np.number).columns
              if c not in ["Year","pop_tot","Total Population - Male","Total Population - Female"]]
        dj = [c for c in dv if c in an]
        pv = st.multiselect("Variables",an,default=dj,key="1j_v",help="Choose 3–6 variables")
        filter_tag(f"{len(pv)} vars · {filt_yrs}")
        if len(pv) < 2:
            st.warning("Select at least 2 variables.")
        else:
            pd_j = df_nc[pv+["continent"]].dropna()
            for c in pv: pd_j[c] = pd_j[c].clip(upper=pd_j[c].quantile(.99))
            fig1j = px.scatter_matrix(pd_j,dimensions=pv,color="continent",opacity=.35,template=TEMPLATE,
                color_discrete_sequence=CONT_COLORS,labels={c:c.replace(" ","<br>") for c in pv})
            fig1j.update_traces(marker_size=2.5,diagonal_visible=False,showupperhalf=False)
            fig1j.update_layout(height=CHART_H,title_x=0.5,margin=dict(l=8,r=8,t=8,b=8),font=dict(size=7),
                legend=dict(font_size=7,x=1.01,itemsizing="constant",itemwidth=30))
            st.plotly_chart(fig1j, use_container_width=True, config={"displayModeBar":False})
        insight("<b>Key:</b> Rice Cultivation ↔ total_emission strongest for Asia; Savanna fires bimodal (Africa/S.Am).")

# ─────────────────────────────────────────────────────────────────────────────
# ★ ALL ADVANCED VISUALIZATIONS — 2×3 grid (2A–2E)
# ─────────────────────────────────────────────────────────────────────────────
elif selected == "📈 All Advanced Visualizations":
    st.markdown('<p class="main-title">🔬 Advanced Visualizations</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Sections 2A–2E · Choropleth · Animation · Sankey · Uncertainty CI · Fixed Grid</p>', unsafe_allow_html=True)

    st.markdown("""<div style="background:linear-gradient(90deg,#f5f0ff,#ede9fe);border:1px solid #c4b5fd;
         border-radius:12px;padding:.7rem 1.1rem .35rem;margin-bottom:.8rem;">
    <div style="font-size:.7rem;font-weight:700;letter-spacing:1px;text-transform:uppercase;
         color:#7c3aed;margin-bottom:.4rem;">🎛️ Advanced Filters</div>""", unsafe_allow_html=True)

    all_c = sorted([c for c in df_clean["continent"].unique() if c != "Other"])
    af1,af2 = st.columns([2,2])
    with af1: a_cont = st.multiselect("Continents (Advanced)",all_c,default=all_c,key="a_cont")
    with af2: a_yr   = st.slider("Year range (Advanced)",int(df_clean["Year"].min()),int(df_clean["Year"].max()),
                                  (int(df_clean["Year"].min()),int(df_clean["Year"].max())),key="a_yr")
    st.markdown("</div>", unsafe_allow_html=True)

    if not a_cont:
        st.warning("Select at least one continent.")
        st.stop()

    af_df    = df_clean[(df_clean["continent"].isin(a_cont))&(df_clean["Year"]>=a_yr[0])&(df_clean["Year"]<=a_yr[1])].copy()
    df_choro = af_df.copy(); df_choro["Area"] = df_choro["Area"].replace(CHOROPLETH_MAP)
    country_avg = df_choro.groupby("Area",as_index=False).agg({
        "total_emission":"mean","emission_per_capita":"mean",
        "Average Temperature °C":"mean","continent":"first"})

    def adv_card(code, title, desc):
        st.markdown(f"""
        <div style="text-align:center;margin-bottom:.35rem;">
          <span style="display:inline-block;background:#7c3aed;color:#fff;
            font-size:.62rem;font-weight:700;letter-spacing:1.1px;text-transform:uppercase;
            padding:.18rem .55rem;border-radius:4px;margin-bottom:.3rem;">{code}</span>
          <div class="chart-title" style="text-align:center;">{title}</div>
          <div class="chart-desc"  style="text-align:center;">{desc}</div>
        </div>""", unsafe_allow_html=True)

    def adv_insight(text):
        st.markdown(f'<div class="adv-insight-pill">{text}</div>', unsafe_allow_html=True)

    def _filter_tag(text):
        st.markdown(f'<div class="filter-tag">🔧 {text}</div>', unsafe_allow_html=True)

    st.markdown('<div class="grid-divider"><span>Advanced Visualizations · 2A–2E</span><hr></div>', unsafe_allow_html=True)
    ADV_H = 360

    # ══════ ROW 1 — 2A | 2B ══════════════════════════════════════════════════
    a1c1, a1c2 = st.columns(2, gap="medium")

    with a1c1:
        adv_card("2A","Choropleth — Average Total Emission","Natural earth projection · YlOrRd scale")
        _filter_tag(f"Avg {a_yr[0]}–{a_yr[1]} · {len(a_cont)} continents")
        fig2a = px.choropleth(country_avg,locations="Area",locationmode="country names",
            color="total_emission",hover_name="Area",
            hover_data={"total_emission":":,.0f","emission_per_capita":":.4f","Average Temperature °C":":.2f","continent":True},
            color_continuous_scale="YlOrRd",labels={"total_emission":"Avg Emission"},template=TEMPLATE)
        fig2a.update_layout(height=ADV_H,title_x=0.5,margin=dict(l=0,r=0,t=8,b=0),
            coloraxis_colorbar=dict(title="Avg Emission",thickness=10,len=.55,title_font_size=8,tickfont_size=7),
            geo=dict(showframe=False,showcoastlines=True,coastlinecolor="lightgray",projection_type="natural earth"))
        st.plotly_chart(fig2a, use_container_width=True, config={"displayModeBar":False})
        adv_insight("<b>Key:</b> Emissions are geographically concentrated — a few large economies dominate the global total.")

    with a1c2:
        adv_card("2B","Animated Choropleth — Emissions Over Time","Year-by-year animation · press play")
        _filter_tag(f"Animated {a_yr[0]}–{a_yr[1]}")
        df_anim = df_choro[df_choro["continent"]!="Other"].copy()
        fig2b = px.choropleth(df_anim,locations="Area",locationmode="country names",
            color="total_emission",hover_name="Area",animation_frame="Year",
            hover_data={"total_emission":":,.0f","emission_per_capita":":.4f","continent":True},
            color_continuous_scale="YlOrRd",range_color=[0,df_anim["total_emission"].quantile(.95)],
            labels={"total_emission":"Total Emission"},template=TEMPLATE)
        fig2b.update_layout(height=ADV_H,title_x=0.5,margin=dict(l=0,r=0,t=8,b=0),
            coloraxis_colorbar=dict(title="Total Emission",thickness=10,len=.55,title_font_size=8,tickfont_size=7),
            geo=dict(showframe=False,showcoastlines=True,coastlinecolor="lightgray",projection_type="natural earth"))
        fig2b.layout.updatemenus[0].buttons[0].args[1]["frame"]["duration"] = 600
        st.plotly_chart(fig2b, use_container_width=True, config={"displayModeBar":False})
        adv_insight("<b>Key:</b> Emission hotspots expand eastward and southward — Asia & S. America grow fastest.")

    # ══════ ROW 2 — 2C | 2D ══════════════════════════════════════════════════
    a2c1, a2c2 = st.columns(2, gap="medium")

    with a2c1:
        adv_card("2C","Animated Bubble — Emission vs Temperature","Continent bubbles · size = population · animated by year")
        _filter_tag(f"Animated {a_yr[0]}–{a_yr[1]}")
        cont_anim = df_clean[df_clean["continent"].isin(a_cont)].groupby(["continent","Year"],as_index=False).agg(
            {"total_emission":"sum","Average Temperature °C":"mean","emission_per_capita":"mean","pop_tot":"sum"})
        fig2c = px.scatter(cont_anim,x="Average Temperature °C",y="total_emission",size="pop_tot",
            color="continent",animation_frame="Year",animation_group="continent",hover_name="continent",
            size_max=55,
            range_x=[cont_anim["Average Temperature °C"].min()-.2,cont_anim["Average Temperature °C"].max()+.2],
            range_y=[0,cont_anim["total_emission"].max()*1.1],
            template=TEMPLATE,color_discrete_sequence=CONT_COLORS,
            labels={"total_emission":"Total Emission","Average Temperature °C":"Avg Temp (°C)"})
        fig2c.update_layout(height=ADV_H,title_x=0.5,margin=dict(l=10,r=10,t=8,b=8),
            xaxis=dict(title_font_size=8,tickfont_size=7),
            yaxis=dict(title_font_size=8,tickfont_size=7),
            legend=dict(font_size=8,x=1.01))
        fig2c.layout.updatemenus[0].buttons[0].args[1]["frame"]["duration"] = 500
        st.plotly_chart(fig2c, use_container_width=True, config={"displayModeBar":False})
        adv_insight("<b>Key:</b> Asia consistently moves toward higher emissions; diverging trajectories across continents are clear.")

    with a2c2:
        adv_card("2D","Sankey — Emission Flow: Continent → Source → Temp Zone","Top 5 sources · flow width = emission volume")
        _filter_tag(f"Top 5 sources · {a_yr[0]}–{a_yr[1]}")

        _CONT_PAL  = ["#2563eb","#ea580c","#16a34a","#9333ea","#db2777","#0891b2","#ca8a04"]
        _SRC_PAL   = ["#d97706","#65a30d","#0284c7","#7c3aed","#dc2626","#059669","#b45309"]
        _ZONE_PAL  = ["#93c5fd","#fde68a","#fca5a5"]

        def _tz(t):
            if t < 0.5:  return "🟦 Cool"
            elif t < 1.0: return "🟨 Moderate"
            else:         return "🟥 Warm"

        def _hex_rgba(h, a=0.28):
            h = h.lstrip("#")
            r,g,b = int(h[0:2],16),int(h[2:4],16),int(h[4:6],16)
            return f"rgba({r},{g},{b},{a})"

        _name_short = {
            "Net Forest conversion":"Net Forest Conv.","Savanna fires":"Savanna Fires",
            "Food Transport":"Food Transport","Rice Cultivation":"Rice Cultivation",
            "Crop Residues":"Crop Residues","Fires in humid tropical forests":"Humid Forest Fires",
            "Fires in organic soils":"Organic Soil Fires","Enteric Fermentation":"Enteric Ferment.",
            "Manure Management":"Manure Mgmt.","Manure left on Pasture":"Manure/Pasture",
            "On-farm Electricity Use":"On-farm Elec.","On-farm energy use":"On-farm Energy",
            "Agrifood Systems Waste Disposal":"Waste Disposal",
        }

        top5  = long_df.groupby("emission_source")["emission_value"].sum().nlargest(5).index.tolist()
        sk    = long_df[(long_df["emission_source"].isin(top5))&(long_df["continent"].isin(a_cont))&
                        (long_df["Year"]>=a_yr[0])&(long_df["Year"]<=a_yr[1])].copy()
        sk["temp_zone"]      = sk["Average Temperature °C"].apply(_tz)
        sk["emission_source"] = sk["emission_source"].replace(_name_short)
        sk_agg = sk.groupby(["continent","emission_source","temp_zone"],as_index=False)["emission_value"].sum()

        conts   = sorted(sk_agg["continent"].unique().tolist())
        srcs    = sorted(sk_agg["emission_source"].unique().tolist())
        tzones  = sorted(sk_agg["temp_zone"].unique().tolist())
        nodes   = conts + srcs + tzones
        ni      = {n:i for i,n in enumerate(nodes)}
        node_c  = ([_CONT_PAL[i%len(_CONT_PAL)] for i in range(len(conts))] +
                   [_SRC_PAL[i%len(_SRC_PAL)]   for i in range(len(srcs))]  +
                   [_ZONE_PAL[i%len(_ZONE_PAL)]  for i in range(len(tzones))])

        ss,ts,vs,lc = [],[],[],[]
        for _,row in sk_agg.iterrows():
            ci_col = _CONT_PAL[conts.index(row["continent"]) % len(_CONT_PAL)]
            si_col = _SRC_PAL[srcs.index(row["emission_source"]) % len(_SRC_PAL)]
            v = row["emission_value"]
            ss.append(ni[row["continent"]]);       ts.append(ni[row["emission_source"]]); vs.append(v); lc.append(_hex_rgba(ci_col))
            ss.append(ni[row["emission_source"]]); ts.append(ni[row["temp_zone"]]);        vs.append(v); lc.append(_hex_rgba(si_col))

        fig2d = go.Figure(go.Sankey(
            arrangement="snap",
            node=dict(label=nodes,color=node_c,pad=25,thickness=22,
                      line=dict(color="white",width=1.5),
                      hovertemplate="<b>%{label}</b><br>Flow: %{value:,.0f}<extra></extra>"),
            link=dict(source=ss,target=ts,value=vs,color=lc,
                      hovertemplate="<b>%{source.label}</b> → <b>%{target.label}</b><br>%{value:,.0f}<extra></extra>"),
        ))
        fig2d.update_layout(height=ADV_H+20,title_x=0.5,margin=dict(l=20,r=20,t=15,b=10),
            font=dict(family="DM Sans, sans-serif",size=11,color="#1e293b"),paper_bgcolor="white")
        st.plotly_chart(fig2d, use_container_width=True, config={"displayModeBar":False})
        adv_insight("<b>Key:</b> Asia dominates major flows; Net Forest Conversion is the largest single source pathway.")

    # ══════ ROW 3 — 2E (full width) ══════════════════════════════════════════
    adv_card("2E","Uncertainty Visualization — 95% Confidence Intervals by Continent",
             "Mean emission trend with shaded ±95% CI ribbon per continent")
    _filter_tag(f"{a_yr[0]}–{a_yr[1]} · {len(a_cont)} continents")

    records = []
    for (cont, year), grp in df_clean[
        (df_clean["continent"].isin(a_cont)) &
        (df_clean["Year"]>=a_yr[0]) & (df_clean["Year"]<=a_yr[1])
    ].groupby(["continent","Year"]):
        x = grp["total_emission"].dropna(); n = len(x); mean = x.mean()
        ci = (stats.sem(x)*stats.t.ppf(0.975,df=n-1)) if n>=2 else 0
        records.append({"continent":cont,"Year":year,"mean":mean,"ci_low":mean-ci,"ci_high":mean+ci})
    uncert_df   = pd.DataFrame(records)
    conts_list  = sorted(uncert_df["continent"].unique())
    cols_per_row = 3
    rows_needed  = (len(conts_list)+cols_per_row-1)//cols_per_row

    fig2e = make_subplots(rows=rows_needed,cols=cols_per_row,subplot_titles=conts_list,
        shared_yaxes=False,vertical_spacing=.14,horizontal_spacing=.08)
    for idx, cont in enumerate(conts_list):
        r,c   = divmod(idx, cols_per_row)
        cd    = uncert_df[uncert_df["continent"]==cont].sort_values("Year")
        col_c = CONT_COLORS[idx % len(CONT_COLORS)]
        fig2e.add_trace(go.Scatter(
            x=pd.concat([cd["Year"],cd["Year"][::-1]]),
            y=pd.concat([cd["ci_high"],cd["ci_low"][::-1]]),
            fill="toself",fillcolor="rgba(70,130,180,0.15)",
            line=dict(color="rgba(0,0,0,0)"),showlegend=False,name=f"{cont} CI"),row=r+1,col=c+1)
        fig2e.add_trace(go.Scatter(x=cd["Year"],y=cd["mean"],mode="lines",
            line=dict(color=col_c,width=2),name=cont,showlegend=False),row=r+1,col=c+1)
    fig2e.update_layout(height=max(280*rows_needed,380),template=TEMPLATE,title_x=0.5,
        margin=dict(l=10,r=10,t=35,b=8),font=dict(size=8))
    fig2e.update_xaxes(tickfont_size=7,title_font_size=7,dtick=10)
    fig2e.update_yaxes(tickfont_size=7,title_font_size=7)
    st.plotly_chart(fig2e, use_container_width=True, config={"displayModeBar":False})
    adv_insight("<b>Key:</b> Asia & S. America show widening CI over time — increasing emission variability; Europe shows narrow stable band confirming regulatory consistency.")

# ─────────────────────────────────────────────────────────────────────────────
# INDIVIDUAL SECTIONS  1A – 1J
# ─────────────────────────────────────────────────────────────────────────────
elif selected == "1A · Long-Term Trends":
    st.markdown('<div class="section-header">1A · Multi-Line Chart — Long-Term Co-Movement</div>', unsafe_allow_html=True)
    agg_fn = "mean" if st.radio("Aggregation",["Mean","Sum"],horizontal=True) == "Mean" else "sum"
    yearly = df_clean.groupby("Year",as_index=False).agg({"Average Temperature °C":"mean","total_emission":agg_fn,"Urban population":agg_fn})
    sc = MinMaxScaler(); cols = ["Average Temperature °C","total_emission","Urban population"]
    yn = yearly.copy(); yn[cols] = sc.fit_transform(yearly[cols])
    yn["Sm"] = yn["total_emission"].rolling(3,min_periods=1).mean()
    pk_idx = yearly["total_emission"].idxmax(); pk_yr = yearly.loc[pk_idx,"Year"]; pk_val = yn.loc[pk_idx,"Sm"]
    fig = make_subplots(rows=2,cols=1,shared_xaxes=True,
        subplot_titles=["Temperature vs Urban Population (1990–2020)","Agrifood Emissions (1990–2020)"],vertical_spacing=.12)
    fig.add_trace(go.Scatter(x=yn["Year"],y=yn["Average Temperature °C"],name="Temperature",line=dict(color="#E63946",width=2)),row=1,col=1)
    fig.add_trace(go.Scatter(x=yn["Year"],y=yn["Urban population"],name="Urban Pop",line=dict(color="#2196F3",width=2)),row=1,col=1)
    fig.add_trace(go.Scatter(x=yn["Year"],y=yn["total_emission"],name="Raw",line=dict(dash="dash",color="#4CAF50"),opacity=.5),row=2,col=1)
    fig.add_trace(go.Scatter(x=yn["Year"],y=yn["Sm"],name="Smoothed",line=dict(color="#4CAF50",width=3)),row=2,col=1)
    fig.add_trace(go.Scatter(x=[pk_yr],y=[pk_val],mode="markers+text",text=[f"Peak: {pk_yr}"],
        textposition="top center",name="Peak",marker=dict(size=10,color="red")),row=2,col=1)
    fig.add_vline(x=pk_yr,line_dash="dash",opacity=.4,row=2,col=1)
    fig.update_layout(height=620,template="plotly_white",hovermode="x unified",title_x=.5,
        title="Normalized Trends: Temperature, Urban Population & Emissions")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('<div class="insight-box"><b>Pattern:</b> All three variables exhibit synchronized upward trends. Urbanization is the primary structural driver of agrifood CO₂ growth.</div>', unsafe_allow_html=True)

elif selected == "1B · Emission vs Temperature (Bubble)":
    st.markdown('<div class="section-header">1B · Bubble Scatter — CO₂ Emission vs Temperature by Country</div>', unsafe_allow_html=True)
    c1,c2 = st.columns(2)
    tn = c1.slider("Top countries",10,60,40)
    sc_cont = c2.multiselect("Continents",[c for c in df_clean["continent"].unique() if c!="Other"],
                             default=[c for c in df_clean["continent"].unique() if c!="Other"])
    pd_b = df_clean[df_clean["continent"].isin(sc_cont)].dropna(subset=["Average Temperature °C","total_emission","pop_tot"])
    pd_b = pd_b[pd_b["pop_tot"]>0]
    top_c = pd_b.groupby("Area")["total_emission"].mean().nlargest(tn).index
    pd_b = pd_b[pd_b["Area"].isin(top_c)]
    fig = px.scatter(pd_b,x="Average Temperature °C",y="total_emission",size="pop_tot",color="continent",
        hover_name="Area",template="plotly_white",size_max=35,opacity=.7,color_discrete_sequence=CONT_COLORS,
        title=f"CO₂ Emission vs Temperature — Top {tn} Countries")
    fig.update_layout(height=560,title_x=.5)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('<div class="insight-box"><b>Insight:</b> Africa and Oceania cluster at low emission levels despite high temperatures — emission intensity is driven by economic/production scale, not climate alone.</div>', unsafe_allow_html=True)

elif selected == "1C · Global Relationship (OLS)":
    st.markdown('<div class="section-header">1C · Scatter + OLS Trendline — Temperature vs CO₂</div>', unsafe_allow_html=True)
    corr = df_clean.groupby("Year",as_index=False).agg({"total_emission":"sum","Average Temperature °C":"mean","pop_tot":"sum"})
    fig = px.scatter(corr,x="total_emission",y="Average Temperature °C",size="pop_tot",color="Year",
        title="Temperature vs CO₂ Emissions: Global Relationship Over Time",template="plotly_white",
        size_max=30,trendline="ols",color_continuous_scale="Viridis")
    fig.update_layout(height=520,title_x=.5)
    st.plotly_chart(fig, use_container_width=True)
    cv = corr[["total_emission","Average Temperature °C"]].corr().iloc[0,1]
    st.metric("Pearson r (Emissions ↔ Temperature)",f"{cv:.3f}")
    st.markdown('<div class="insight-box"><b>Pattern:</b> OLS R² > 0.85 confirms a structurally consistent warming relationship. Recent years compound both metrics into a persistent warming trajectory.</div>', unsafe_allow_html=True)

elif selected == "1D · Correlation Heatmap":
    st.markdown('<div class="section-header">1D · Correlation Heatmap</div>', unsafe_allow_html=True)
    hb = ["total_emission","Average Temperature °C","pop_tot","Urban population","Rural population",
          "emission_per_capita","urban_ratio","emission_change","temp_change"]
    hb = [c for c in hb if c in df_clean.columns]
    ex = st.multiselect("Add extra columns",[c for c in df_clean.select_dtypes(include=np.number).columns if c not in hb],default=[])
    cm = df_clean[hb+ex].corr()
    fig = px.imshow(cm,text_auto=".2f",color_continuous_scale="RdBu_r",zmin=-1,zmax=1,aspect="auto")
    fig.update_layout(height=580,title="Pearson Correlation Heatmap",title_x=.5,template="plotly_white")
    fig.update_xaxes(tickangle=45)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('<div class="insight-box"><b>Key:</b> total_emission ↔ pop_tot r ≈ 0.89; Temperature direct correlation r ≈ 0.18 — consistent with a lagged cumulative response.</div>', unsafe_allow_html=True)

elif selected == "1E · Temperature Box Plots":
    st.markdown('<div class="section-header">1E · Temperature Box Plots by Year & Continent</div>', unsafe_allow_html=True)
    step = st.slider("Sample every N years",1,5,3)
    bd = df_clean[(df_clean["continent"]!="Other")&(df_clean["Year"]%step==0)].copy()
    ym = bd.groupby("Year")["Average Temperature °C"].median().reset_index()
    fig = px.box(bd,x="Year",y="Average Temperature °C",color="continent",points=False,
        title=f"Temperature Distribution by Year & Continent (every {step}yr)",
        color_discrete_sequence=CONT_COLORS,category_orders={"continent":sorted(bd["continent"].unique())})
    fig.add_scatter(x=ym["Year"],y=ym["Average Temperature °C"],mode="lines",name="Global Median",
                    line=dict(color="black",width=2.5,dash="dash"))
    fig.update_layout(height=560,title_x=.5,template="plotly_white",
                      xaxis=dict(tickmode="linear",dtick=step),boxmode="group")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('<div class="insight-box"><b>Insight:</b> The global median rose ~1.2 °C over 30 years. Widening IQR signals increasing climate volatility threatening food security.</div>', unsafe_allow_html=True)

elif selected == "1F · 3D Scatter":
    st.markdown('<div class="section-header">1F · 3D Scatter — Year × Temperature × CO₂ by Continent</div>', unsafe_allow_html=True)
    pd_f = df_clean[df_clean["continent"]!="Other"]
    pd_f = pd_f.groupby(["continent","Year"],as_index=False).agg(
        {"total_emission":"sum","Average Temperature °C":"mean","pop_tot":"sum"}).sort_values(["continent","Year"])
    fig = px.scatter_3d(pd_f,x="Year",y="Average Temperature °C",z="total_emission",color="continent",
        size="pop_tot",size_max=28,opacity=.8,template="plotly_white",
        title="Temperature vs CO₂ Emissions by Continent and Year",
        color_discrete_sequence=CONT_COLORS,hover_name="continent")
    fig.update_traces(marker=dict(line=dict(width=.5,color="darkgray")))
    fig.update_layout(height=680,title_x=.5,
        scene=dict(xaxis_title="Year",yaxis_title="Avg Temp (°C)",zaxis_title="Total CO₂"))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("💡 Drag to rotate · Scroll to zoom")
    st.markdown('<div class="insight-box"><b>Insight:</b> Per-capita and total emissions are nearly orthogonal in 3D — critical information that 2D plots systematically miss.</div>', unsafe_allow_html=True)

elif selected == "1G · Top 15 Countries":
    st.markdown('<div class="section-header">1G · Top Countries by Average Emission</div>', unsafe_allow_html=True)
    c1,c2 = st.columns(2)
    tn = c1.slider("Countries",5,30,15)
    mt = c2.selectbox("Metric",["total_emission","emission_per_capita"])
    cs = df_clean.groupby("Area",as_index=False).agg({"total_emission":"mean","emission_per_capita":"mean"})
    tdf = cs.nlargest(tn,mt).sort_values(mt,ascending=True)
    fig = px.bar(tdf,x=mt,y="Area",orientation="h",template="plotly_white",text=mt,
        color=mt,color_continuous_scale="Reds",
        title=f"Top {tn} Countries by {'Total Emission' if mt=='total_emission' else 'Per Capita'}")
    fig.update_layout(height=max(400,tn*30),title_x=.5,coloraxis_showscale=False,plot_bgcolor="white")
    fig.update_traces(texttemplate='%{text:.2s}',textposition='outside')
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('<div class="insight-box"><b>Key:</b> China emits >2× the second-ranked country. Top-5 account for >60% of global agrifood emissions — targeted mitigation here yields maximum impact.</div>', unsafe_allow_html=True)

elif selected == "1H · Per-Capita KDE":
    st.markdown('<div class="section-header">1H · KDE — Emission per Capita by Continent</div>', unsafe_allow_html=True)
    cp = st.slider("Cap at percentile",90,100,99)
    pe = df_clean[df_clean["continent"]!="Other"].copy()
    cap = pe["emission_per_capita"].quantile(cp/100)
    pe = pe[pe["emission_per_capita"]<=cap]
    cg = pe.groupby("continent")["emission_per_capita"].apply(list)
    fig = ff.create_distplot(list(cg),list(cg.index),show_hist=False,show_rug=False)
    for i,t in enumerate(fig.data): t.line.color = CONT_COLORS[i%len(CONT_COLORS)]
    fig.update_layout(height=500,title=f"Per-Capita KDE (capped {cp}th pct)",title_x=.5,
        xaxis_title="Emission per Capita",yaxis_title="Density",template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('<div class="insight-box"><b>Key:</b> Oceania shows widest right tail. Asia compressed near zero due to large population base — continental averages are misleading.</div>', unsafe_allow_html=True)

elif selected == "1I · Continental Dual-Axis":
    st.markdown('<div class="section-header">1I · Dual-Axis — Continental Emissions</div>', unsafe_allow_html=True)
    yr_v = st.slider("Select Year",int(df_clean["Year"].min()),int(df_clean["Year"].max()),2020)
    cd = df_clean[
        (df_clean["pop_tot"]>500000) & (df_clean["Year"]==yr_v) & (df_clean["continent"]!="Other")
    ].groupby("continent").agg(
        {"total_emission":"sum","Average Temperature °C":"median","emission_per_capita":"mean"}
    ).reset_index()
    fig = make_subplots(rows=1,cols=2,
        subplot_titles=[f"Total CO₂ ({yr_v})",f"Per Capita ({yr_v})"],
        specs=[[{"secondary_y":True},{"secondary_y":True}]])
    d1 = cd.sort_values("total_emission",ascending=False)
    fig.add_trace(go.Bar(x=d1["continent"],y=d1["total_emission"],name="Total Emission",marker_color="#2196F3"),row=1,col=1,secondary_y=False)
    fig.add_trace(go.Scatter(x=d1["continent"],y=d1["Average Temperature °C"],mode="lines+markers",name="Avg Temp",marker_color="#E63946"),row=1,col=1,secondary_y=True)
    d2 = cd.sort_values("emission_per_capita",ascending=False)
    fig.add_trace(go.Bar(x=d2["continent"],y=d2["emission_per_capita"],name="Per Capita",marker_color="#4CAF50"),row=1,col=2,secondary_y=False)
    fig.add_trace(go.Scatter(x=d2["continent"],y=d2["Average Temperature °C"],mode="lines+markers",name="Avg Temp",showlegend=False,marker_color="#E63946"),row=1,col=2,secondary_y=True)
    fig.update_layout(height=520,template="plotly_white",title_x=.5)
    fig.update_xaxes(tickangle=45)
    st.plotly_chart(fig, use_container_width=True)
    tr = df_clean[df_clean["continent"]!="Other"].groupby(["Year","continent"],as_index=False)["total_emission"].sum()
    fig3 = px.line(tr,x="Year",y="total_emission",color="continent",template="plotly_white",
        title="Continental Emission Trends 1990–2020",color_discrete_sequence=CONT_COLORS)
    fig3.update_layout(height=360,title_x=.5,hovermode="x unified")
    st.plotly_chart(fig3, use_container_width=True)
    st.markdown('<div class="insight-box"><b>Key:</b> Asia leads absolute emissions; Europe stable/declining confirming decoupling via regulation. Africa and S. America show steepest growth trajectories.</div>', unsafe_allow_html=True)

elif selected == "1J · Scatter Matrix (Pairplot)":
    st.markdown('<div class="section-header">1J · Scatter Matrix — Emission Sources vs Temperature</div>', unsafe_allow_html=True)
    dv = ["Savanna fires","total_emission","Rice Cultivation","Food Transport","Average Temperature °C"]
    an = [c for c in df_clean.select_dtypes(include=np.number).columns
          if c not in ["Year","pop_tot","Total Population - Male","Total Population - Female"]]
    pv = st.multiselect("Variables (4–6 recommended)",an,default=[c for c in dv if c in an])
    if len(pv) < 2:
        st.warning("Select ≥2 variables.")
    else:
        pd_j = df_clean[df_clean["continent"]!="Other"][pv+["continent"]].dropna()
        for c in pv: pd_j[c] = pd_j[c].clip(upper=pd_j[c].quantile(.99))
        sc2 = st.multiselect("Filter continents",sorted(pd_j["continent"].unique()),default=sorted(pd_j["continent"].unique()))
        pd_j = pd_j[pd_j["continent"].isin(sc2)]
        fig = px.scatter_matrix(pd_j,dimensions=pv,color="continent",opacity=.5,color_discrete_sequence=CONT_COLORS,
            title="Emission Sources vs Temperature by Continent",labels={c:c.replace(" ","<br>") for c in pv})
        fig.update_traces(marker=dict(size=3.5),diagonal_visible=False,showupperhalf=False)
        fig.update_layout(height=740,title_x=.5,font=dict(size=10),
            legend=dict(x=1.02,y=.5,itemsizing="constant",itemwidth=30))
        st.plotly_chart(fig, use_container_width=True)
    st.markdown('<div class="insight-box"><b>Key:</b> Rice Cultivation ↔ total_emission strongest for Asia. Savanna fires bimodal (Africa/S. Am). Temperature has weakest direct pairwise relationships.</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# INDIVIDUAL ADVANCED SECTIONS  2A – 2E
# ─────────────────────────────────────────────────────────────────────────────
elif selected == "2A · Choropleth Map":
    st.markdown('<div class="adv-header">2A · Choropleth Map — Average Total Emission by Country</div>', unsafe_allow_html=True)
    dc = df_clean.copy(); dc["Area"] = dc["Area"].replace(CHOROPLETH_MAP)
    ca = dc.groupby("Area",as_index=False).agg({"total_emission":"mean","emission_per_capita":"mean",
                                                  "Average Temperature °C":"mean","continent":"first"})
    for title, col, scale, rng in [
        ("Average Total Emission (1990–2020)","total_emission","YlOrRd",None),
        ("Average Per-Capita Emission (1990–2020)","emission_per_capita","YlGnBu",
         [ca["emission_per_capita"].quantile(.05),ca["emission_per_capita"].quantile(.75)])
    ]:
        kw = {"range_color":rng} if rng else {}
        fig = px.choropleth(ca,locations="Area",locationmode="country names",color=col,hover_name="Area",
            color_continuous_scale=scale,title=title,**kw)
        fig.update_layout(height=520,title_x=.5,
            geo=dict(showframe=False,showcoastlines=True,projection_type="natural earth"))
        st.plotly_chart(fig, use_container_width=True)
    st.markdown('<div class="insight-box"><b>Key:</b> Total emissions concentrated in large economies; per-capita map reveals inequality — smaller countries often have higher per-capita values.</div>', unsafe_allow_html=True)

elif selected == "2B · Animated Choropleth":
    st.markdown('<div class="adv-header">2B · Animated Choropleth — Emissions Over Time</div>', unsafe_allow_html=True)
    dc = df_clean.copy(); dc["Area"] = dc["Area"].replace(CHOROPLETH_MAP)
    da = dc[dc["continent"]!="Other"].copy()
    fig = px.choropleth(da,locations="Area",locationmode="country names",color="total_emission",hover_name="Area",
        animation_frame="Year",color_continuous_scale="YlOrRd",range_color=[0,da["total_emission"].quantile(.95)],
        title="Agrifood CO₂ Emissions by Country Over Time (1990–2020)")
    fig.update_layout(height=580,title_x=.5,
        geo=dict(showframe=False,showcoastlines=True,projection_type="natural earth"))
    fig.layout.updatemenus[0].buttons[0].args[1]["frame"]["duration"] = 600
    st.plotly_chart(fig, use_container_width=True)
    st.caption("▶ Press Play to animate")
    st.markdown('<div class="insight-box"><b>Key:</b> Clear expansion of high-emission regions — more countries transition into higher categories each decade.</div>', unsafe_allow_html=True)

elif selected == "2C · Animated Bubble Chart":
    st.markdown('<div class="adv-header">2C · Animated Bubble Chart — Emission vs Temperature by Continent</div>', unsafe_allow_html=True)
    ca2 = df_clean[df_clean["continent"]!="Other"].groupby(["continent","Year"],as_index=False).agg(
        {"total_emission":"sum","Average Temperature °C":"mean","emission_per_capita":"mean","pop_tot":"sum"})
    fig = px.scatter(ca2,x="Average Temperature °C",y="total_emission",size="pop_tot",color="continent",
        animation_frame="Year",animation_group="continent",hover_name="continent",size_max=60,
        range_x=[ca2["Average Temperature °C"].min()-.2,ca2["Average Temperature °C"].max()+.2],
        range_y=[0,ca2["total_emission"].max()*1.1],template="plotly_white",color_discrete_sequence=CONT_COLORS,
        title="Emission vs Temperature by Continent (Animated)")
    fig.update_layout(height=580,title_x=.5)
    fig.layout.updatemenus[0].buttons[0].args[1]["frame"]["duration"] = 500
    st.plotly_chart(fig, use_container_width=True)
    st.caption("▶ Press Play to animate")
    st.markdown('<div class="insight-box"><b>Key:</b> Asia consistently moves toward higher emissions; diverging trajectories are evident. Africa and S. America show moderate growth.</div>', unsafe_allow_html=True)

elif selected == "2D · Sankey Diagram":
    st.markdown('<div class="adv-header">2D · Sankey Diagram — Emission Flow: Continent → Source → Temperature Zone</div>', unsafe_allow_html=True)

    def _tz_full(t):
        if t < 0.5:  return "🟦 Cool  (<0.5 °C)"
        elif t < 1.0: return "🟨 Moderate  (0.5–1 °C)"
        else:         return "🟥 Warm  (>1 °C)"

    _CONT_PAL  = ["#2563eb","#ea580c","#16a34a","#9333ea","#db2777","#0891b2","#ca8a04"]
    _SRC_PAL   = ["#d97706","#65a30d","#0284c7","#7c3aed","#dc2626","#059669","#b45309"]
    _ZONE_PAL  = ["#93c5fd","#fde68a","#fca5a5"]

    def _hex_rgba(h, a=0.30):
        h = h.lstrip("#")
        r,g,b = int(h[0:2],16),int(h[2:4],16),int(h[4:6],16)
        return f"rgba({r},{g},{b},{a})"

    _name_short_full = {
        "Net Forest conversion":"Net Forest Conversion","Savanna fires":"Savanna Fires",
        "Food Transport":"Food Transport","Rice Cultivation":"Rice Cultivation",
        "Crop Residues":"Crop Residues","Fires in humid tropical forests":"Humid Forest Fires",
        "Fires in organic soils":"Organic Soil Fires","Enteric Fermentation":"Enteric Fermentation",
        "Manure Management":"Manure Management","Manure left on Pasture":"Manure on Pasture",
        "On-farm Electricity Use":"On-farm Electricity","On-farm energy use":"On-farm Energy Use",
        "Agrifood Systems Waste Disposal":"Waste Disposal",
    }

    top5_full = long_df.groupby("emission_source")["emission_value"].sum().nlargest(5).index.tolist()
    sk_full = long_df[(long_df["emission_source"].isin(top5_full))&(long_df["continent"]!="Other")].copy()
    sk_full["temp_zone"]       = sk_full["Average Temperature °C"].apply(_tz_full)
    sk_full["emission_source"] = sk_full["emission_source"].replace(_name_short_full)
    sk_agg_full = sk_full.groupby(["continent","emission_source","temp_zone"],as_index=False)["emission_value"].sum()

    conts_f  = sorted(sk_agg_full["continent"].unique().tolist())
    srcs_f   = sorted(sk_agg_full["emission_source"].unique().tolist())
    tzones_f = sorted(sk_agg_full["temp_zone"].unique().tolist())
    nodes_f  = conts_f + srcs_f + tzones_f
    ni_f     = {n:i for i,n in enumerate(nodes_f)}
    node_c_f = ([_CONT_PAL[i%len(_CONT_PAL)] for i in range(len(conts_f))] +
                [_SRC_PAL[i%len(_SRC_PAL)]   for i in range(len(srcs_f))] +
                [_ZONE_PAL[i%len(_ZONE_PAL)]  for i in range(len(tzones_f))])

    ss_f,ts_f,vs_f,lc_f = [],[],[],[]
    for _,row in sk_agg_full.iterrows():
        ci_col = _CONT_PAL[conts_f.index(row["continent"]) % len(_CONT_PAL)]
        si_col = _SRC_PAL[srcs_f.index(row["emission_source"]) % len(_SRC_PAL)]
        v = row["emission_value"]
        ss_f.append(ni_f[row["continent"]]);       ts_f.append(ni_f[row["emission_source"]]); vs_f.append(v); lc_f.append(_hex_rgba(ci_col))
        ss_f.append(ni_f[row["emission_source"]]); ts_f.append(ni_f[row["temp_zone"]]);        vs_f.append(v); lc_f.append(_hex_rgba(si_col))

    fig_sk = go.Figure(go.Sankey(
        arrangement="snap",
        node=dict(label=nodes_f,color=node_c_f,pad=30,thickness=28,
                  line=dict(color="white",width=2),
                  hovertemplate="<b>%{label}</b><br>Total flow: %{value:,.0f} kt CO₂eq<extra></extra>"),
        link=dict(source=ss_f,target=ts_f,value=vs_f,color=lc_f,
                  hovertemplate="<b>%{source.label}</b> → <b>%{target.label}</b><br>%{value:,.0f} kt CO₂eq<extra></extra>"),
    ))
    fig_sk.update_layout(height=740,title_x=.5,
        title=dict(text="Emission Flow: Continent → Source → Temperature Zone",font=dict(size=15)),
        margin=dict(l=30,r=30,t=55,b=20),
        font=dict(family="DM Sans, sans-serif",size=13,color="#1e293b"),paper_bgcolor="white")
    st.plotly_chart(fig_sk, use_container_width=True, config={"displayModeBar":False})

    le1,le2,le3 = st.columns(3)
    with le1:
        st.markdown("**🔵 Left nodes — Continents**")
        for i,c in enumerate(conts_f):
            st.markdown(f"<span style='display:inline-block;width:12px;height:12px;border-radius:2px;background:{_CONT_PAL[i%len(_CONT_PAL)]};margin-right:6px;'></span>{c}", unsafe_allow_html=True)
    with le2:
        st.markdown("**🟠 Middle nodes — Emission Sources**")
        for i,s in enumerate(srcs_f):
            st.markdown(f"<span style='display:inline-block;width:12px;height:12px;border-radius:2px;background:{_SRC_PAL[i%len(_SRC_PAL)]};margin-right:6px;'></span>{s}", unsafe_allow_html=True)
    with le3:
        st.markdown("**🌡️ Right nodes — Temperature Zones**")
        for i,z in enumerate(tzones_f):
            st.markdown(f"<span style='display:inline-block;width:12px;height:12px;border-radius:2px;background:{_ZONE_PAL[i%len(_ZONE_PAL)]};margin-right:6px;'></span>{z}", unsafe_allow_html=True)

    st.markdown('<div class="insight-box"><b>Key:</b> Asia dominates all major flows. Net Forest Conversion and Rice Cultivation are the dominant source pathways. Multiple emission sources must be addressed simultaneously for meaningful climate impact.</div>', unsafe_allow_html=True)

elif selected == "2E · Uncertainty (95% CI)":
    st.markdown('<div class="adv-header">2E · Uncertainty Visualization — 95% Confidence Intervals by Continent</div>', unsafe_allow_html=True)
    records = []
    for (cont, year), grp in df_clean[df_clean["continent"]!="Other"].groupby(["continent","Year"]):
        x = grp["total_emission"].dropna(); n = len(x); mean = x.mean()
        ci = (stats.sem(x)*stats.t.ppf(0.975,df=n-1)) if n>=2 else 0
        records.append({"continent":cont,"Year":year,"mean":mean,"ci_low":mean-ci,"ci_high":mean+ci})
    ud = pd.DataFrame(records); cl = sorted(ud["continent"].unique())
    rows = (len(cl)+2)//3
    fig = make_subplots(rows=rows,cols=3,subplot_titles=cl,vertical_spacing=.12,horizontal_spacing=.08)
    for idx, cont in enumerate(cl):
        r,c = divmod(idx,3); cd = ud[ud["continent"]==cont].sort_values("Year")
        col_c = CONT_COLORS[idx%len(CONT_COLORS)]
        fig.add_trace(go.Scatter(x=pd.concat([cd["Year"],cd["Year"][::-1]]),
            y=pd.concat([cd["ci_high"],cd["ci_low"][::-1]]),
            fill="toself",fillcolor="rgba(70,130,180,0.15)",
            line=dict(color="rgba(0,0,0,0)"),showlegend=False),row=r+1,col=c+1)
        fig.add_trace(go.Scatter(x=cd["Year"],y=cd["mean"],mode="lines",
            line=dict(color=col_c,width=2.5),name=cont,showlegend=False,
            hovertemplate=f"{cont}<br>Year: %{{x}}<br>Mean: %{{y:,.0f}}<extra></extra>"),row=r+1,col=c+1)
    fig.update_layout(height=max(300*rows,500),template="plotly_white",title_x=.5,
        title="Mean Agrifood Emissions with 95% Confidence Intervals by Continent",
        margin=dict(l=10,r=10,t=50,b=10),font=dict(size=9))
    fig.update_xaxes(tickfont_size=8,dtick=10)
    fig.update_yaxes(tickfont_size=8)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('<div class="insight-box"><b>Key:</b> All continents show overall upward mean emission trends. Asia and S. America exhibit particularly large uncertainty ranges. Europe maintains narrow, stable CIs confirming regulatory consistency.</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#999;font-size:.8rem;'>"
    "Agrofood CO₂ EDA Dashboard · Data: FAO / IPCC · 1990–2020 · "
    "Built with Streamlit & Plotly · SDG 13: Climate Action"
    "</p>", unsafe_allow_html=True)