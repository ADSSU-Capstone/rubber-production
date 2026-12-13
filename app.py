import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, GroupKFold, cross_val_predict
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error,
    mean_absolute_percentage_error, r2_score,
)
from statsmodels.tsa.arima.model import ARIMA
import warnings
warnings.filterwarnings("ignore")
import io
import re
import datetime

st.set_page_config(page_title="Rubber Production Dashboard", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Plus Jakarta Sans', sans-serif; }
.stApp { background: #f8fafc; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1420px; }
[data-testid="stSidebar"] { background: #f1f5f9; border-right: 1px solid #e2e8f0; }
[data-testid="stSidebar"] * { color: #334155 !important; }
h1, h2, h3, h4 { color: #1e3a8a; font-weight: 700; }
.metric-card { background: #ffffff; border-radius: 12px; padding: 18px 20px; border: 1px solid #e2e8f0; box-shadow: 0 1px 3px rgba(15,23,42,0.05); border-top: 3px solid #1e3a8a; }
.metric-label { color: #64748b; font-size: 0.68rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.08em; }
.metric-value { color: #0f172a; font-size: 1.55rem; font-weight: 800; margin-top: 6px; }
.metric-sub { color: #d97706; font-size: 0.75rem; font-weight: 600; margin-top: 4px; }
.note { background: #fffbeb; border-left: 3px solid #d97706; padding: 12px 16px; border-radius: 6px; color: #78350f; font-size: 0.85rem; line-height: 1.55; margin-top: 12px; }
.caveat { background: #fef2f2; border-left: 3px solid #dc2626; padding: 12px 16px; border-radius: 6px; color: #7f1d1d; font-size: 0.85rem; line-height: 1.55; margin-top: 12px; }
.quality { background: #f0f9ff; border-left: 3px solid #0284c7; padding: 12px 16px; border-radius: 6px; color: #0c4a6e; font-size: 0.85rem; line-height: 1.55; margin-top: 12px; }
.sidebar-title { color: #1e3a8a; margin: 0; font-size: 1.05rem; font-weight: 800; }
.sidebar-sub { color: #64748b; font-size: 0.72rem; margin-top: 2px; }
.stTabs [data-baseweb="tab-list"] { gap: 10px; background: transparent; border-bottom: none; padding: 4px 0; }
.stTabs [data-baseweb="tab"] { background: #ffffff; border: 2px solid #e2e8f0; border-radius: 10px; padding: 10px 20px; color: #475569; font-weight: 600; font-size: 0.88rem; }
.stTabs [data-baseweb="tab"]:hover { border-color: #1e3a8a; color: #1e3a8a; }
.stTabs [aria-selected="true"] { background: #1e3a8a !important; color: #ffffff !important; border-color: #1e3a8a !important; }
.stTabs [data-baseweb="tab-highlight"] { display: none; }
.stTabs [data-baseweb="tab-border"] { display: none; }
</style>
""", unsafe_allow_html=True)

VALID_BARANGAYS = {"San Andres", "Consuelo", "Imelda", "Bun.Brook", "San Teodoro"}
VALID_VARIETIES = {"RRIM 600", "PB 280", "PB 260", "GT 1", "Other / unspecified"}
BARANGAY_ALIASES = {
    "bun.brrook": "Bun.Brook", "bunbrook": "Bun.Brook", "bun.brook": "Bun.Brook", "bunawan brook": "Bun.Brook", "bun brook": "Bun.Brook",
    "santeodoro": "San Teodoro", "san teodoro": "San Teodoro",
    "sanandres": "San Andres", "san andres": "San Andres",
    "consuelo": "Consuelo", "imelda": "Imelda",
}

def _clean_text(val):
    if pd.isna(val): return None
    s = str(val).strip()
    s = " ".join(s.split())
    s = "".join(ch for ch in s if ch.isprintable())
    if s == "" or s.lower() in {"nan", "none", "n/a", "/", "-"}: return None
    return s

def _clean_tick(val):
    if pd.isna(val): return None
    s = str(val).strip()
    if s == "/" or s.lower() in {"yes", "y", "x"}: return "yes"
    return _clean_text(val)

def _clean_number(val):
    if pd.isna(val): return np.nan
    if isinstance(val, (int, float, np.integer, np.floating)): return float(val)
    s = str(val).replace(",", "").strip()
    if s == "" or s.lower() in {"nan", "none", "/", "-"}: return np.nan
    try: return float(s)
    except ValueError: return np.nan

def _normalize_barangay(name):
    if name is None: return None
    key = name.strip().lower().replace("  ", " ")
    if key in BARANGAY_ALIASES: return BARANGAY_ALIASES[key]
    return BARANGAY_ALIASES.get(key.replace(" ", "").replace(".", ""), name.strip())

def _normalize_variety(name):
    if name is None:
        return "Unknown"
    s = " ".join(str(name).strip().split())
    if not s or s.lower() in {"nan", "none", "n/a", "/", "-"}:
        return "Unknown"

    # Normalize known varieties while retaining other labels found in the workbook.
    known = {
        "rrim600": "RRIM 600",
        "pb280": "PB 280",
        "pb260": "PB 260",
        "gt1": "GT 1",
        "other/unspecified": "Other / unspecified",
    }
    key = s.lower().replace(" ", "")
    return known.get(key, s)

def make_farmer_key(last, first, middle):
    """Create a normalized name key for deduplicating farmer names across years.
    This is a name-based match, not a government-issued unique farmer ID.
    """
    parts = []
    for value in (last, first, middle):
        cleaned = _clean_text(value)
        parts.append(cleaned.casefold() if cleaned else "")
    key = re.sub(r"[^a-z0-9]+", " ", " ".join(parts))
    key = " ".join(key.split())
    return key if key else None


def extract_period_from_row(row):
    """Extract either a month/year period or an annual year from a worksheet row."""
    for col in row:
        if pd.isna(col):
            continue
        if isinstance(col, (pd.Timestamp, datetime.datetime)):
            return col.strftime("%B %Y")

        text = str(col).strip()

        # Handles labels such as: Period (As of) : 2021
        year_match = re.search(r"\b(20\d{2})\b", text)
        if year_match and ("period" in text.lower() or text.strip() == year_match.group(1)):
            return year_match.group(1)

        month_match = re.search(
            r"(January|February|March|April|May|June|July|August|September|October|November|December)\s*\d{4}",
            text, re.IGNORECASE
        )
        if month_match:
            return month_match.group(0).title()

        abbr_match = re.search(
            r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[\s-]*\d{4}",
            text, re.IGNORECASE
        )
        if abbr_match:
            return abbr_match.group(0).title()

    return None


def parse_excel(upload):
    """Read the Bunawan rubber-production workbook and similarly structured Excel files."""
    xls = pd.ExcelFile(upload)
    rows = []

    # Column positions in the supplied 2021-2025 workbook.
    # The workbook uses two header rows and merged cells, so fixed positions are
    # more reliable than matching the top-level merged header labels.
    col = {
        "last": 2,
        "first": 3,
        "middle": 4,
        "farm_barangay": 7,
        "variety": 10,
        "no_of_trees": 13,
        "annual_volume": 15,
        "intercrop": 17,
        "monocrop": 18,
        "cropping_density": 20,
    }

    for sheet in xls.sheet_names:
        raw = pd.read_excel(xls, sheet_name=sheet, header=None)

        # The year is stated in row 4 as "Period (As of): YYYY". Use the
        # sheet name as a fallback for annual worksheets.
        period = None
        for _, header_row in raw.head(10).iterrows():
            period = extract_period_from_row(header_row)
            if period:
                break
        if not period:
            sheet_year = re.search(r"\b(20\d{2})\b", str(sheet))
            if sheet_year:
                period = sheet_year.group(1)

        if not period:
            continue

        # Records begin below the two-row column header (normally row 7).
        for _, row in raw.iterrows():
            if len(row) == 0 or pd.isna(row.iloc[0]):
                continue

            # Data rows are numbered in column 0. Ignore titles and headers.
            try:
                record_number = float(str(row.iloc[0]).strip())
            except (TypeError, ValueError):
                continue
            if not record_number.is_integer():
                continue

            def get_value(index):
                return row.iloc[index] if index < len(row) else None

            brgy_raw = _clean_text(get_value(col["farm_barangay"]))
            brgy = _normalize_barangay(brgy_raw) if brgy_raw else None

            # Some sheets have inconsistent/blank farm-address cells. Search
            # the row for a recognized barangay if the expected cell is unusable.
            if brgy not in VALID_BARANGAYS:
                brgy = None
                for value in row:
                    cleaned = _clean_text(value)
                    if cleaned:
                        candidate = _normalize_barangay(cleaned)
                        if candidate in VALID_BARANGAYS:
                            brgy = candidate
                            break

            last = _clean_text(get_value(col["last"]))
            first = _clean_text(get_value(col["first"]))
            middle = _clean_text(get_value(col["middle"]))

            # Exclude the explicitly illustrative row in the 2021 workbook.
            name_text = " ".join(x for x in (last, first, middle) if x).casefold()
            if "sample record" in name_text or "not a real farmer" in name_text:
                continue

            # Column 15 is Annual Volume of Production.
            # Column 24 is Buyer Volume and is a separate measure.
            market_volume = _clean_number(get_value(24))
            if pd.isna(market_volume):
                market_volume = _clean_number(get_value(23))

            rows.append({
                "period": period,
                "record_number": record_number,
                "last": last,
                "first": first,
                "middle": middle,
                "farm_barangay": brgy if brgy else "Unknown",
                "variety": _clean_text(get_value(col["variety"])),
                "no_of_trees": _clean_number(get_value(col["no_of_trees"])),
                "annual_volume": _clean_number(get_value(col["annual_volume"])),
                "intercrop": _clean_tick(get_value(col["intercrop"])),
                "monocrop": _clean_tick(get_value(col["monocrop"])),
                "cropping_density": _clean_number(get_value(col["cropping_density"])),
                "market_volume": market_volume,
            })

    columns = [
        "period", "last", "first", "middle", "farm_barangay", "variety",
        "no_of_trees", "annual_volume", "intercrop", "monocrop",
        "cropping_density", "market_volume"
    ]
    return pd.DataFrame(rows, columns=columns)

def parse_csv(upload):
    df = pd.read_csv(upload, dtype=str, keep_default_na=False)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    rename_map = {
        "last_name": "last", "given_name": "first", "middle_name": "middle", "barangay": "farm_barangay",
        "farm_address": "farm_barangay", "trees": "no_of_trees", "tree_count": "no_of_trees",
        "volume": "market_volume", "density": "cropping_density", "intercrop_flag": "intercrop", "monocrop_flag": "monocrop",
    }
    df = df.rename(columns=rename_map)
    for col in ["no_of_trees", "annual_volume", "cropping_density", "market_volume"]:
        df[col] = df[col].apply(_clean_number) if col in df.columns else np.nan
    for col in ["intercrop", "monocrop"]:
        df[col] = df[col].apply(_clean_tick) if col in df.columns else None
    return df

def clean_data(df):
    required_cols = [
        "period", "last", "first", "middle", "farm_barangay", "variety",
        "no_of_trees", "annual_volume", "intercrop", "monocrop",
        "cropping_density", "market_volume"
    ]
    for col in required_cols:
        if col not in df.columns:
            df[col] = None

    for col in ["last", "first", "middle", "farm_barangay", "variety"]:
        df[col] = df[col].apply(_clean_text)

    # Exclude only rows explicitly marked as illustrative sample data.
    full_name = (
        df["last"].fillna("") + " " +
        df["first"].fillna("") + " " +
        df["middle"].fillna("")
    ).str.casefold()
    sample_mask = full_name.str.contains(
        r"sample record|not a real farmer", regex=True, na=False
    )
    n_sample_excluded = int(sample_mask.sum())
    df = df.loc[~sample_mask].copy()

    # Do not discard a real farm record just because its barangay or tree
    # count is missing. Keep it in the record tally and label missing values.
    df["farm_barangay"] = df["farm_barangay"].apply(_normalize_barangay)
    df["farm_barangay"] = df["farm_barangay"].where(
        df["farm_barangay"].isin(VALID_BARANGAYS), "Unknown"
    )
    df["variety"] = df["variety"].apply(_normalize_variety)

    n_missing_barangay = int((df["farm_barangay"] == "Unknown").sum())
    n_missing_trees = int(df["no_of_trees"].isna().sum())
    n_missing_annual_volume = int(df["annual_volume"].isna().sum())
    n_missing_buyer_volume = int(df["market_volume"].isna().sum())

    df = df.reset_index(drop=True)
    df["farmer_name"] = (
        df["last"].fillna("") + ", " +
        df["first"].fillna("") + " " +
        df["middle"].fillna("")
    ).str.replace(r"\s+", " ", regex=True).str.strip(", ")

    df["farmer_key"] = [
        make_farmer_key(last, first, middle)
        for last, first, middle in zip(df["last"], df["first"], df["middle"])
    ]

    # Keep the two workbook volume fields separate:
    # annual_volume = Annual Volume of Production (kg)
    # market_volume = Buyer Volume (kg)
    df["production_kg"] = df["annual_volume"]
    df["buyer_volume_kg"] = df["market_volume"]

    df["cropping_system"] = np.where(
        df["monocrop"].notna(), "Monocrop",
        np.where(df["intercrop"].notna(), "Intercrop", "Unknown")
    )

    period_text = df["period"].astype(str).str.strip()
    annual_mask = period_text.str.fullmatch(r"20\d{2}", na=False)
    df["period_date"] = pd.to_datetime(
        period_text, format="%B %Y", errors="coerce"
    )
    df.loc[annual_mask, "period_date"] = pd.to_datetime(
        period_text.loc[annual_mask], format="%Y", errors="coerce"
    )
    remaining = df["period_date"].isna()
    if remaining.any():
        df.loc[remaining, "period_date"] = pd.to_datetime(
            period_text.loc[remaining], errors="coerce"
        )

    quality = {
        "kept": len(df),
        "sample_excluded": n_sample_excluded,
        "missing_barangay": n_missing_barangay,
        "missing_trees": n_missing_trees,
        "missing_annual_volume": n_missing_annual_volume,
        "missing_buyer_volume": n_missing_buyer_volume,
    }
    return df, quality

def build_features(frame):
    """Prepare farm-level predictors without treating missing density as zero.

    Numeric predictors are median-imputed with missingness indicators.
    Nominal predictors are most-frequent-imputed and one-hot encoded.
    """
    f = frame.dropna(subset=["production_kg", "no_of_trees"]).copy()
    f = f[f["production_kg"] > 0]
    if len(f) < 5:
        return f, None, None
    feature_cols = ["no_of_trees", "cropping_density", "variety", "farm_barangay", "cropping_system"]
    X = f[feature_cols].copy()
    X["variety"] = X["variety"].fillna("Unknown").astype(str)
    X["farm_barangay"] = X["farm_barangay"].fillna("Unknown").astype(str)
    X["cropping_system"] = X["cropping_system"].fillna("Unknown").astype(str)
    return f, X, f["production_kg"].astype(float).values


def make_model_pipeline(estimator):
    numeric_features = ["no_of_trees", "cropping_density"]
    categorical_features = ["variety", "farm_barangay", "cropping_system"]
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True))
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipe, numeric_features),
        ("categorical", categorical_pipe, categorical_features),
    ], remainder="drop")
    return Pipeline([("preprocessor", preprocessor), ("model", estimator)])

def compute_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    mask = y_true > 0
    mape = float(mean_absolute_percentage_error(y_true[mask], y_pred[mask]) * 100) if mask.sum() > 0 else np.nan
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 else np.nan
    return {"RMSE": rmse, "MAE": mae, "MAPE (%)": mape, "R2": r2, "MAPE_n": int(mask.sum())}

def forecast_all_methods(values, periods):
    vals, n = np.asarray(values, dtype=float), len(values)
    last, results = float(vals[-1]), {}
    results["Naive (last value)"] = last
    results["Mean of observed periods"] = float(vals.mean())
    results["Growth-rate extrapolation"] = float(vals[-1] * (vals[-1] / vals[-2])) if n >= 2 and vals[-2] > 0 else np.nan
    if n >= 2:
        lr = LinearRegression().fit(np.arange(n).reshape(-1, 1), vals)
        results["Linear trend (TAF)"] = float(lr.predict([[n]])[0])
    else: results["Linear trend (TAF)"] = np.nan
    try:
        am = ARIMA(vals, order=(0, 1, 0)).fit()
        results["ARIMA (0,1,0)"] = float(am.forecast(steps=1)[0])
    except Exception: results["ARIMA (0,1,0)"] = last
    return results

def style_plot(fig, height=400):
    fig.update_layout(
        height=height, plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family="Plus Jakarta Sans", color="#0f172a", size=12),
        margin=dict(l=20, r=20, t=70, b=20), title=dict(y=0.95, x=0.5, xanchor="center", yanchor="top"),
        xaxis=dict(gridcolor="#e2e8f0", linecolor="#e2e8f0"), yaxis=dict(gridcolor="#e2e8f0", linecolor="#e2e8f0"),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    return fig

C_PRIMARY, C_ACCENT, C_TERTIARY = "#1e3a8a", "#d97706", "#0ea5e9"

st.sidebar.markdown("""<div style="padding: 4px 0 18px 0;"><p class="sidebar-title">Rubber Production</p><p class="sidebar-sub">Bunawan, Agusan del Sur</p></div>""", unsafe_allow_html=True)
uploaded = st.sidebar.file_uploader("Upload dataset (CSV or Excel)", type=["csv", "xlsx", "xls"])

if uploaded is not None:
    try: 
        raw = parse_csv(uploaded) if uploaded.name.lower().endswith(".csv") else parse_excel(uploaded)
    except Exception as exc: 
        st.error(f"Could not read the uploaded file: {exc}")
        st.stop()
else:
    st.info("Please upload a dataset in the sidebar to view the analysis.")
    st.stop()

df, quality = clean_data(raw)
if len(df) == 0:
    st.error("No usable records were found after cleaning the uploaded file.")
    st.write("Rows read by the Excel/CSV parser:", len(raw))
    st.write("Detected columns:", list(raw.columns))
    st.info(
        "For the supplied workbook, check that the year is in the sheet header, "
        "farm barangay is in column H, and number of trees is in column N."
    )
    st.stop()

st.sidebar.markdown("---")

periods_all = df.dropna(subset=["period_date"]).sort_values("period_date")["period"].unique().tolist()
barangays_all = sorted(df["farm_barangay"].dropna().unique())
varieties_all = sorted(df["variety"].dropna().unique())

sel_periods = st.sidebar.multiselect("Period", periods_all, default=periods_all)
sel_barangays = st.sidebar.multiselect("Barangay", barangays_all, default=barangays_all)
sel_varieties = st.sidebar.multiselect("Variety", varieties_all, default=varieties_all)

d = df[df["period"].isin(sel_periods) & df["farm_barangay"].isin(sel_barangays) & df["variety"].isin(sel_varieties)].copy()
if len(d) == 0: 
    st.warning("No records match the current filters.")
    st.stop()

tabs = st.tabs(["Production Profile", "Trends", "Variable Relationships", "Model Accuracy", "Forecast"])

with tabs[0]:
    n_records = int(len(d))
    n_farmers = int(len(d))  # count of farm records; not a deduplicated person count
    n_with_annual_volume = int(d["production_kg"].notna().sum())
    n_with_buyer_volume = int(d["buyer_volume_kg"].notna().sum())
    total_trees = int(d["no_of_trees"].sum(skipna=True))
    total_prod = float(d["production_kg"].sum(skipna=True))
    total_buyer_volume = float(d["buyer_volume_kg"].sum(skipna=True))
    avg_per_record = total_prod / n_records if n_records > 0 else np.nan
    avg_per_recorded = float(d["production_kg"].mean(skipna=True)) if n_with_annual_volume > 0 else np.nan

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.markdown(f"<div class='metric-card'><div class='metric-label'>Farm records</div><div class='metric-value'>{n_records:,}</div><div class='metric-sub'>records in the uploaded DA workbook</div></div>", unsafe_allow_html=True)
    c2.markdown(f"<div class='metric-card'><div class='metric-label'>Total trees</div><div class='metric-value'>{total_trees:,}</div><div class='metric-sub'>sum of recorded tree counts</div></div>", unsafe_allow_html=True)
    c3.markdown(f"<div class='metric-card'><div class='metric-label'>Annual production</div><div class='metric-value'>{total_prod:,.0f} kg</div><div class='metric-sub'>{n_with_annual_volume} records with annual production</div></div>", unsafe_allow_html=True)
    c4.markdown(f"<div class='metric-card'><div class='metric-label'>Buyer volume</div><div class='metric-value'>{total_buyer_volume:,.0f} kg</div><div class='metric-sub'>{n_with_buyer_volume} records with buyer volume</div></div>", unsafe_allow_html=True)
    c5.markdown(f"<div class='metric-card'><div class='metric-label'>Average annual production / record</div><div class='metric-value'>{avg_per_record:,.1f} kg</div><div class='metric-sub'>annual production / farm record</div></div>", unsafe_allow_html=True)

    st.markdown(
        f"<div class='quality'>Record audit: {n_records:,} annual farm records retained; "
        f"{quality['sample_excluded']} explicitly marked illustrative sample row(s) excluded. "
        f"Missing barangay: {quality['missing_barangay']}; missing tree count: {quality['missing_trees']}; "
        f"missing Annual Volume of Production: {quality['missing_annual_volume']}; "
        f"missing Buyer Volume: {quality['missing_buyer_volume']}. "
        f"Counts represent farm records in the supplied workbook; repeated names are not used to infer unique-person counts. "
        f"Annual production and Buyer Volume are reported separately and are not added together.</div>",
        unsafe_allow_html=True
    )

    yearly = d.groupby("period", as_index=False).agg(
        records=("period", "size"),
        farmers=("period", "size"),
        annual_volume_entries=("production_kg", "count"),
        annual_production_kg=("production_kg", lambda s: s.sum(min_count=1)),
        buyer_volume_entries=("buyer_volume_kg", "count"),
        buyer_volume_kg=("buyer_volume_kg", lambda s: s.sum(min_count=1)),
        period_date=("period_date", "first")
    ).sort_values("period_date")
    st.markdown("### Annual farm-record tally")
    st.dataframe(
        yearly.drop(columns=["period_date"]).rename(columns={
            "period": "Year / period",
            "records": "Annual farm records",
            "farmers": "Farm records",
            "annual_volume_entries": "Annual-production entries",
            "annual_production_kg": "Annual production (kg)",
            "buyer_volume_entries": "Buyer-volume entries",
            "buyer_volume_kg": "Buyer volume (kg)"
        }).style.format({
            "Annual production (kg)": "{:,.0f}",
            "Buyer volume (kg)": "{:,.0f}"
        }, na_rep="Not recorded"),
        use_container_width=True, hide_index=True
    )
    st.caption("Counts represent annual farm records in each worksheet. The dashboard does not infer unique individuals by matching names across years.")

    col1, col2 = st.columns([1.3, 1])
    with col1:
        p_agg = d.groupby("period", as_index=False).agg(production=("production_kg", lambda s: s.sum(min_count=1)), farmers=("period", "size"), period_date=("period_date", "first")).sort_values("period_date")
        fig = px.bar(p_agg, x="period", y="production", text_auto=".2s", color_discrete_sequence=[C_PRIMARY])
        fig.update_traces(textposition="outside"); fig.update_layout(title="Total production per period", xaxis_title="", yaxis_title="Production (kg)")
        st.plotly_chart(style_plot(fig), use_container_width=True)
    with col2:
        var_counts = d[d["variety"] != "Unknown"]["variety"].value_counts().reset_index(); var_counts.columns = ["variety", "count"]
        if len(var_counts) > 0:
            fig = px.pie(var_counts, names="variety", values="count", hole=0.55, color_discrete_sequence=[C_PRIMARY, C_ACCENT, C_TERTIARY])
            fig.update_layout(title="Farm-record distribution by variety"); st.plotly_chart(style_plot(fig), use_container_width=True)

    b_agg = d.groupby("farm_barangay", as_index=False).agg(production=("production_kg", lambda s: s.sum(min_count=1)), farmers=("period", "size")).sort_values("production", ascending=False)
    fig = px.bar(b_agg, x="farm_barangay", y="production", color="production", color_continuous_scale=["#dbeafe", C_PRIMARY, "#1e293b"], text_auto=".2s")
    fig.update_layout(title="Production per barangay", xaxis_title="", yaxis_title="Production (kg)", coloraxis_showscale=False)
    st.plotly_chart(style_plot(fig), use_container_width=True)
    if len(b_agg) > 0:
        top = b_agg.iloc[0]; st.markdown(f"<div class='note'>Highest producing barangay is <b>{top['farm_barangay']}</b> with {top['production']:,.0f} kg from {int(top['farmers'])} farmer records.</div>", unsafe_allow_html=True)

with tabs[1]:
    p_agg = d.groupby("period", as_index=False).agg(
        production=("production_kg", lambda s: s.sum(min_count=1)),
        trees=("no_of_trees", "sum"), records=("period", "size"),
        period_date=("period_date", "first")
    ).sort_values("period_date")
    p_agg["average_per_record"] = p_agg["production"] / p_agg["records"]
    year_labels = p_agg["period"].astype(str).tolist()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=year_labels, y=p_agg["production"], mode="lines+markers+text",
        text=p_agg["production"].map(lambda v: f"{v:,.0f}" if pd.notna(v) else "Not recorded"),
        textposition="top center", line=dict(color=C_PRIMARY, width=3), marker=dict(size=12, color=C_ACCENT),
        fill="tozeroy", fillcolor="rgba(30,58,138,0.10)", name="Annual production"))
    fig.update_layout(title="Annual production by year", xaxis_title="Year", yaxis_title="Annual production (kg)",
        xaxis=dict(type="category", categoryorder="array", categoryarray=year_labels))
    st.plotly_chart(style_plot(fig, height=360), use_container_width=True)

    fig_avg = px.bar(p_agg, x=p_agg["period"].astype(str), y="average_per_record", text_auto=".2f",
        color_discrete_sequence=[C_TERTIARY])
    fig_avg.update_layout(title="Average annual production per farm record", xaxis_title="Year",
        yaxis_title="Average production per farm record (kg)", xaxis=dict(type="category", categoryorder="array", categoryarray=year_labels))
    st.plotly_chart(style_plot(fig_avg, height=340), use_container_width=True)

    if len(p_agg) >= 2 and p_agg["production"].notna().all():
        first_v, last_v = p_agg["production"].iloc[0], p_agg["production"].iloc[-1]
        pct = ((last_v - first_v) / first_v * 100) if first_v > 0 else np.nan
        direction = "increase" if pct > 0 else ("decrease" if pct < 0 else "no change")
        record_change = int(p_agg["records"].iloc[-1]) - int(p_agg["records"].iloc[0])
        st.markdown(f"<div class='note'>Aggregate annual production shows a {direction} of {abs(pct):.1f}% from {p_agg['period'].iloc[0]} to {p_agg['period'].iloc[-1]}. However, the number of farm records changed from {int(p_agg['records'].iloc[0])} to {int(p_agg['records'].iloc[-1])} (a difference of {record_change:+,}). Therefore, changes in annual totals should be interpreted alongside the number of records and the average production per record. Five annual observations do not establish a reliable seasonal pattern or long-term trend.</div>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        cs = d.groupby("cropping_system", as_index=False).agg(production=("production_kg", lambda s: s.sum(min_count=1)), records=("period", "size"))
        if len(cs) == 1:
            only = cs.iloc[0]
            st.markdown(f"<div class='quality'><b>Cropping system:</b> All {int(only['records']):,} selected farm records are classified as {only['cropping_system']}. No cropping-system comparison is possible in this dataset.</div>", unsafe_allow_html=True)
        else:
            fig = px.bar(cs, x="cropping_system", y="production", color="cropping_system", color_discrete_map={"Monocrop": C_PRIMARY, "Intercrop": C_ACCENT, "Unknown": "#94a3b8"})
            fig.update_layout(title="Production by cropping system", xaxis_title="", yaxis_title="Production (kg)", showlegend=False)
            st.plotly_chart(style_plot(fig, height=340), use_container_width=True)
    with col2:
        sc = d.dropna(subset=["no_of_trees", "production_kg"])
        if len(sc) > 0:
            fig = px.scatter(sc, x="no_of_trees", y="production_kg", color="period", color_discrete_sequence=px.colors.qualitative.Prism, opacity=0.7)
            fig.update_layout(title="Trees vs production", xaxis_title="Number of trees", yaxis_title="Production (kg)")
            st.plotly_chart(style_plot(fig, height=340), use_container_width=True)

    top10 = d.groupby("farm_barangay", as_index=False)["production_kg"].sum(min_count=1).sort_values("production_kg", ascending=False).head(10)
    fig = px.bar(top10, x="production_kg", y="farm_barangay", orientation="h", color="production_kg", color_continuous_scale=["#dbeafe", C_PRIMARY, "#1e293b"])
    fig.update_layout(title="Top barangays by production", xaxis_title="Production (kg)", yaxis_title="", coloraxis_showscale=False, yaxis=dict(autorange="reversed"))
    st.plotly_chart(style_plot(fig, height=400), use_container_width=True)

with tabs[2]:
    st.markdown("### Production by variety")
    var_agg = d.groupby("variety", as_index=False).agg(production=("production_kg", lambda s: s.sum(min_count=1)), farmers=("period", "size"), avg_production_per_record=("production_kg", "mean")).sort_values("production", ascending=False)
    st.dataframe(var_agg.rename(columns={"variety": "Variety", "production": "Total production (kg)", "farmers": "Farm records", "avg_production_per_record": "Average production per farm record (kg)"}).style.format({"Total production (kg)": "{:,.0f}", "Average production per farm record (kg)": "{:,.1f}"}), use_container_width=True, hide_index=True)

    st.markdown("### Production by cropping system")
    cs_agg = d.groupby("cropping_system", as_index=False).agg(production=("production_kg", lambda s: s.sum(min_count=1)), farmers=("period", "size"), avg_production_per_record=("production_kg", "mean"))
    st.dataframe(cs_agg.rename(columns={"cropping_system": "Cropping system", "production": "Total production (kg)", "farmers": "Farm records", "avg_production_per_record": "Average production per farm record (kg)"}).style.format({"Total production (kg)": "{:,.0f}", "Average production per farm record (kg)": "{:,.1f}"}), use_container_width=True, hide_index=True)

    st.markdown("### Production by barangay")
    brgy_agg = d.groupby("farm_barangay", as_index=False).agg(production=("production_kg", lambda s: s.sum(min_count=1)), farmers=("period", "size"), avg_production_per_record=("production_kg", "mean")).sort_values("production", ascending=False)
    st.dataframe(brgy_agg.rename(columns={"farm_barangay": "Barangay", "production": "Total production (kg)", "farmers": "Farm records", "avg_production_per_record": "Average production per farm record (kg)"}).style.format({"Total production (kg)": "{:,.0f}", "Average production per farm record (kg)": "{:,.1f}"}), use_container_width=True, hide_index=True)

    tree_corr_frame = d.dropna(subset=["no_of_trees", "production_kg"])
    density_corr_frame = d.dropna(subset=["cropping_density", "production_kg"])
    corr_trees = tree_corr_frame["no_of_trees"].corr(tree_corr_frame["production_kg"]) if len(tree_corr_frame) > 2 else np.nan
    corr_dens = density_corr_frame["cropping_density"].corr(density_corr_frame["production_kg"]) if len(density_corr_frame) > 2 else np.nan
    st.markdown(f"<div class='note'>Pearson correlation between number of trees and annual production: <b>{corr_trees:.3f}</b> (n = {len(tree_corr_frame)} records). Pearson correlation between cropping density and annual production: <b>{corr_dens:.3f}</b> (n = {len(density_corr_frame)} records). Each correlation uses its own available complete cases; missing cropping density does not remove a record from the tree-count correlation. Correlation does not establish causation.</div>", unsafe_allow_html=True)

    crosstab = pd.crosstab(d["farm_barangay"], d["cropping_system"])
    if crosstab.size > 0:
        st.markdown("### Barangay by cropping system"); st.dataframe(crosstab, use_container_width=True)

with tabs[3]:
    feat, X, y = build_features(d)
    if X is None or len(feat) < 10: st.warning("Not enough records after filtering to fit the models."); st.stop()

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    rf_pipeline = make_model_pipeline(RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1))
    lr_pipeline = make_model_pipeline(LinearRegression())
    rf_pred = cross_val_predict(rf_pipeline, X, y, cv=kf)
    rf_m = compute_metrics(y, rf_pred)
    lr_pred = cross_val_predict(lr_pipeline, X, y, cv=kf)
    lr_m = compute_metrics(y, lr_pred)

    # Additional validation designs: chronological holdout and farmer-name grouped CV.
    # These are supplemental checks; the original shuffled 5-fold metrics above remain unchanged.
    feat_dates = pd.to_datetime(feat["period_date"], errors="coerce")
    valid_dates = feat_dates.notna()
    chronological_rows = None
    chronological_results = []
    if valid_dates.sum() > 0:
        latest_date = feat_dates[valid_dates].max()
        train_mask = valid_dates & (feat_dates < latest_date)
        test_mask = valid_dates & (feat_dates == latest_date)
        if train_mask.sum() >= 5 and test_mask.sum() >= 2:
            chronological_rows = {
                "train_mask": train_mask.to_numpy(),
                "test_mask": test_mask.to_numpy(),
                "train_label": str(feat.loc[train_mask, "period"].iloc[0]) + " to " + str(feat.loc[train_mask, "period"].iloc[-1]),
                "test_label": str(feat.loc[test_mask, "period"].iloc[0]),
            }
            for model_name, estimator in [
                ("Random Forest", RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)),
                ("Linear Regression", LinearRegression()),
            ]:
                chronological_pipeline = make_model_pipeline(estimator)
                chronological_pipeline.fit(X.loc[train_mask], y[train_mask])
                chronological_prediction = chronological_pipeline.predict(X.loc[test_mask])
                chronological_metric = compute_metrics(y[test_mask], chronological_prediction)
                chronological_results.append({
                    "Validation": "Chronological holdout",
                    "Model": model_name,
                    "Training period": chronological_rows["train_label"],
                    "Test period": chronological_rows["test_label"],
                    "Training records": int(train_mask.sum()),
                    "Test records": int(test_mask.sum()),
                    **{k: chronological_metric[k] for k in ["RMSE", "MAE", "MAPE (%)", "R2"]},
                })

    grouped_results = []
    group_keys = feat["farmer_key"].fillna(pd.Series([f"unknown_row_{i}" for i in range(len(feat))], index=feat.index)).astype(str)
    n_groups = int(group_keys.nunique())
    if n_groups >= 5:
        grouped_cv = GroupKFold(n_splits=5)
        for model_name, estimator in [
            ("Random Forest", RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)),
            ("Linear Regression", LinearRegression()),
        ]:
            grouped_pipeline = make_model_pipeline(estimator)
            grouped_prediction = cross_val_predict(grouped_pipeline, X, y, cv=grouped_cv, groups=group_keys)
            grouped_metric = compute_metrics(y, grouped_prediction)
            grouped_results.append({
                "Validation": "5-fold farmer-name grouped CV",
                "Model": model_name,
                "Groups": n_groups,
                "Records": len(feat),
                **{k: grouped_metric[k] for k in ["RMSE", "MAE", "MAPE (%)", "R2"]},
            })

    period_series = d.groupby("period", as_index=False).agg(production_kg=("production_kg", lambda s: s.sum(min_count=1)), period_date=("period_date", "first")).dropna(subset=["production_kg"]).sort_values("period_date")
    arima_m = {"RMSE": np.nan, "MAE": np.nan, "MAPE (%)": np.nan, "R2": np.nan, "MAPE_n": 0}
    # Evaluate ARIMA using one-step-ahead predictions only. The first observed
    # year is used to initialize the model and is not scored as a prediction.
    arima_actual, arima_pred = [], []
    annual_values = period_series["production_kg"].astype(float).to_numpy()
    if len(annual_values) >= 2:
        for i in range(1, len(annual_values)):
            try:
                expanding_model = ARIMA(annual_values[:i], order=(0, 1, 0)).fit()
                one_step = float(expanding_model.forecast(steps=1)[0])
                arima_actual.append(float(annual_values[i]))
                arima_pred.append(one_step)
            except Exception:
                continue
        if len(arima_actual) >= 1:
            arima_m = compute_metrics(arima_actual, arima_pred)
            # R² is not reported for fewer than three out-of-sample predictions.
            if len(arima_actual) < 3:
                arima_m["R2"] = np.nan

    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(f"<div class='metric-card'><div class='metric-label'>RMSE</div><div class='metric-value'>{rf_m['RMSE']:,.2f}</div><div class='metric-sub'>Random Forest</div></div>", unsafe_allow_html=True)
    m2.markdown(f"<div class='metric-card'><div class='metric-label'>MAE</div><div class='metric-value'>{rf_m['MAE']:,.2f}</div><div class='metric-sub'>Random Forest</div></div>", unsafe_allow_html=True)
    m3.markdown(f"<div class='metric-card'><div class='metric-label'>MAPE</div><div class='metric-value'>{rf_m['MAPE (%)']:,.2f}%</div><div class='metric-sub'>on {rf_m['MAPE_n']} non-zero rows</div></div>", unsafe_allow_html=True)
    m4.markdown(f"<div class='metric-card'><div class='metric-label'>R2</div><div class='metric-value'>{rf_m['R2']:.3f}</div><div class='metric-sub'>Random Forest</div></div>", unsafe_allow_html=True)

    metrics_df = pd.DataFrame([
        {"Model": "Random Forest", **{k: rf_m[k] for k in ["RMSE", "MAE", "MAPE (%)", "R2"]}},
        {"Model": "Linear Regression", **{k: lr_m[k] for k in ["RMSE", "MAE", "MAPE (%)", "R2"]}},
        {"Model": "ARIMA (0,1,0)", **{k: arima_m[k] for k in ["RMSE", "MAE", "MAPE (%)", "R2"]}},
    ])
    st.markdown("### Farm-level performance summary")
    farm_summary = metrics_df[metrics_df["Model"].isin(["Random Forest", "Linear Regression"])].copy()
    farm_summary.insert(1, "Evaluation records", len(feat))
    st.dataframe(farm_summary.style.format({"RMSE": "{:,.2f}", "MAE": "{:,.2f}", "MAPE (%)": "{:,.2f}", "R2": "{:.3f}"}), use_container_width=True, hide_index=True)

    st.markdown("### Additional validation checks")
    st.caption("The original shuffled 5-fold cross-validation results above are retained unchanged. The checks below test different generalization scenarios and should be interpreted separately.")
    if chronological_results:
        st.markdown("#### Chronological holdout (earlier years → latest year)")
        chronological_df = pd.DataFrame(chronological_results)
        st.dataframe(chronological_df.style.format({"RMSE": "{:,.2f}", "MAE": "{:,.2f}", "MAPE (%)": "{:,.2f}", "R2": "{:.3f}"}), use_container_width=True, hide_index=True)
        st.info(
            f"Chronological test: trained on {chronological_rows['train_label']} "
            f"({int(chronological_rows['train_mask'].sum())} records) and tested on "
            f"{chronological_rows['test_label']} ({int(chronological_rows['test_mask'].sum())} records). "
            "This is a more realistic check of later-year performance, but it is still a single holdout year."
        )
    else:
        st.warning("Chronological holdout was not calculated: there are not enough dated training or latest-period test records.")

    if grouped_results:
        st.markdown("#### Farmer-name grouped 5-fold cross-validation")
        grouped_df = pd.DataFrame(grouped_results)
        st.dataframe(grouped_df.style.format({"RMSE": "{:,.2f}", "MAE": "{:,.2f}", "MAPE (%)": "{:,.2f}", "R2": "{:.3f}"}), use_container_width=True, hide_index=True)
        st.caption(
            f"Records sharing the same normalized farmer name are kept in the same fold ({n_groups} distinct name keys). "
            "Names are only a matching proxy, not verified unique farmer IDs; spelling variants or different people with the same name may affect grouping."
        )
    else:
        st.warning("Farmer-name grouped validation requires at least five distinct farmer-name groups.")
    if len(period_series) < 5:
        st.warning(f"Annual Volume of Production is recorded for only {len(period_series)} year(s) in the uploaded workbook. ARIMA metrics are based only on one-step-ahead predictions from the available years and are exploratory. R² is withheld when fewer than three out-of-sample predictions are available.")

    st.markdown("#### Farm-level model metrics (5-fold cross-validation)")
    farm_metrics = metrics_df[metrics_df["Model"].isin(["Random Forest", "Linear Regression"])].melt(id_vars="Model", var_name="Metric", value_name="Value")
    for metric in ["RMSE", "MAE", "MAPE (%)", "R2"]:
        metric_data = farm_metrics[farm_metrics["Metric"] == metric]
        fig = px.bar(metric_data, x="Model", y="Value", color="Model", text_auto=".3f",
            color_discrete_map={"Random Forest": C_PRIMARY, "Linear Regression": C_TERTIARY})
        fig.update_layout(title=f"Farm-level {metric}", showlegend=False, xaxis_title="", yaxis_title=metric)
        st.plotly_chart(style_plot(fig, height=260), use_container_width=True)
    st.markdown("#### Annual-total time-series metric (expanding-window one-step-ahead evaluation)")
    if len(arima_actual) >= 1:
        st.dataframe(pd.DataFrame([{"Model": "ARIMA (0,1,0)", "Available annual observations": len(annual_values), "Scored annual predictions": len(arima_actual), **{k: arima_m[k] for k in ["RMSE", "MAE", "MAPE (%)", "R2"]}}]).style.format({"RMSE": "{:,.2f}", "MAE": "{:,.2f}", "MAPE (%)": "{:,.2f}", "R2": "{:.3f}"}), use_container_width=True, hide_index=True)
        st.caption("ARIMA is evaluated on annual totals, not individual farm records. Its errors are in kilograms of annual production and must not be ranked directly against farm-level model errors.")
    else:
        st.warning("ARIMA could not be evaluated from the available annual totals.")

    rf_full = make_model_pipeline(RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)).fit(X, y)
    transformed_names = rf_full.named_steps["preprocessor"].get_feature_names_out()
    transformed_importance = rf_full.named_steps["model"].feature_importances_
    grouped_importance = {"No. of trees": 0.0, "Cropping density": 0.0, "Variety": 0.0, "Barangay": 0.0, "Cropping system": 0.0}
    for feature_name, importance in zip(transformed_names, transformed_importance):
        if "no_of_trees" in feature_name:
            grouped_importance["No. of trees"] += float(importance)
        elif "cropping_density" in feature_name:
            grouped_importance["Cropping density"] += float(importance)
        elif "variety" in feature_name:
            grouped_importance["Variety"] += float(importance)
        elif "farm_barangay" in feature_name:
            grouped_importance["Barangay"] += float(importance)
        elif "cropping_system" in feature_name:
            grouped_importance["Cropping system"] += float(importance)
    imp = pd.DataFrame({"Feature": list(grouped_importance.keys()), "Importance": list(grouped_importance.values())}).sort_values("Importance", ascending=True)
    fig = px.bar(imp, x="Importance", y="Feature", orientation="h", color="Importance", color_continuous_scale=["#dbeafe", C_PRIMARY, "#1e293b"])
    fig.update_layout(title="Random Forest feature importance", coloraxis_showscale=False, yaxis_title=""); st.plotly_chart(style_plot(fig, height=340), use_container_width=True)

    density_missing = int(feat["cropping_density"].isna().sum())
    st.markdown(f"<div class='note'>Random Forest and Linear Regression use 5-fold cross-validation on {len(feat)} farm-level records. Numeric missing values are median-imputed with missingness indicators; nominal categories are most-frequent-imputed and one-hot encoded. Cropping density is missing in {density_missing} records. ARIMA uses expanding-window, one-step-ahead evaluation on {len(annual_values)} available annual totals ({len(arima_actual)} scored predictions); the time-series results are exploratory because the series contains only a few annual observations.</div>", unsafe_allow_html=True)
    # Sensitivity analysis: omit the single largest production observation for
    # this diagnostic only; retain it in the primary model and descriptive totals.
    max_row_index = feat["production_kg"].idxmax()
    X_sensitivity = X.drop(index=max_row_index)
    y_sensitivity = pd.Series(y, index=X.index).drop(index=max_row_index).to_numpy()
    if len(X_sensitivity) >= 10:
        sens_cv = KFold(n_splits=5, shuffle=True, random_state=42)
        sens_rf_pred = cross_val_predict(make_model_pipeline(RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)), X_sensitivity, y_sensitivity, cv=sens_cv)
        sens_lr_pred = cross_val_predict(make_model_pipeline(LinearRegression()), X_sensitivity, y_sensitivity, cv=sens_cv)
        sens_rf = compute_metrics(y_sensitivity, sens_rf_pred)
        sens_lr = compute_metrics(y_sensitivity, sens_lr_pred)
        largest_record = feat.loc[max_row_index]
        st.caption(f"Sensitivity check only: the largest production record ({largest_record['production_kg']:,.0f} kg; {largest_record['no_of_trees']:,.0f} trees) was omitted from this diagnostic, not from the primary analysis. Without it, RF RMSE/MAE/R² = {sens_rf['RMSE']:,.2f}/{sens_rf['MAE']:,.2f}/{sens_rf['R2']:.3f}; LR RMSE/MAE/R² = {sens_lr['RMSE']:,.2f}/{sens_lr['MAE']:,.2f}/{sens_lr['R2']:.3f}.")
    st.markdown("<div class='caveat'><b>Modeling caveat:</b> Random Forest and Linear Regression estimate farm-level production, whereas ARIMA forecasts annual totals. Their metrics use different units of analysis and sample sizes and should not be ranked as if they were directly comparable.</div>", unsafe_allow_html=True)

with tabs[4]:
    period_series = d.groupby("period", as_index=False).agg(production_kg=("production_kg", lambda s: s.sum(min_count=1)), period_date=("period_date", "first")).dropna(subset=["production_kg"]).sort_values("period_date").reset_index(drop=True)
    if len(period_series) < 2: st.warning("At least two periods with recorded Annual Volume of Production are required to produce an exploratory projection."); st.stop()
    if len(period_series) < 5:
        st.warning(f"Only {len(period_series)} annual production totals were found. Interpret projections cautiously. Buyer Volume is kept separate and is not substituted for annual production.")

    values = period_series["production_kg"].values
    periods = period_series["period"].tolist()
    last_value, last_period = float(values[-1]), periods[-1]
    method_results = forecast_all_methods(values, periods)

    st.markdown("### Projection by method")
    assumption_map = {
        "Naive (last value)": f"The next-period estimate equals the latest observed annual level ({last_period}); no trend or seasonality is assumed.",
        "Mean of observed periods": f"2026 estimate equals the mean of the {len(values)} available annual totals.",
        "Growth-rate extrapolation": "The latest observed annual percentage change is extended one period ahead.",
        "Linear trend (TAF)": f"A straight line fitted to the {len(values)} available annual totals is extrapolated one period ahead.",
        "ARIMA (0,1,0)": "The ARIMA (0,1,0) random-walk forecast equals the last observed value.",
    }
    rows = [{"Method": name, "Projection (kg)": val, "Assumption": assumption_map.get(name, "")} for name, val in method_results.items()]
    st.dataframe(pd.DataFrame(rows).style.format({"Projection (kg)": "{:,.0f}"}), use_container_width=True, hide_index=True)

    valid = [v for v in method_results.values() if not np.isnan(v)]
    if valid:
        st.markdown(f"<div class='note'>Time-series projections range from <b>{min(valid):,.0f} kg</b> to <b>{max(valid):,.0f} kg</b> across the five methods. The spread is the honest measure of uncertainty. Report the range, not a single point.</div>", unsafe_allow_html=True)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=periods, y=values, mode="lines+markers", name="Actual", line=dict(color=C_PRIMARY, width=4), marker=dict(size=14)))
    projection_colors = {"Naive (last value)": "#64748b", "Mean of observed periods": "#14b8a6", "Growth-rate extrapolation": "#8b5cf6", "Linear trend (TAF)": C_ACCENT, "ARIMA (0,1,0)": "#ef4444"}
    projection_dash = {"Naive (last value)": "longdash", "Mean of observed periods": "longdash", "Growth-rate extrapolation": "dashdot", "Linear trend (TAF)": "dash", "ARIMA (0,1,0)": "dot"}
    next_label = str(int(str(last_period)[:4]) + 1) if str(last_period)[:4].isdigit() else "Next year"
    for name, val in method_results.items():
        if np.isnan(val): continue
        fig.add_trace(go.Scatter(x=[last_period, next_label], y=[last_value, val], mode="lines+markers", name=name, line=dict(color=projection_colors[name], width=2, dash=projection_dash[name]), marker=dict(size=10)))
    fig.update_layout(title="Annual production and exploratory next-period projections", xaxis_title="Year", yaxis_title="Annual production (kg)", xaxis=dict(type="category"))
    st.plotly_chart(style_plot(fig, height=500), use_container_width=True)

    trend_val, growth_val, naive_val = method_results["Linear trend (TAF)"], method_results["Growth-rate extrapolation"], method_results["Naive (last value)"]
    c1, c2, c3 = st.columns(3)
    c1.markdown(f"<div class='metric-card'><div class='metric-label'>Trend (TAF)</div><div class='metric-value'>{max(0, trend_val):,.0f} kg</div><div class='metric-sub'>linear continuation</div></div>", unsafe_allow_html=True)
    if not np.isnan(growth_val): c2.markdown(f"<div class='metric-card'><div class='metric-label'>Growth-rate</div><div class='metric-value'>{max(0, growth_val):,.0f} kg</div><div class='metric-sub'>same % change</div></div>", unsafe_allow_html=True)
    c3.markdown(f"<div class='metric-card'><div class='metric-label'>Naive</div><div class='metric-value'>{naive_val:,.0f} kg</div><div class='metric-sub'>last observed level</div></div>", unsafe_allow_html=True)

    st.markdown(f"<div class='caveat'><b>Forecast interpretation:</b> The {len(values)} available annual observations support only an exploratory one-period-ahead estimate for {next_label}. ARIMA(0,1,0) is a random-walk specification and returns the last observed level. The methods rely on different assumptions; report their range and limitations rather than treating any one estimate as certain.</div>", unsafe_allow_html=True)
