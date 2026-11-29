"""
Telco Customer Churn & Segmentation Dashboard (Streamlit)
Segmentasi: K-Prototypes (data campuran numerik + kategorik), sesuai notebook kmodes.ipynb

Sumber data segmentasi (dicek berurutan):
  1. data/telco_segmented_kproto.csv  -> hasil dari Colab (cepat, disarankan)
  2. data/WA_Fn-UseC_-Telco-Customer-Churn.csv -> segmentasi dihitung ulang di aplikasi
     dengan pengaturan yang sama seperti notebook (butuh waktu 1-3 menit saat pertama dibuka)
"""
import os

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

SEG_PATH = "data/telco_segmented_kproto.csv"
RAW_PATH = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
K_PATH = "data/k_selection.csv"

# Pengaturan model (harus sama dengan notebook)
K_FINAL, INIT, N_INIT, RANDOM_STATE = 4, "Cao", 5, 42
NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
CAT_COLS = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
            "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
            "Contract", "PaperlessBilling", "PaymentMethod"]


# ======================= FUNGSI DATA =======================
def run_kprototypes(raw: pd.DataFrame) -> pd.DataFrame:
    """Ulangi langkah notebook: z-score numerik -> K-Prototypes (gamma bawaan, init Cao)."""
    from kmodes.kprototypes import KPrototypes

    df = raw.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    if pd.api.types.is_numeric_dtype(df["SeniorCitizen"]):
        df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

    X_num = (df[NUM_COLS] - df[NUM_COLS].mean()) / df[NUM_COLS].std(ddof=0)
    X = pd.concat([X_num, df[CAT_COLS]], axis=1).to_numpy(dtype=object)
    cat_idx = list(range(len(NUM_COLS), len(NUM_COLS) + len(CAT_COLS)))
    gamma = 0.5 * X_num.std(ddof=0).mean()

    kp = KPrototypes(n_clusters=K_FINAL, init=INIT, gamma=gamma, n_init=N_INIT,
                     random_state=RANDOM_STATE, n_jobs=1)
    df["Cluster"] = kp.fit_predict(X, categorical=cat_idx)
    return df


def name_clusters(df: pd.DataFrame) -> pd.Series:
    """Beri nama segmen otomatis dari karakteristik (dipakai hanya bila dihitung ulang di app)."""
    g = df.groupby("Cluster").agg(
        tenure=("tenure", "mean"), monthly=("MonthlyCharges", "mean"),
        no_net=("InternetService", lambda s: (s == "No").mean()))
    names, left = {}, set(g.index)
    c = g.loc[list(left), "no_net"].idxmax(); names[c] = "Telepon Saja (Hemat)"; left.discard(c)
    c = g.loc[list(left), "tenure"].idxmax(); names[c] = "Loyal Premium"; left.discard(c)
    if len(left) == 2:
        c = g.loc[list(left), "monthly"].idxmax(); names[c] = "Fiber Streaming Berisiko"; left.discard(c)
        names[left.pop()] = "Baru Kontrak Bulanan"
    for c in left:
        names[c] = f"Segmen {c}"
    return df["Cluster"].map(names)


def add_helper_columns(df: pd.DataFrame) -> pd.DataFrame:
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["ChurnFlag"] = (df["Churn"] == "Yes").astype(int)
    if pd.api.types.is_numeric_dtype(df["SeniorCitizen"]):
        df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df["SeniorLabel"] = df["SeniorCitizen"].map({"No": "Non-Senior", "Yes": "Senior"})
    df["TenureGroup"] = pd.cut(df["tenure"], [-1, 12, 24, 48, 72],
                               labels=["0-12 bln", "13-24 bln", "25-48 bln", "49-72 bln"])
    return df


@st.cache_data(show_spinner="Menghitung segmentasi K-Prototypes (sekali saja, bisa 1-3 menit)...")
def load_data():
    if os.path.exists(SEG_PATH):
        df, source = pd.read_csv(SEG_PATH), "hasil Colab (telco_segmented_kproto.csv)"
        if "Segmen" not in df.columns:
            df["Segmen"] = "Segmen " + df["Cluster"].astype(str)
    elif os.path.exists(RAW_PATH):
        df = run_kprototypes(pd.read_csv(RAW_PATH))
        df["Segmen"] = name_clusters(df)
        source = "dihitung ulang di aplikasi dari data mentah"
    else:
        raise FileNotFoundError("Tidak ada data di folder data/.")
    return add_helper_columns(df), source


def _mode_share(s: pd.Series) -> str:
    m = s.mode()[0]
    return f"{m} ({(s == m).mean():.0%})"


def build_profile(df: pd.DataFrame) -> pd.DataFrame:
    prof = df.groupby("Segmen").agg(
        jumlah=("Segmen", "size"),
        tenure=("tenure", "mean"),
        monthly=("MonthlyCharges", "mean"),
        total=("TotalCharges", "mean"),
        churn_rate=("ChurnFlag", "mean"),
        contract=("Contract", _mode_share),
        internet=("InternetService", _mode_share),
        payment=("PaymentMethod", _mode_share),
        senior=("SeniorCitizen", lambda s: (s == "Yes").mean()),
        partner=("Partner", lambda s: (s == "Yes").mean()),
        techsupport=("TechSupport", lambda s: (s == "Yes").mean()),
        security=("OnlineSecurity", lambda s: (s == "Yes").mean()),
        streaming=("StreamingTV", lambda s: (s == "Yes").mean()),
    )
    prof["revenue_bulanan"] = df.groupby("Segmen")["MonthlyCharges"].sum()
    return prof.sort_values("churn_rate", ascending=False)


def describe_segment(row: pd.Series, avg_churn: float) -> str:
    rel = row["churn_rate"] / avg_churn if avg_churn else 1
    level = ("jauh di atas" if rel >= 1.4 else "di atas" if rel >= 1.1 else
             "jauh di bawah" if rel <= 0.5 else "di bawah" if rel <= 0.9 else "mendekati")
    text = (f"Churn {row['churn_rate']:.1%} ({level} rata-rata {avg_churn:.1%}); "
            f"tenure rata-rata {row['tenure']:.0f} bulan, tagihan ${row['monthly']:.0f}/bulan; "
            f"kontrak dominan {row['contract']}, internet dominan {row['internet']}. ")
    if rel >= 1.1 and row["contract"].startswith("Month-to-month"):
        text += ("Saran: tawarkan diskon/insentif pindah ke kontrak 1–2 tahun, perkuat onboarding, "
                 "dan dorong pembayaran otomatis.")
    elif rel >= 1.1:
        text += "Saran: selidiki penyebab churn (kualitas layanan/harga) dan tawarkan paket retensi."
    elif rel <= 0.9 and row["internet"].startswith("No"):
        text += "Saran: peluang upsell ke paket internet entry-level."
    elif rel <= 0.9:
        text += "Saran: pertahankan lewat program loyalitas dan referral."
    else:
        text += "Saran: pantau dan lakukan penawaran bertarget sesuai kebutuhan."
    return text


# ======================= TAMPILAN (UI) =======================
st.set_page_config(page_title="Telco Customer Segmentation", page_icon="📊", layout="wide")

try:
    df_all, source = load_data()
except FileNotFoundError:
    st.error("Data tidak ditemukan. Taruh `telco_segmented_kproto.csv` (hasil Colab) atau "
             "`WA_Fn-UseC_-Telco-Customer-Churn.csv` di folder `data/`.")
    st.stop()

profile_all = build_profile(df_all)
avg_churn_all = df_all["ChurnFlag"].mean()

# ---------------- Sidebar ----------------
st.sidebar.title("Filter")
contract = st.sidebar.multiselect("Contract", sorted(df_all["Contract"].unique()),
                                  default=sorted(df_all["Contract"].unique()))
internet = st.sidebar.multiselect("Internet Service", sorted(df_all["InternetService"].unique()),
                                  default=sorted(df_all["InternetService"].unique()))
gender = st.sidebar.multiselect("Gender", sorted(df_all["gender"].unique()),
                                default=sorted(df_all["gender"].unique()))
t_min, t_max = st.sidebar.slider("Rentang tenure (bulan)", 0, 72, (0, 72))
seg_options = profile_all.index.tolist()
segments = st.sidebar.multiselect("Segmen", seg_options, default=seg_options)

with st.sidebar.expander("Info model"):
    st.write("**Algoritma:** K-Prototypes (kmodes)")
    st.write(f"**k:** {df_all['Segmen'].nunique()}  |  **γ:** 0,5 (bawaan)")
    st.write(f"**Inisialisasi:** {INIT}, n_init = {N_INIT}")
    st.write("**Standardisasi:** z-score numerik (ddof = 0)")
    st.write(f"**Sumber segmentasi:** {source}")

df = df_all[
    df_all["Contract"].isin(contract)
    & df_all["InternetService"].isin(internet)
    & df_all["gender"].isin(gender)
    & df_all["tenure"].between(t_min, t_max)
    & df_all["Segmen"].isin(segments)
]

st.title("📊 Telco Customer Churn & Segmentation Dashboard")
st.caption("Segmentasi pelanggan dengan K-Prototypes (data campuran numerik + kategorik) — "
           "Dataset: Telco Customer Churn, 7.043 pelanggan")

if df.empty:
    st.warning("Tidak ada data yang cocok dengan filter. Longgarkan filter di sidebar.")
    st.stop()

# ---------------- KPI ----------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Pelanggan", f"{len(df):,}")
c2.metric("Churn Rate", f"{df['ChurnFlag'].mean():.1%}")
c3.metric("Rata-rata Tagihan Bulanan", f"${df['MonthlyCharges'].mean():.2f}")
c4.metric("Rata-rata Tenure", f"{df['tenure'].mean():.1f} bln")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Ringkasan & Churn", "Segmentasi", "Profil Segmen", "Pemilihan k", "Data"])
CHURN_COLORS = {"No": "#4C78A8", "Yes": "#E45756"}

# ---------------- Tab 1: Ringkasan & Churn ----------------
with tab1:
    a, b = st.columns(2)
    with a:
        st.plotly_chart(px.pie(df, names="Churn", title="Proporsi Churn", hole=0.45,
                               color="Churn", color_discrete_map=CHURN_COLORS))
    with b:
        r = df.groupby("Contract")["ChurnFlag"].mean().reset_index()
        fig = px.bar(r, x="Contract", y="ChurnFlag", title="Churn Rate per Contract",
                     text=r["ChurnFlag"].map("{:.1%}".format))
        fig.update_yaxes(tickformat=".0%", title="Churn rate")
        st.plotly_chart(fig)

    cat = st.selectbox("Lihat churn rate berdasarkan:",
                       ["InternetService", "PaymentMethod", "TenureGroup", "SeniorLabel", "Partner",
                        "Dependents", "PaperlessBilling", "OnlineSecurity", "TechSupport"])
    r = df.groupby(cat, observed=True)["ChurnFlag"].agg(["mean", "size"]).reset_index()
    fig = px.bar(r, x=cat, y="mean", hover_data=["size"], text=r["mean"].map("{:.1%}".format),
                 title=f"Churn Rate per {cat}")
    fig.update_yaxes(tickformat=".0%", title="Churn rate")
    st.plotly_chart(fig)

    a, b = st.columns(2)
    with a:
        st.plotly_chart(px.histogram(df, x="tenure", color="Churn", nbins=36, barmode="overlay",
                                     opacity=0.7, title="Distribusi Tenure",
                                     color_discrete_map=CHURN_COLORS))
    with b:
        st.plotly_chart(px.histogram(df, x="MonthlyCharges", color="Churn", nbins=40, barmode="overlay",
                                     opacity=0.7, title="Distribusi Monthly Charges",
                                     color_discrete_map=CHURN_COLORS))

# ---------------- Tab 2: Segmentasi ----------------
with tab2:
    st.plotly_chart(px.scatter(df, x="tenure", y="MonthlyCharges", color="Segmen", opacity=0.6,
                               title="Peta Segmen: Tenure vs Monthly Charges"))
    a, b = st.columns(2)
    with a:
        sz = df["Segmen"].value_counts().reset_index()
        st.plotly_chart(px.bar(sz, x="Segmen", y="count", title="Ukuran Segmen", text="count"))
    with b:
        r = df.groupby("Segmen")["ChurnFlag"].mean().reset_index().sort_values("ChurnFlag", ascending=False)
        fig = px.bar(r, x="Segmen", y="ChurnFlag", title="Churn Rate per Segmen",
                     text=r["ChurnFlag"].map("{:.1%}".format))
        fig.update_yaxes(tickformat=".0%", title="Churn rate")
        st.plotly_chart(fig)

    comp = st.selectbox("Komposisi kategori per segmen:",
                        ["Contract", "InternetService", "PaymentMethod", "TechSupport", "OnlineSecurity"])
    ct = (pd.crosstab(df["Segmen"], df[comp], normalize="index") * 100).reset_index().melt(
        id_vars="Segmen", var_name=comp, value_name="Persen")
    st.plotly_chart(px.bar(ct, x="Segmen", y="Persen", color=comp, title=f"{comp} per segmen (%)"))

# ---------------- Tab 3: Profil Segmen ----------------
with tab3:
    st.subheader("Profil tiap segmen (seluruh data, tanpa filter)")
    show = profile_all.rename(columns={
        "jumlah": "Jumlah", "tenure": "Rata2 Tenure", "monthly": "Rata2 Tagihan ($)",
        "total": "Rata2 Total ($)", "churn_rate": "Churn Rate", "contract": "Kontrak (modus)",
        "internet": "Internet (modus)", "payment": "Pembayaran (modus)", "senior": "% Senior",
        "partner": "% Partner", "techsupport": "% TechSupport", "security": "% OnlineSecurity",
        "streaming": "% StreamingTV", "revenue_bulanan": "Revenue Bulanan ($)"})
    fmt = {c: "{:.1%}" for c in show.columns if c.startswith("%") or c == "Churn Rate"}
    fmt.update({"Rata2 Tenure": "{:.1f}", "Rata2 Tagihan ($)": "{:.2f}",
                "Rata2 Total ($)": "{:,.0f}", "Revenue Bulanan ($)": "{:,.0f}"})
    st.dataframe(show.style.format(fmt))

    st.subheader("Ringkasan & saran per segmen")
    st.caption("Dibuat otomatis dari karakteristik segmen; sesuaikan kalimatnya dengan analisismu.")
    for name, row in profile_all.iterrows():
        st.markdown(f"**{name}** — {int(row['jumlah']):,} pelanggan")
        st.write(describe_segment(row, avg_churn_all))

# ---------------- Tab 4: Pemilihan k ----------------
with tab4:
    if os.path.exists(K_PATH):
        kt = pd.read_csv(K_PATH)
        a, b = st.columns(2)
        with a:
            st.plotly_chart(px.line(kt, x="k", y="cost", markers=True, title="Elbow: cost K-Prototypes"))
        with b:
            st.plotly_chart(px.line(kt, x="k", y="silhouette", markers=True,
                                    title="Silhouette (jarak Huang, sampel 2000)"))
        st.caption("k dipilih dengan mempertimbangkan elbow, silhouette, dan kemudahan tafsir segmen.")
    else:
        st.info(f"Opsional: taruh `k_selection.csv` (hasil notebook) di `{K_PATH}` "
                "untuk menampilkan grafik elbow dan silhouette.")

# ---------------- Tab 5: Data ----------------
with tab5:
    st.dataframe(df.drop(columns=["ChurnFlag"]))
    st.download_button("Download data terfilter (CSV)", df.to_csv(index=False).encode("utf-8"),
                       "telco_segmented_filtered.csv", "text/csv")
