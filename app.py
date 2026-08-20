"""Spotify Music Artist Streaming Analytics — Streamlit app."""

import re
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Spotify Music Artist Streaming Analytics",
    page_icon="🎧",
    layout="wide",
)

DATA_DIR = Path(__file__).parent / "data"
LOCAL_CANDIDATES = [
    DATA_DIR / "spotify_artists.csv",
    DATA_DIR / "spotify_artist_streaming_analytics.csv",
    Path(__file__).parent / "spotify_artists.csv",
]

# ---- Palette (validated categorical / sequential / diverging set) ----
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
RED = "#e34948"
CATEGORICAL = [BLUE, ORANGE, AQUA, "#eda100", "#e87ba4", "#008300", "#4a3aa7", RED]
NEUTRAL_MID = "#f0efec"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
AXIS_LINE = "#c3c2b7"


def finalize(chart):
    """Apply a shared, low-key chrome: hairline recessive grid, muted axis
    text, transparent background so it adapts to the app's light/dark theme."""
    return (
        chart.configure_view(strokeWidth=0)
        .configure_axis(
            gridColor=GRIDLINE,
            domainColor=AXIS_LINE,
            tickColor=AXIS_LINE,
            labelColor=INK_MUTED,
            titleColor=INK_SECONDARY,
            labelFontSize=12,
            titleFontSize=12,
            gridDash=[1, 0],
        )
        .configure_legend(labelColor=INK_SECONDARY, titleColor=INK_SECONDARY)
        .properties(background="transparent")
    )


@st.cache_data
def load_csv(source) -> pd.DataFrame:
    df = pd.read_csv(source)
    df.columns = [c.strip() for c in df.columns]
    return df


def find_column(df: pd.DataFrame, *keywords: str) -> str | None:
    """Best-effort match of a column whose name contains all keywords
    (as word prefixes, so "stream" also matches "Streams")."""
    for col in df.columns:
        name = col.lower().replace("_", " ")
        if all(re.search(rf"\b{kw}\w*", name) for kw in keywords):
            return col
    return None


def get_dataframe() -> pd.DataFrame | None:
    st.sidebar.header("Dataset")

    uploaded = st.sidebar.file_uploader(
        "Upload the Kaggle CSV (Spotify Music Artist Streaming Analytics)",
        type="csv",
    )
    if uploaded is not None:
        return load_csv(uploaded)

    for path in LOCAL_CANDIDATES:
        if path.exists():
            st.sidebar.success(f"Loaded local file: {path.name}")
            return load_csv(path)

    st.sidebar.info(
        "No dataset found locally. Download **Spotify Music Artist Streaming "
        "Analytics** from Kaggle and either upload the CSV above, or save it "
        f"to `{LOCAL_CANDIDATES[0]}`."
    )
    return None


def render_eda(df: pd.DataFrame, filtered: pd.DataFrame, numeric_cols, artist_col):
    st.subheader("🔍 Initial EDA")
    st.caption("A first look at the raw data quality and shape before diving into the charts below.")

    n_missing = int(df.isna().sum().sum())
    n_dupes = int(df.duplicated().sum())
    pct_missing = 100 * n_missing / (df.shape[0] * df.shape[1]) if df.size else 0

    tiles = st.columns(5)
    tiles[0].metric("Rows", f"{df.shape[0]:,}")
    tiles[1].metric("Columns", f"{df.shape[1]:,}")
    tiles[2].metric("Missing values", f"{n_missing:,}", f"{pct_missing:.1f}% of cells")
    tiles[3].metric("Duplicate rows", f"{n_dupes:,}")
    tiles[4].metric("Numeric columns", f"{len(numeric_cols):,}")

    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.markdown("**Column overview**")
        overview = pd.DataFrame(
            {
                "dtype": df.dtypes.astype(str),
                "missing": df.isna().sum(),
                "unique": df.nunique(),
            }
        )
        st.dataframe(overview, width="stretch", height=280)

    with col_right:
        st.markdown("**Summary statistics (numeric columns)**")
        if numeric_cols:
            st.dataframe(df[numeric_cols].describe().T, width="stretch", height=280)
        else:
            st.info("No numeric columns detected.")

    if numeric_cols:
        st.markdown("**Distributions**")
        n_per_row = 3
        rows = [numeric_cols[i : i + n_per_row] for i in range(0, len(numeric_cols), n_per_row)]
        for row_cols in rows:
            cols = st.columns(len(row_cols))
            for c, col_name in zip(cols, row_cols):
                hist = (
                    alt.Chart(filtered)
                    .mark_bar(color=BLUE, cornerRadiusEnd=3)
                    .encode(
                        x=alt.X(f"{col_name}:Q", bin=alt.Bin(maxbins=20), title=col_name),
                        y=alt.Y("count():Q", title=None),
                        tooltip=[alt.Tooltip(f"{col_name}:Q", bin=True), "count():Q"],
                    )
                    .properties(height=180)
                )
                c.altair_chart(finalize(hist), width="stretch")

    if len(numeric_cols) >= 2:
        st.markdown("**Correlation between numeric columns**")
        corr = filtered[numeric_cols].corr().reset_index().melt(id_vars="index")
        corr.columns = ["x", "y", "correlation"]
        heat = (
            alt.Chart(corr)
            .mark_rect()
            .encode(
                x=alt.X("x:N", title=None, sort=numeric_cols),
                y=alt.Y("y:N", title=None, sort=numeric_cols),
                color=alt.Color(
                    "correlation:Q",
                    scale=alt.Scale(domain=[-1, 0, 1], range=[RED, NEUTRAL_MID, BLUE]),
                    legend=alt.Legend(title="correlation"),
                ),
                tooltip=["x", "y", alt.Tooltip("correlation:Q", format=".2f")],
            )
            .properties(height=32 * len(numeric_cols))
        )
        labels = heat.mark_text(baseline="middle", fontSize=10).encode(
            text=alt.Text("correlation:Q", format=".2f"),
            color=alt.condition(
                "abs(datum.correlation) > 0.6", alt.value("white"), alt.value(INK_SECONDARY)
            ),
        )
        st.altair_chart(finalize((heat + labels).resolve_scale(color="independent")), width="stretch")

    st.divider()


def render_top_artists(filtered: pd.DataFrame, artist_col, streams_col):
    if not (artist_col and streams_col):
        return
    st.subheader(f"🏆 Top artists by {streams_col}")
    top_n = st.slider("Number of artists to show", 5, 30, 10)
    top_df = (
        filtered[[artist_col, streams_col]]
        .dropna()
        .sort_values(streams_col, ascending=False)
        .head(top_n)
    )
    bars = (
        alt.Chart(top_df)
        .mark_bar(color=BLUE, cornerRadiusEnd=4, height=18)
        .encode(
            x=alt.X(f"{streams_col}:Q", title=streams_col),
            y=alt.Y(f"{artist_col}:N", sort="-x", title=None),
            tooltip=[artist_col, alt.Tooltip(f"{streams_col}:Q", format=",.1f")],
        )
    )
    labels = bars.mark_text(align="left", dx=4, color=INK_SECONDARY, fontSize=11).encode(
        text=alt.Text(f"{streams_col}:Q", format=",.0f")
    )
    chart = (bars + labels).properties(height=28 * top_n)
    st.altair_chart(finalize(chart), width="stretch")
    st.divider()


def render_genre_demographics(filtered: pd.DataFrame, genre_col, categorical_cols, artist_col):
    if genre_col:
        st.subheader(f"🎼 Distribution by {genre_col}")
        genre_counts = filtered[genre_col].value_counts().reset_index()
        genre_counts.columns = [genre_col, "count"]
        chart = (
            alt.Chart(genre_counts)
            .mark_bar(color=BLUE, cornerRadiusEnd=3, height=14)
            .encode(
                x=alt.X("count:Q", title="Artists"),
                y=alt.Y(f"{genre_col}:N", sort="-x", title=None),
                tooltip=[genre_col, "count:Q"],
            )
            .properties(height=16 * len(genre_counts))
        )
        st.altair_chart(finalize(chart), width="stretch")

    small_cats = [c for c in categorical_cols if c != artist_col and c != genre_col and filtered[c].nunique() <= 6]
    if small_cats:
        st.subheader("👥 Demographics")
        cols = st.columns(len(small_cats))
        for c, col_name in zip(cols, small_cats):
            counts = filtered[col_name].value_counts().reset_index()
            counts.columns = [col_name, "count"]
            chart = (
                alt.Chart(counts)
                .mark_bar(cornerRadiusEnd=4)
                .encode(
                    x=alt.X(f"{col_name}:N", sort="-y", title=None),
                    y=alt.Y("count:Q", title=None),
                    color=alt.Color(
                        f"{col_name}:N",
                        scale=alt.Scale(range=CATEGORICAL),
                        legend=None,
                    ),
                    tooltip=[col_name, "count:Q"],
                )
                .properties(height=220, title=col_name)
            )
            c.altair_chart(finalize(chart), width="stretch")

    big_cats = [c for c in categorical_cols if c != artist_col and c != genre_col and filtered[c].nunique() > 6]
    for col_name in big_cats:
        st.markdown(f"**Top {col_name}**")
        counts = filtered[col_name].value_counts().reset_index().head(10)
        counts.columns = [col_name, "count"]
        chart = (
            alt.Chart(counts)
            .mark_bar(color=AQUA, cornerRadiusEnd=3, height=16)
            .encode(
                x=alt.X("count:Q", title="Artists"),
                y=alt.Y(f"{col_name}:N", sort="-x", title=None),
                tooltip=[col_name, "count:Q"],
            )
            .properties(height=18 * len(counts))
        )
        st.altair_chart(finalize(chart), width="stretch")
    st.divider()


def render_relationships(filtered: pd.DataFrame, numeric_cols, artist_col, categorical_cols):
    if len(numeric_cols) < 2:
        return
    st.subheader("🔗 Relationship explorer")
    c1, c2, c3 = st.columns(3)
    x_axis = c1.selectbox("X axis", numeric_cols, index=0)
    y_axis = c2.selectbox("Y axis", numeric_cols, index=min(1, len(numeric_cols) - 1))

    color_options = ["None"] + [c for c in categorical_cols if filtered[c].nunique() <= 3]
    color_choice = c3.selectbox("Color by", color_options, index=min(1, len(color_options) - 1))

    tooltip_cols = [c for c in [artist_col, x_axis, y_axis] if c]
    encode_kwargs = dict(
        x=alt.X(f"{x_axis}:Q"),
        y=alt.Y(f"{y_axis}:Q"),
    )
    if color_choice != "None":
        encode_kwargs["color"] = alt.Color(f"{color_choice}:N", scale=alt.Scale(range=CATEGORICAL))
        tooltip_cols.append(color_choice)
    else:
        encode_kwargs["color"] = alt.value(BLUE)

    scatter = (
        alt.Chart(filtered)
        .mark_circle(size=90, opacity=0.65, stroke="white", strokeWidth=1)
        .encode(tooltip=tooltip_cols, **encode_kwargs)
        .properties(height=420)
        .interactive()
    )
    st.altair_chart(finalize(scatter), width="stretch")
    st.divider()


def render_fun_facts(filtered: pd.DataFrame, artist_col, genre_col, streams_col, categorical_cols):
    facts = []
    if artist_col and streams_col and not filtered.empty:
        top_row = filtered.loc[filtered[streams_col].idxmax()]
        facts.append(f"🎤 **{top_row[artist_col]}** leads the pack with **{top_row[streams_col]:,.0f}** total streams.")
    if genre_col and not filtered.empty:
        top_genre = filtered[genre_col].value_counts().idxmax()
        facts.append(f"🎼 **{top_genre}** is the most common genre ({filtered[genre_col].value_counts().max()} artists).")
    country_col = find_column(filtered, "country")
    if country_col and not filtered.empty:
        facts.append(f"🌍 Artists come from **{filtered[country_col].nunique()}** different countries.")
    if not facts:
        return
    st.info("  \n".join(facts))


def main():
    st.title("🎧 Spotify Music Artist Streaming Analytics")
    st.caption(
        "Explore artist-level streaming data — top performers, genre trends, "
        "and relationships between streaming metrics."
    )

    df = get_dataframe()
    if df is None:
        st.stop()

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    categorical_cols = [
        c for c in df.columns
        if c not in numeric_cols and df[c].nunique() <= max(50, len(df) // 2)
    ]

    artist_col = find_column(df, "artist") or (categorical_cols[0] if categorical_cols else None)
    genre_col = find_column(df, "genre")
    streams_col = find_column(df, "stream") or find_column(df, "play")
    followers_col = find_column(df, "follower")
    popularity_col = find_column(df, "popularity")

    # ---- Sidebar filters ----
    st.sidebar.header("Filters")
    filtered = df.copy()

    filterable_categorical_cols = [
        c for c in categorical_cols if c != artist_col and df[c].nunique() <= 30
    ]
    for col in filterable_categorical_cols:
        options = sorted(df[col].dropna().unique().tolist())
        selected = st.sidebar.multiselect(col, options, default=[])
        if selected:
            filtered = filtered[filtered[col].isin(selected)]

    key_numeric_filters = list(dict.fromkeys(
        [c for c in numeric_cols if "year" in c.lower()] + ([streams_col] if streams_col else [])
    ))[:4]
    for col in key_numeric_filters:
        if filtered[col].dropna().empty:
            continue
        lo, hi = float(df[col].min()), float(df[col].max())
        if lo == hi:
            continue
        sel = st.sidebar.slider(f"{col} range", lo, hi, (lo, hi))
        filtered = filtered[filtered[col].between(*sel)]

    render_fun_facts(filtered, artist_col, genre_col, streams_col, categorical_cols)

    st.subheader("Dataset preview")
    st.dataframe(filtered, width="stretch", height=280)
    st.caption(f"{len(filtered):,} rows × {len(filtered.columns)} columns (after filters)")

    # ---- KPI row ----
    st.subheader("Key metrics")
    kpi_cols = st.columns(4)
    kpi_cols[0].metric("Artists", f"{filtered[artist_col].nunique():,}" if artist_col else f"{len(filtered):,}")
    if streams_col:
        kpi_cols[1].metric("Total streams", f"{filtered[streams_col].sum():,.0f}")
        kpi_cols[2].metric("Avg streams / artist", f"{filtered[streams_col].mean():,.0f}")
    if popularity_col:
        kpi_cols[3].metric("Avg popularity", f"{filtered[popularity_col].mean():,.1f}")
    elif followers_col:
        kpi_cols[3].metric("Avg followers", f"{filtered[followers_col].mean():,.0f}")
    elif genre_col:
        kpi_cols[3].metric("Genres", f"{filtered[genre_col].nunique():,}")

    st.divider()

    tab_eda, tab_top, tab_genre, tab_rel = st.tabs(
        ["🔍 EDA", "🏆 Top Artists", "🎼 Genre & Demographics", "🔗 Relationships"]
    )
    with tab_eda:
        render_eda(df, filtered, numeric_cols, artist_col)
    with tab_top:
        render_top_artists(filtered, artist_col, streams_col)
    with tab_genre:
        render_genre_demographics(filtered, genre_col, categorical_cols, artist_col)
    with tab_rel:
        render_relationships(filtered, numeric_cols, artist_col, categorical_cols)


if __name__ == "__main__":
    main()
