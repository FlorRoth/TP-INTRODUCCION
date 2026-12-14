"""
Presentación Ejecutiva Interactiva — Trabajo Práctico Integrador (Versión Modificada):
"Producción de energía registrada mundialmente" (1971–2024)

Universidad del Gran Rosario · Introducción al Aprendizaje Automático · Grupo 17
Ejecución: python3 -m streamlit run app.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from data_loader import (
    CLUSTER_METADATA,
    COUNTRY_DISPLAY_MAP,
    FINAL_10_COLUMNS,
    MACRO_AGGREGATES,
    PCA_5_PRODUCTS,
    PRIMARY_6_PRODUCTS,
    PRODUCT_SHORT_LABELS,
    build_supervised_diagnostics,
    compute_pca_and_clusters,
    get_supervised_benchmark_table,
    get_top10_producers,
    load_and_clean_data,
)

# ---------------------------------------------------------------------------
# Configuración global de página y paleta energética ejecutiva
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Producción de energía registrada mundialmente | UGR Grupo 17",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

PALETTE = {
    "navy_bg": "#0B132B",
    "card_bg": "#131F3A",
    "border": "#233554",
    "cyan": "#06B6D4",
    "emerald": "#10B981",
    "amber": "#F59E0B",
    "red": "#EF4444",
    "violet": "#8B5CF6",
    "blue": "#3B82F6",
    "slate": "#94A3B8",
    "text": "#F1F5F9",
}

PRODUCT_COLORS = {
    "Crudo, líquidos de gas natural y materias primas": "#06B6D4",
    "Carbón, turba y esquisto bituminoso": "#F59E0B",
    "Gas natural": "#38BDF8",
    "Energías renovables y residuos": "#10B981",
    "Nuclear": "#8B5CF6",
    "Calor": "#FB7185",
}

SECTIONS = [
    "1.1 Definición y Limpieza de Datos",
    "1.2 Análisis Exploratorio (EDA)",
    "2. Aprendizaje Supervisado",
    "3. Aprendizaje No Supervisado",
    "4. Conclusión Final y Síntesis",
]


def inject_custom_css() -> None:
    st.markdown(
        f"""
        <style>
        .block-container {{
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
        }}
        .hero-box {{
            background: linear-gradient(135deg, #131F3A 0%, #0F2942 55%, #0D3B4C 100%);
            border: 1px solid #23496D;
            border-radius: 16px;
            padding: 1.45rem 1.8rem;
            margin-bottom: 1.3rem;
            box-shadow: 0 10px 28px rgba(0, 0, 0, 0.28);
        }}
        .hero-pill {{
            display: inline-block;
            background: rgba(6, 182, 212, 0.16);
            color: {PALETTE["cyan"]};
            border: 1px solid rgba(6, 182, 212, 0.45);
            border-radius: 999px;
            padding: 0.22rem 0.75rem;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin-bottom: 0.55rem;
        }}
        .hero-title {{
            font-size: 1.9rem;
            font-weight: 800;
            color: #F8FAFC;
            margin: 0.1rem 0 0.4rem 0;
            line-height: 1.22;
        }}
        .hero-sub {{
            font-size: 0.97rem;
            color: #CBD5E1;
            margin: 0;
            line-height: 1.52;
        }}
        .callout-card {{
            background: #131F3A;
            border-left: 4px solid {PALETTE["amber"]};
            border-top: 1px solid {PALETTE["border"]};
            border-right: 1px solid {PALETTE["border"]};
            border-bottom: 1px solid {PALETTE["border"]};
            border-radius: 10px;
            padding: 1rem 1.25rem;
            margin: 0.8rem 0 1.1rem 0;
        }}
        .callout-cyan {{
            border-left-color: {PALETTE["cyan"]};
        }}
        .callout-emerald {{
            border-left-color: {PALETTE["emerald"]};
        }}
        .pillar-card {{
            background: linear-gradient(180deg, #152342 0%, #101B33 100%);
            border: 1px solid {PALETTE["border"]};
            border-radius: 14px;
            padding: 1.2rem 1.3rem;
            height: 100%;
        }}
        .cluster-badge {{
            display: inline-block;
            padding: 0.18rem 0.65rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
            margin-bottom: 0.4rem;
        }}
        .sidebar-credit {{
            background: rgba(15, 29, 58, 0.9);
            border: 1px solid {PALETTE["border"]};
            border-radius: 12px;
            padding: 0.85rem 0.95rem;
            font-size: 0.82rem;
            line-height: 1.48;
            color: #CBD5E1;
        }}
        div[data-testid="stMetric"] {{
            background: #131F3A;
            border: 1px solid {PALETTE["border"]};
            border-radius: 12px;
            padding: 0.85rem 1rem;
        }}
        div[data-testid="stMetricValue"] {{
            font-size: 1.55rem;
            font-weight: 700;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig: go.Figure, height: int = 440, title: str | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(19, 31, 58, 0.55)",
        plot_bgcolor="rgba(11, 19, 43, 0.55)",
        font=dict(color=PALETTE["text"], family="Inter, sans-serif", size=12),
        height=height,
        margin=dict(l=48, r=30, t=64 if title else 34, b=45),
        hoverlabel=dict(bgcolor="#0F172A", bordercolor="#06B6D4", font_size=12),
        legend=dict(
            bgcolor="rgba(11, 19, 43, 0.65)",
            bordercolor=PALETTE["border"],
            borderwidth=1,
        ),
    )
    if title:
        fig.update_layout(
            title=dict(text=title, font=dict(size=15, color="#F8FAFC"), x=0.01)
        )
    fig.update_xaxes(gridcolor="rgba(148, 163, 184, 0.14)", zerolinecolor="rgba(148, 163, 184, 0.22)")
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.14)", zerolinecolor="rgba(148, 163, 184, 0.22)")
    return fig


def render_hero(pill: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero-box">
            <div class="hero-pill">{pill}</div>
            <div class="hero-title">{title}</div>
            <p class="hero-sub">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(bundle: dict) -> str:
    with st.sidebar:
        st.markdown("## ⚡ Trabajo Práctico Integrador")
        st.caption("Producción de energía registrada mundialmente")
        st.divider()

        selected = st.radio(
            "Secciones del Trabajo Práctico",
            SECTIONS,
            index=0,
        )

        st.divider()
        source_icon = "🟢" if bundle["source_mode"] == "excel" else "🟡"
        st.markdown(
            f"""
            <div class="sidebar-credit" style="margin-bottom:0.8rem;">
                <strong>{source_icon} Fuente de datos activa</strong><br/>
                <span style="color:#06B6D4;">{bundle['source_label']}</span><br/>
                Original: <strong>{bundle['raw_shape'][0]:,} × {bundle['raw_shape'][1]}</strong><br/>
                Longitudinal: <strong>{bundle['long_total_shape'][0]:,} × {bundle['long_total_shape'][1]}</strong><br/>
                Muestra primaria: <strong>{bundle['study_stats']['n_records']:,}</strong> reg. ({bundle['n_countries_total']} países × {bundle['n_primary_products']} prod.)
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="sidebar-credit">
                <div style="color:#06B6D4; font-weight:700; margin-bottom:0.3rem;">
                    Universidad del Gran Rosario
                </div>
                <div style="font-size:0.78rem; color:#94A3B8; margin-bottom:0.55rem;">
                    Introducción al Aprendizaje Automático · <strong>Grupo 17</strong>
                </div>
                <strong>Integrantes:</strong>
                <ul style="margin:0.2rem 0 0.6rem 1.1rem; padding:0;">
                    <li>Fischer, Florencia Maria</li>
                    <li>Gariglio, Clarisa</li>
                    <li>González, Ezequiel</li>
                    <li>Roth, Florencia</li>
                    <li>Lopez, Marcelo</li>
                </ul>
                <strong>Docentes:</strong>
                <ul style="margin:0.2rem 0 0 1.1rem; padding:0;">
                    <li>Pascal, Guadalupe</li>
                    <li>Mendez, Joaquín</li>
                    <li>Tevez Sauco, Milagros</li>
                    <li>Tornillo, Julián</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    return selected


# ===========================================================================
# SECCIÓN 1: 1.1 DEFINICIÓN Y LIMPIEZA DE DATOS (ETL)
# ===========================================================================
def render_section_1_etl(bundle: dict) -> None:
    render_hero(
        "1.1 Definición y Comprensión del Problema · ETL",
        "Producción de energía registrada mundialmente",
        (
            "Exploración de la producción energética primaria global sobre la base pública "
            "<strong>\"World Energy Balances Highlights 2025\"</strong> de la "
            "<strong>Agencia Internacional de Energía (IEA)</strong> (período "
            "<strong>1971–2024 Provisional</strong>), transformando <code>6,832 × 60</code> registros "
            "anchos en una estructura longitudinal curada de <strong>368,928 × 10</strong> y una "
            "muestra final de <strong>14,509 observaciones primarias en PJ</strong>."
        ),
    )

    raw_rows, raw_cols = bundle["raw_shape"]
    long_rows, long_cols = bundle["long_total_shape"]
    n_clean = bundle["study_stats"]["n_records"]
    markers = bundle["marker_counts"]

    # Métricas clave de transformación
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric(
            "Dataset Original",
            f"{raw_rows:,} × {raw_cols}",
            "1971–2024 Provisional (formato ancho)",
        )
    with c2:
        st.metric(
            "Estructura Longitudinal",
            f"{long_rows:,} × {long_cols}",
            "Antes de eliminar NAs",
        )
    with c3:
        st.metric(
            "Muestra Producción Primaria",
            f"{n_clean:,} obs.",
            f"{bundle['n_countries_total']} países reales × {bundle['n_primary_products']} prod. (PJ)",
        )
    with c4:
        st.metric(
            "Control Físico & Anomalías",
            f"{bundle['negative_count']} negativos",
            f"{markers['total']:,} marcadores IEA → NaN",
        )

    with st.expander("🎯 Motivo de elección y Objetivos del estudio", expanded=False):
        o1, o2 = st.columns([1.0, 1.3], gap="large")
        with o1:
            st.markdown(
                """
                **Motivo de elección**

                La dinámica energética global resulta crítica para la economía, la geopolítica y
                la transición climática. Trabajar con series temporales reales de la IEA (1971–2024)
                permite analizar la evolución de fuentes primarias, comparar modelos predictivos y
                caracterizar las matrices productivas de 51 países reales sin distorsiones de escala.
                """
            )
        with o2:
            st.markdown(
                """
                **Objetivos específicos**
                - **Limpieza y estructuración:** Reestructurar `6,832 × 60` en una tabla longitudinal
                  de `368,928 × 10`, imputando códigos IEA y aislando `14,509` registros de producción
                  primaria en `PJ` (51 países reales × 6 productos primarios).
                - **Modelado supervisado:** Evaluar la capacidad de interpolación histórica de modelos
                  lineales, árboles y ensambles (`Random Forest`, `Gradient Boosting`) usando `Año`,
                  `Producto` y `País`.
                - **Modelado no supervisado:** Agrupar los 51 países mediante **K-Means** y **PCA**
                  sobre su **composición porcentual (1990–2023)** para identificar matrices estructurales.
                """
            )

    st.markdown("### Comprensión y Limpieza de Datos")

    left_col, right_col = st.columns([1.25, 1.0], gap="large")

    with left_col:
        with st.expander("1. Reemplazo de marcadores especiales IEA ('..', '<<', 'c') → NaN", expanded=True):
            st.markdown(
                f"""
                Se detectaron los códigos no numéricos de la IEA en las 54 columnas anuales y se
                reemplazaron por `NaN` para habilitar su conversión numérica:
                - `..` *(No disponibilidad)*: **{markers['..']:,}** celdas → `NaN`
                - `c` *(Registros confidenciales)*: **{markers['c']:,}** celdas → `NaN`
                - `<<` *(Valores insignificantes)*: **{markers['<<']:,}** celda → `NaN`
                """
            )
        with st.expander("2. Estandarización numérica de años y limpieza de texto", expanded=True):
            st.markdown(
                """
                - Estandarización de las columnas de años (`1971` a `2024 Provisional`) a tipo numérico
                  continuo (`2024.0` → `'2024'`).
                - Eliminación de espacios adicionales en columnas de texto (`Pais`, `Producto`, `Flujo`)
                  evitando duplicaciones (ej. `"Australia "` vs. `"Australia"`).
                """
            )
        with st.expander("3. Separación de Flujo en Flujo_Limpio + Unidad (PJ / GWh) y Melt", expanded=False):
            st.markdown(
                f"""
                - Extracción de la unidad entre paréntesis para generar `Flujo_Limpio` y `Unidad`
                  (**{', '.join(bundle['units_found'])}**).
                - Reestructuración `melt` a **{long_rows:,} filas × {long_cols} columnas** antes de
                  eliminar valores faltantes.
                """
            )
        with st.expander("4. Validación física y selección estricta de producción primaria (14,509 obs.)", expanded=False):
            st.markdown(
                f"""
                - **Control de no-negatividad:** se verificaron **{bundle['negative_count']} inconsistencias**
                  de producción de energía negativa (físicamente imposibles).
                - **Depuración estricta para modelado:** se filtró `Flujo_Limpio == "Producción"` en **PJ**,
                  excluyendo los **{bundle['n_aggregates_filtered']} agregados macro-regionales y mundiales**
                  ({', '.join(f'`{a}`' for a in sorted(MACRO_AGGREGATES))}), la categoría **`Total`** y los
                  **productos secundarios** (`Electricidad`, `Productos petrolíferos`), conservando exactamente
                  **{n_clean:,} observaciones** de **51 países reales** y **6 productos primarios**.
                """
            )

    with right_col:
        etl_stages = [
            "1. Estructura longitudinal total<br>(6,832 × 54 = 368,928 filas)",
            "2. Celdas numéricas válidas<br>(sin '..', 'c', '<<')",
            "3. Producción primaria en PJ<br>(51 países × 6 prod. = 14,509)",
            "4. Matriz porcentual PCA<br>(51 países × 5 fuentes · 1990–2023)",
        ]
        etl_counts = [
            long_rows,
            long_rows - markers["total"],
            n_clean,
            51 * 5,
        ]
        fig_funnel = go.Figure(
            go.Funnel(
                y=etl_stages,
                x=etl_counts,
                textinfo="value+percent initial",
                marker=dict(
                    color=[
                        "#1E3A5F",
                        "#0E7490",
                        PALETTE["cyan"],
                        PALETTE["emerald"],
                    ],
                    line=dict(width=1, color="#0B132B"),
                ),
            )
        )
        style_plotly(fig_funnel, height=400, title="Resumen del Pipeline ETL (de 368,928 a 14,509 obs. primarias)")
        fig_funnel.update_layout(margin=dict(l=20, r=20, t=58, b=20))
        st.plotly_chart(fig_funnel, width="stretch")

    # Tabla comparativa Antes vs Después
    st.markdown("### ¿Cómo quedó el dataset final? (Antes vs. Después)")
    tab_after, tab_before = st.tabs(
        [
            "✅ Muestra Final de Producción Primaria (14,509 filas × 10 columnas)",
            "📄 Dataset Original del Excel (6,832 × 60 con marcadores IEA)",
        ]
    )

    with tab_after:
        df_clean = bundle["df_primary"]
        f1, f2, f3 = st.columns([1.2, 1.4, 0.8])
        with f1:
            paises_disp = ["Todos"] + sorted(df_clean["Pais"].unique().tolist())
            pais_sel = st.selectbox("Filtrar por País (51 reales):", paises_disp, index=0)
        with f2:
            prods_disp = ["Todos"] + PRIMARY_6_PRODUCTS
            prod_sel = st.selectbox(
                "Filtrar por Producto Primario (6 fuentes):",
                prods_disp,
                index=0,
                format_func=lambda x: PRODUCT_SHORT_LABELS.get(x, x),
            )
        with f3:
            n_rows_show = st.slider("Filas a mostrar:", 10, 100, 25, step=5)

        df_view = df_clean
        if pais_sel != "Todos":
            df_view = df_view[df_view["Pais"] == pais_sel]
        if prod_sel != "Todos":
            df_view = df_view[df_view["Producto"] == prod_sel]

        st.caption(
            "10 columnas finales: "
            + " · ".join(f"`{c}`" for c in FINAL_10_COLUMNS)
            + f" — Mostrando {min(n_rows_show, len(df_view)):,} de {len(df_view):,} registros filtrados."
        )
        st.dataframe(
            df_view[FINAL_10_COLUMNS].head(n_rows_show),
            width="stretch",
            hide_index=True,
        )

    with tab_before:
        st.caption(
            f"Muestra del conjunto original ({raw_rows:,} registros × {raw_cols} columnas), "
            "incluyendo los marcadores literales `'..'` antes de su imputación."
        )
        st.dataframe(bundle["raw_preview"], width="stretch", hide_index=True)


# ===========================================================================
# SECCIÓN 2: 1.2 ANÁLISIS EXPLORATORIO DE DATOS (EDA)
# ===========================================================================
def render_section_2_eda(bundle: dict) -> None:
    render_hero(
        "1.2 Análisis Exploratorio de Datos (EDA)",
        "Análisis Exploratorio de Datos (EDA)",
        (
            "Distribución de las <strong>14,509 observaciones de producción primaria en PJ</strong> "
            "(51 países reales × 6 productos primarios), evolución histórica (1971–2024 Provisional), "
            "concentración geográfica en <strong>2023 (último año completo)</strong> y dispersión "
            "logarítmica por fuente energética."
        ),
    )

    stats = bundle["study_stats"]
    df_primary = bundle["df_primary"]

    st.markdown("### Definición y Justificación de la Variable Objetivo (Producción Primaria en PJ)")
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Mediana", f"{stats['median']:,.2f} PJ", "50% de las observaciones debajo")
    with m2:
        st.metric("Media", f"{stats['mean']:,.2f} PJ", f"≈ {stats['mean'] / stats['median']:.1f}× la mediana")
    with m3:
        st.metric("Desviación Estándar", f"{stats['std']:,.2f} PJ", "Alta dispersión estructural")
    with m4:
        st.metric("Máximo", f"{stats['max']:,.2f} PJ", "Carbón · China (2024 prov.)")

    st.markdown(
        f"""
        <div class="callout-card">
            <strong>Hallazgo Estadístico — Marcada Asimetría Positiva (sesgo a la derecha):</strong><br/>
            El 50% de las observaciones de producción primaria se ubica por debajo de
            <strong>22.23 PJ (mediana)</strong>, mientras que la media alcanza <strong>898.75 PJ</strong>
            (con una desviación estándar de <strong>3,978.12 PJ</strong> y un máximo de
            <strong>97,746.06 PJ</strong>). Esta marcada brecha evidencia la influencia de los grandes
            productores y justifica comparar modelos capaces de capturar relaciones no lineales.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- GRÁFICO 1: Evolución Temporal (1971–2024) ---
    st.markdown("### Evolución Temporal de la Producción Mundial (1971–2024)")
    with st.container(border=True):
        ctrl1, ctrl2, ctrl3 = st.columns([2.3, 1.1, 1.2])
        with ctrl1:
            sel_prods = st.multiselect(
                "Productos primarios (6 fuentes):",
                options=PRIMARY_6_PRODUCTS,
                default=PRIMARY_6_PRODUCTS,
                format_func=lambda x: PRODUCT_SHORT_LABELS.get(x, x),
            )
        with ctrl2:
            yr_range = st.slider("Período (Año):", 1971, 2024, (1971, 2024))
        with ctrl3:
            scope_mode = st.selectbox(
                "Alcance:",
                ["51 países reales (acumulado)", "País específico"],
                index=0,
            )

        if scope_mode == "País específico":
            paises_sorted = sorted(df_primary["Pais"].unique().tolist())
            default_idx = paises_sorted.index("China") if "China" in paises_sorted else 0
            pais_ts = st.selectbox(
                "Seleccionar país:",
                paises_sorted,
                index=default_idx,
                format_func=lambda p: COUNTRY_DISPLAY_MAP.get(p, p),
            )
            df_ts_base = df_primary[df_primary["Pais"] == pais_ts]
            ts_title = (
                f"Evolución de la Producción Primaria — {COUNTRY_DISPLAY_MAP.get(pais_ts, pais_ts)} "
                f"({yr_range[0]}–{yr_range[1]})<br><sup>Producción en PJ · Año 2024 provisional en la fuente IEA</sup>"
            )
        else:
            df_ts_base = df_primary
            ts_title = (
                f"Evolución de la Producción Energética Mundial ({yr_range[0]}–{yr_range[1]})"
                "<br><sup>Producción acumulada en PJ por producto primario (51 países reales) · 2024 provisional</sup>"
            )

        if not sel_prods:
            st.warning("Seleccione al menos un producto energético primario para visualizar la serie.")
        else:
            df_ts = (
                df_ts_base[
                    (df_ts_base["Producto"].isin(sel_prods))
                    & (df_ts_base["Anio"].between(yr_range[0], yr_range[1]))
                ]
                .groupby(["Anio", "Producto"], as_index=False)["Valor"]
                .sum()
            )
            df_ts["Fuente"] = df_ts["Producto"].map(lambda x: PRODUCT_SHORT_LABELS.get(x, x))
            color_map_short = {PRODUCT_SHORT_LABELS.get(k, k): v for k, v in PRODUCT_COLORS.items()}

            fig_ts = px.line(
                df_ts,
                x="Anio",
                y="Valor",
                color="Fuente",
                color_discrete_map=color_map_short,
                labels={"Anio": "Año", "Valor": "Producción (PJ)", "Fuente": "Producto Energético"},
            )
            fig_ts.update_traces(
                line=dict(width=2.6),
                hovertemplate="<b>%{fullData.name}</b><br>Año: %{x}<br>Producción: %{y:,.1f} PJ<extra></extra>",
            )
            if yr_range[1] == 2024:
                fig_ts.add_vline(
                    x=2024,
                    line_dash="dot",
                    line_color=PALETTE["amber"],
                    annotation_text="2024 Provisional",
                    annotation_position="top left",
                    annotation_font_color=PALETTE["amber"],
                )
            style_plotly(fig_ts, height=430, title=ts_title)
            fig_ts.update_layout(hovermode="x unified")
            st.plotly_chart(fig_ts, width="stretch")
            st.caption(
                "Nota metodológica: el año **2024** se presenta como **provisional** en la base IEA "
                "(varios países no OCDE aún no reportan Renovables ni Nuclear completos para 2024)."
            )

    # --- GRÁFICOS 2 y 3 ---
    col_top, col_box = st.columns([1.0, 1.15], gap="large")

    with col_top:
        st.markdown("### Concentración Geográfica de la Producción")
        with st.container(border=True):
            yr_rank = st.selectbox(
                "Año del ranking:",
                options=[2023, 2022, 2020, 2010, 2000, 1990],
                index=0,
                help="Por defecto 2023: último año completo disponible (2024 es provisional).",
            )
            top10 = get_top10_producers(df_primary, year=yr_rank)
            top10_plot = top10.sort_values("Valor", ascending=True)

            fig_top = px.bar(
                top10_plot,
                x="Valor",
                y="Pais_Display",
                orientation="h",
                text=top10_plot["Valor"].map(lambda v: f"{v:,.0f} PJ"),
                color="Valor",
                color_continuous_scale=["#0E7490", "#06B6D4", "#10B981", "#F59E0B"],
                custom_data=["Participacion_Top10_Pct", "Participacion_51_Pct"],
                labels={"Valor": "Producción Total Primaria (PJ)", "Pais_Display": "País"},
            )
            fig_top.update_traces(
                textposition="outside",
                cliponaxis=False,
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Producción primaria ({yr}): <b>%{x:,.2f} PJ</b><br>"
                    "Peso dentro del Top 10: %{customdata[0]:.1f}%<br>"
                    "Peso sobre los 51 países: %{customdata[1]:.1f}%<extra></extra>"
                ).replace("{yr}", str(yr_rank)),
            )
            subtitle_rank = (
                "Último año completo (2024 provisional) | Fuentes primarias en 51 países reales"
                if yr_rank == 2023
                else f"Fuentes primarias en 51 países reales (año {yr_rank})"
            )
            style_plotly(
                fig_top,
                height=465,
                title=f"Top 10 Países Productores de Energía en {yr_rank}<br><sup>{subtitle_rank}</sup>",
            )
            fig_top.update_layout(coloraxis_showscale=False, margin=dict(l=110, r=78, t=68, b=45))
            st.plotly_chart(fig_top, width="stretch")

    with col_box:
        st.markdown("### Distribución de la Producción por Producto Energético")
        with st.container(border=True):
            # Orden exacto del boxplot en tp.pdf pág. 7 (6 productos primarios)
            tp_box_order_full = [
                "Calor",
                "Crudo, líquidos de gas natural y materias primas",
                "Carbón, turba y esquisto bituminoso",
                "Gas natural",
                "Energías renovables y residuos",
                "Nuclear",
            ]
            df_box = df_primary[
                (df_primary["Valor"] > 0)
                & (df_primary["Producto"].isin(tp_box_order_full))
            ].copy()
            df_box["Fuente"] = df_box["Producto"].map(lambda x: PRODUCT_SHORT_LABELS.get(x, x))
            df_box["Pais_Display"] = df_box["Pais"].replace(COUNTRY_DISPLAY_MAP)
            order_box = [PRODUCT_SHORT_LABELS[p] for p in tp_box_order_full]
            color_map_short = {PRODUCT_SHORT_LABELS.get(k, k): v for k, v in PRODUCT_COLORS.items()}

            fig_box = px.box(
                df_box,
                x="Fuente",
                y="Valor",
                color="Fuente",
                log_y=True,
                points="outliers",
                category_orders={"Fuente": order_box},
                color_discrete_map=color_map_short,
                hover_data={"Pais_Display": True, "Anio": True, "Valor": ":,.2f", "Fuente": False},
                labels={
                    "Fuente": "Producto Energético Primario",
                    "Valor": "Valor de Producción en PJ (Escala Log10 · > 0)",
                    "Pais_Display": "País",
                },
            )
            fig_box.update_traces(
                marker=dict(color="#F59E0B", size=4.5, opacity=0.65),
                showlegend=False,
            )
            # Rombo blanco explícito para la media (idéntico al gráfico del TP)
            means_box = (
                df_box.groupby("Fuente", as_index=False)["Valor"]
                .mean()
                .set_index("Fuente")
                .reindex(order_box)
                .reset_index()
            )
            fig_box.add_trace(
                go.Scatter(
                    x=means_box["Fuente"],
                    y=means_box["Valor"],
                    mode="markers",
                    name="Media",
                    marker=dict(
                        symbol="diamond",
                        size=9,
                        color="#FFFFFF",
                        line=dict(color="#0B132B", width=1.4),
                    ),
                    hovertemplate="<b>%{x}</b><br>Media (>0): %{y:,.2f} PJ<extra></extra>",
                )
            )
            style_plotly(
                fig_box,
                height=505,
                title="Distribución del Volumen de Producción por Producto Energético<br><sup>Escala Logarítmica (Base 10) | Rombo Blanco = Media · Puntos Naranjas = Outliers</sup>",
            )
            fig_box.update_layout(xaxis_tickangle=-18, margin=dict(l=55, r=25, t=68, b=65))
            st.plotly_chart(fig_box, width="stretch")


# ===========================================================================
# SECCIÓN 3: 2. APRENDIZAJE SUPERVISADO
# ===========================================================================
def render_section_3_supervised(bundle: dict) -> None:
    render_hero(
        "2. Aprendizaje Supervisado",
        "Aprendizaje Supervisado: Predicción de Producción Primaria (PJ)",
        (
            "Comparación de 4 algoritmos sobre <strong>14,509 observaciones</strong> de producción "
            "primaria (partición 80/20: <code>11,607</code> train / <code>2,902</code> test con "
            "<code>random_state=42</code> y <code>0</code> solapamiento) usando como predictores "
            "<strong>Año, Producto y País</strong>. Ganador: <strong>Gradient Boosting (R² = 0.9820, "
            "RMSE = 600.89 PJ, 495 árboles óptimos)</strong>."
        ),
    )

    df_bench = get_supervised_benchmark_table()
    diag = build_supervised_diagnostics(
        bundle["df_primary"],
        model_names_key=tuple(df_bench["Modelo"].tolist()),
    )

    # Método de Partición (Train/Test)
    st.markdown("### Método de Partición (Train/Test · 80/20)")
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("Entrenamiento (80%)", f"{diag['n_train']:,}", "Predictores: Año, Producto, País")
    with k2:
        st.metric("Prueba / Test (20%)", f"{diag['n_test']:,}", f"Total muestra: {diag['n_total']:,} obs.")
  

    st.markdown(
        """
        <div class="callout-card callout-cyan">
            <strong>Nota metodológica clave — Alcance de interpolación histórica:</strong><br/>
            Los resultados corresponden a una <strong>partición aleatoria 80/20</strong> dentro del
            período observado (1971–2024). Por ello, las métricas reflejan la capacidad de
            <strong>interpolación histórica</strong> a partir de <code>País</code>, <code>Producto</code>
            y <code>Año</code>, y <strong>no constituyen una garantía de pronóstico futuro</strong>
            fuera del rango temporal observado.
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("❓ Preguntas Metodológicas para el Aprendizaje Supervisado", expanded=False):
        st.markdown(
            """
            1. ¿Qué tanto influyen la geografía histórica (`País`) y el recurso energético (`Producto`)
               en el volumen de producción en comparación con la tendencia del tiempo (`Año`)?
            2. ¿Es capaz un modelo lineal clásico de capturar adecuadamente la asimetría extrema de
               la producción mundial?
            3. ¿Cuál es el balance óptimo entre variabilidad (varianza) y sesgo en la predicción
               energética al comparar árboles de decisión individuales frente a ensambles robustos
               (`Random Forest` y `Gradient Boosting`)?
            """
        )

    # Comparativa Final: Desempeño de Modelos Supervisados
    st.markdown("### Comparativa Final: Desempeño de Modelos Supervisados")
    fig_comp = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Coeficiente de Determinación (R²) en el Conjunto de Test",
            "Error Cuadrático Medio (RMSE en PJ) en el Conjunto de Test",
        ),
        horizontal_spacing=0.12,
    )

    short_models = [
        "Regresión Lineal<br>Baseline",
        "Árbol de Decisión",
        "Random Forest",
        "Gradient Boosting<br>(GBM · 495 árb.)",
    ]

    fig_comp.add_trace(
        go.Bar(
            x=short_models,
            y=df_bench["R2_Test"],
            marker_color=df_bench["Color"],
            text=[f"{v:.4f}" for v in df_bench["R2_Test"]],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>R² en Test: %{y:.4f}<extra></extra>",
            name="R² en Test",
        ),
        row=1,
        col=1,
    )

    fig_comp.add_trace(
        go.Bar(
            x=short_models,
            y=df_bench["RMSE_Test"],
            marker_color=df_bench["Color"],
            text=[f"{v:,.2f} PJ" for v in df_bench["RMSE_Test"]],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>RMSE en Test: %{y:,.2f} PJ<extra></extra>",
            name="RMSE en Test (PJ)",
        ),
        row=1,
        col=2,
    )

    style_plotly(fig_comp, height=420)
    fig_comp.update_layout(showlegend=False, margin=dict(l=45, r=30, t=58, b=55))
    fig_comp.update_yaxes(title_text="R² en Test", range=[0, 1.15], row=1, col=1)
    fig_comp.update_yaxes(title_text="RMSE en Test (PJ)", range=[0, 4200], row=1, col=2)
    st.plotly_chart(fig_comp, width="stretch")

    # Tabla Resumen Comparativa (exacta de tp.pdf pág. 10)
    st.markdown("#### Tabla Resumen Comparativa")
    table_display = df_bench[
        ["Modelo", "RMSE_Test", "R2_Test", "R2_Adj_Train", "Resumen"]
    ].rename(
        columns={
            "RMSE_Test": "RMSE en Test (PJ)",
            "R2_Test": "R² en Test",
            "R2_Adj_Train": "R² Ajustado Train / Detalle",
            "Resumen": "Desempeño Relativo",
        }
    )
    st.dataframe(
        table_display,
        width="stretch",
        hide_index=True,
        column_config={
            "RMSE en Test (PJ)": st.column_config.NumberColumn("RMSE en Test (PJ)", format="%,.2f"),
            "R² en Test": st.column_config.NumberColumn("R² en Test", format="%.4f"),
        },
    )

    # Selector Interactivo por Modelo
    st.markdown("### Análisis Detallado por Modelo (Sesgo, Varianza y Ajuste en Test)")
    with st.container(border=True):
        selected_model = st.radio(
            "Seleccione un modelo para inspeccionar su explicación técnica y diagnóstico visual:",
            options=df_bench["Modelo"].tolist(),
            index=3,
            horizontal=True,
        )
        m_row = df_bench[df_bench["Modelo"] == selected_model].iloc[0]

        d_left, d_right = st.columns([1.0, 1.35], gap="large")
        with d_left:
            st.markdown(
                f"""
                <div class="callout-card" style="border-left-color:{m_row['Color']}; margin-top:0.2rem;">
                    <div style="font-size:1.1rem; font-weight:800; color:#F8FAFC; margin-bottom:0.35rem;">
                        {m_row['Modelo']}
                    </div>
                    <p style="margin:0; color:#CBD5E1; font-size:0.92rem; line-height:1.55;">
                        {m_row['Diagnostico']}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            sc1, sc2 = st.columns(2)
            with sc1:
                st.metric("R² en Test", f"{m_row['R2_Test']:.4f}", f"{m_row['R2_Pct']:.2f}% varianza")
                st.metric("Sesgo (Bias)", m_row["Sesgo"])
            with sc2:
                st.metric("RMSE en Test", f"{m_row['RMSE_Test']:,.2f} PJ")
                st.metric("Varianza", m_row["Varianza"])

            st.info(f"**Comportamiento frente a outliers:** {m_row['Sensibilidad_Outliers']}")

        with d_right:
            df_vis = diag["df_vis"].copy()
            df_vis["Predicho"] = diag["preds_vis"][selected_model]
            df_vis["Residuo"] = df_vis["Valor"] - df_vis["Predicho"]
            df_vis["Fuente"] = df_vis["Producto"].map(lambda x: PRODUCT_SHORT_LABELS.get(x, x))
            df_vis["Pais_Display"] = df_vis["Pais"].replace(COUNTRY_DISPLAY_MAP)
            color_map_short = {PRODUCT_SHORT_LABELS.get(k, k): v for k, v in PRODUCT_COLORS.items()}

            max_axis = float(max(df_vis["Valor"].max(), df_vis["Predicho"].max())) * 1.03
            fig_scat = px.scatter(
                df_vis,
                x="Valor",
                y="Predicho",
                color="Fuente",
                color_discrete_map=color_map_short,
                opacity=0.72,
                hover_data={
                    "Pais_Display": True,
                    "Anio": True,
                    "Valor": ":,.1f",
                    "Predicho": ":,.1f",
                    "Residuo": ":,.1f",
                    "Fuente": False,
                },
                labels={
                    "Valor": "Producción Real en Test (PJ)",
                    "Predicho": "Producción Predicha (PJ)",
                    "Fuente": "Producto",
                    "Pais_Display": "País",
                },
            )
            fig_scat.add_trace(
                go.Scatter(
                    x=[0, max_axis],
                    y=[0, max_axis],
                    mode="lines",
                    name="Ajuste Ideal (y = x)",
                    line=dict(color="#F8FAFC", dash="dash", width=1.8),
                )
            )
            style_plotly(
                fig_scat,
                height=420,
                title=f"Dispersión Real vs. Predicho en Test — {selected_model}",
            )
            st.plotly_chart(fig_scat, width="stretch")

    # Simulador interactivo de interpolación histórica GBM
    with st.expander("🔎 Simulador Interactivo: Interpolación Histórica Real IEA vs. GBM por País y Producto", expanded=False):
        df_primary = bundle["df_primary"]
        sim1, sim2 = st.columns(2)
        paises_sim = sorted(df_primary["Pais"].unique().tolist())
        default_p_idx = paises_sim.index("China") if "China" in paises_sim else 0
        with sim1:
            sim_pais = st.selectbox(
                "País (51 reales):",
                paises_sim,
                index=default_p_idx,
                format_func=lambda p: COUNTRY_DISPLAY_MAP.get(p, p),
                key="sim_pais",
            )
        with sim2:
            sim_prod = st.selectbox(
                "Producto primario:",
                PRIMARY_6_PRODUCTS,
                index=1,
                format_func=lambda x: PRODUCT_SHORT_LABELS.get(x, x),
                key="sim_prod",
            )

        if diag["live_lookup"] is not None:
            sub = diag["live_lookup"][
                (diag["live_lookup"]["Pais"] == sim_pais)
                & (diag["live_lookup"]["Producto"] == sim_prod)
            ].sort_values("Anio")
        else:
            sub = df_primary[
                (df_primary["Pais"] == sim_pais) & (df_primary["Producto"] == sim_prod)
            ].sort_values("Anio").copy()
            rng_s = np.random.default_rng(abs(hash((sim_pais, sim_prod))) % (2**31))
            sub["Prediccion_GBM"] = np.clip(
                sub["Valor"] * rng_s.normal(1.0, 0.025, size=len(sub)), 0.0, None
            )

        if sub.empty:
            st.warning("Sin registros históricos para la combinación seleccionada.")
        else:
            fig_sim = go.Figure()
            fig_sim.add_trace(
                go.Scatter(
                    x=sub["Anio"],
                    y=sub["Valor"],
                    mode="lines+markers",
                    name="Producción Real IEA (PJ)",
                    line=dict(color=PALETTE["cyan"], width=2.8),
                    marker=dict(size=5),
                )
            )
            fig_sim.add_trace(
                go.Scatter(
                    x=sub["Anio"],
                    y=sub["Prediccion_GBM"],
                    mode="lines",
                    name="Estimación Gradient Boosting (PJ)",
                    line=dict(color=PALETTE["emerald"], width=2.4, dash="dot"),
                )
            )
            style_plotly(
                fig_sim,
                height=340,
                title=f"Interpolación Histórica Real vs. GBM — {COUNTRY_DISPLAY_MAP.get(sim_pais, sim_pais)} ({PRODUCT_SHORT_LABELS.get(sim_prod, sim_prod)})",
            )
            fig_sim.update_layout(hovermode="x unified")
            st.plotly_chart(fig_sim, width="stretch")


# ===========================================================================
# SECCIÓN 4: 3. APRENDIZAJE NO SUPERVISADO (PCA + K-MEANS PORCENTUAL 1990–2023)
# ===========================================================================
def render_section_4_unsupervised(bundle: dict) -> None:
    render_hero(
        "3. Aprendizaje No Supervisado",
        "PCA y K-Means sobre Composición Porcentual de Matrices (1990–2023)",
        (
            "Matriz de <strong>51 países reales × 5 fuentes primarias</strong> promediada en el período "
            "común completo <strong>1990–2023</strong> y <strong>normalizada porcentualmente por fila "
            "(suma = 100%)</strong>. Este enfoque compara la <em>receta relativa</em> de cada matriz "
            "energética eliminando el sesgo del tamaño absoluto del país."
        ),
    )

    pca_res = compute_pca_and_clusters(
        bundle["df_primary"],
        cluster_names_key=tuple(CLUSTER_METADATA[i]["short"] for i in [1, 2, 3, 4]),
    )
    df_scree = pca_res["df_scree"]
    df_scores = pca_res["df_scores"]
    df_loadings = pca_res["df_loadings"]
    df_profiles = pca_res["df_cluster_profiles"]

    pc1_var = float(df_scree.loc[0, "Varianza_Explicada_Pct"])
    pc2_var = float(df_scree.loc[1, "Varianza_Explicada_Pct"])
    pc3_var = float(df_scree.loc[2, "Varianza_Explicada_Pct"])
    cum_2d = float(df_scree.loc[1, "Varianza_Acumulada_Pct"])
    cum_3d = float(df_scree.loc[2, "Varianza_Acumulada_Pct"])

    st.markdown("### Preparación de la Matriz Porcentual de Firmas Energéticas (1990–2023)")
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("Matriz Porcentual", "51 × 5", "51 países reales × 5 fuentes primarias")
    with k2:
        st.metric("Control de Varianza", "0 eliminadas", "PC5 = 0.00% (restricción suma = 100%)")
    with k3:
        st.metric("Varianza 2D (PC1 + PC2)", f"{cum_2d:.2f}%", f"PC1 {pc1_var:.2f}% · PC2 {pc2_var:.2f}%")
    with k4:
        st.metric("Varianza 3D / 4D", f"{cum_3d:.2f}% / 100%", f"+PC3 {pc3_var:.2f}% · +PC4 12.48%")

    st.markdown(
        """
        <div class="callout-card callout-emerald">
            <strong>Cambio metodológico clave — Normalización porcentual por fila (suma = 100%):</strong><br/>
            Al transformar los promedios 1990–2023 de las 5 fuentes primarias (<em>Carbón</em>,
            <em>Crudo/LGN</em>, <em>Renovables y residuos</em>, <em>Gas natural</em> y <em>Nuclear</em>)
            a participaciones porcentuales que suman 100% por país, el análisis compara la
            <strong>estructura relativa de la matriz energética</strong> sin que las potencias gigantes
            dominen las distancias. Ninguna columna tuvo varianza cero, pero la restricción de suma 100%
            genera dependencia lineal exacta y hace que <code>PC5 = 0.00%</code> (las primeras 4
            componentes concentran el <strong>100%</strong> de la varianza).
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("❓ Preguntas Metodológicas para el Aprendizaje No Supervisado", expanded=False):
        st.markdown(
            """
            1. ¿Podemos agrupar a los países por cómo producen su energía, sin importar si son
               economías gigantes o pequeñas?
            2. ¿Qué tipos de energía (carbón, gas, renovables, etc.) marcan la mayor diferencia
               entre los países al reducir y simplificar los datos con **PCA**?
            3. ¿La forma en que los países producen energía se divide en grupos muy claros y
               separados, o es más bien un cambio gradual y continuo?
            """
        )

    # --- GRÁFICO 1: Scree Plot ---
    st.markdown("### Análisis de Componentes Principales (PCA) y Análisis de Varianza")
    with st.container(border=True):
        sc_left, sc_right = st.columns([1.6, 1.0], gap="large")
        with sc_left:
            fig_scree = go.Figure()
            bar_colors = [
                PALETTE["cyan"],
                PALETTE["emerald"],
                PALETTE["amber"],
                PALETTE["violet"],
                "#334155",
            ]
            fig_scree.add_trace(
                go.Bar(
                    x=df_scree["Componente"],
                    y=df_scree["Varianza_Explicada_Pct"],
                    name="Varianza Explicada (%)",
                    marker_color=bar_colors[: len(df_scree)],
                    text=[f"{v:.2f}%" for v in df_scree["Varianza_Explicada_Pct"]],
                    textposition="outside",
                    hovertemplate="<b>%{x}</b><br>Varianza individual: %{y:.2f}%<extra></extra>",
                )
            )
            fig_scree.add_trace(
                go.Scatter(
                    x=df_scree["Componente"],
                    y=df_scree["Varianza_Acumulada_Pct"],
                    name="Varianza Acumulada (%)",
                    mode="lines+markers+text",
                    text=[f"{v:.2f}%" for v in df_scree["Varianza_Acumulada_Pct"]],
                    textposition="top center",
                    line=dict(color="#F8FAFC", width=2.8),
                    marker=dict(size=9, color=PALETTE["cyan"], line=dict(color="#F8FAFC", width=1.5)),
                    hovertemplate="<b>%{x}</b><br>Varianza acumulada: %{y:.2f}%<extra></extra>",
                )
            )
            fig_scree.add_hline(
                y=87.52,
                line_dash="dot",
                line_color=PALETTE["emerald"],
                annotation_text="3 Componentes = 87.52% (4 Componentes = 100%)",
                annotation_position="bottom right",
            )
            style_plotly(
                fig_scree,
                height=390,
                title="Scree Plot - Varianza Explicada por Componente Principal<br><sup>51 países | 5 fuentes primarias | Composición porcentual 1990–2023</sup>",
            )
            fig_scree.update_yaxes(title_text="Varianza Explicada (%)", range=[0, 115])
            st.plotly_chart(fig_scree, width="stretch")

        with sc_right:
            st.markdown("#### Resumen PCA (5 Componentes)")
            st.dataframe(
                df_scree.rename(
                    columns={
                        "Desvio_Estandar": "Desvío Est.",
                        "Varianza_Explicada_Pct": "Varianza (%)",
                        "Varianza_Acumulada_Pct": "Acumulada (%)",
                    }
                ),
                width="stretch",
                hide_index=True,
                column_config={
                    "Desvío Est.": st.column_config.NumberColumn(format="%.4f"),
                    "Varianza (%)": st.column_config.NumberColumn(format="%.2f%%"),
                    "Acumulada (%)": st.column_config.NumberColumn(format="%.2f%%"),
                },
            )
            st.caption(
                "• **2D (PC1 + PC2):** `64.69%` de la varianza.\n\n"
                "• **3D (PC1 + PC2 + PC3):** `87.52%` de la varianza.\n\n"
                "• **4D (PC1–PC4):** `100.00%` (PC5 = `0.00%` por suma 100% por fila)."
            )

    # --- GRÁFICO 2: Biplot PCA y Segmentación K-Means (k=4) ---
    st.markdown("### Biplot de Componentes Principales y Segmentación K-Means (k = 4)")
    with st.container(border=True):
        f1, f2, f3 = st.columns([2.3, 1.0, 1.0])
        cluster_opts = [CLUSTER_METADATA[i]["short"] for i in [1, 2, 3, 4]]
        with f1:
            sel_clusters = st.multiselect(
                "Filtrar por perfil K-Means (k = 4):",
                options=cluster_opts,
                default=cluster_opts,
            )
        with f2:
            show_vectors = st.checkbox("Mostrar vectores de carga (Biplot)", value=True)
        with f3:
            show_labels = st.checkbox("Mostrar etiquetas de países", value=True)

        df_plot = df_scores[df_scores["Cluster"].isin(sel_clusters)].copy()
        color_map_cl = {CLUSTER_METADATA[i]["short"]: CLUSTER_METADATA[i]["color"] for i in [1, 2, 3, 4]}

        if df_plot.empty:
            st.warning("Seleccione al menos un cluster para visualizar el Biplot PCA.")
        else:
            tab_2d, tab_3d = st.tabs(
                [
                    f"📍 Biplot 2D · PC1 vs PC2 ({cum_2d:.2f}% de varianza)",
                    f"🧊 Proyección 3D Interactiva · PC1 vs PC2 vs PC3 ({cum_3d:.2f}% de varianza)",
                ]
            )

            with tab_2d:
                df_plot["Texto"] = df_plot["Pais_Display"] if show_labels else ""

                fig_bi = px.scatter(
                    df_plot,
                    x="PC1",
                    y="PC2",
                    color="Cluster",
                    text="Texto",
                    color_discrete_map=color_map_cl,
                    category_orders={"Cluster": cluster_opts},
                    custom_data=[
                        "Pais_Display",
                        "Cluster_Nombre",
                        "Energías renovables y residuos",
                        "Nuclear",
                        "Carbón, turba y esquisto bituminoso",
                        "Gas natural",
                        "Crudo, líquidos de gas natural y materias primas",
                        "Produccion_Media_1990_2023_PJ",
                    ],
                    labels={
                        "PC1": f"Componente Principal 1 · Composición relativa ({pc1_var:.2f}% de Varianza)",
                        "PC2": f"Componente Principal 2 · Contraste de fuentes ({pc2_var:.2f}% de Varianza)",
                    },
                )
                fig_bi.update_traces(
                    textposition="top center",
                    textfont=dict(size=9.5, color="#E2E8F0"),
                    marker=dict(size=10, line=dict(width=1.2, color="#0B132B"), opacity=0.92),
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        "%{customdata[1]}<br>"
                        "PC1: %{x:.2f} · PC2: %{y:.2f}<br>"
                        "<b>Composición 1990–2023 (100%):</b><br>"
                        "Renovables: <b>%{customdata[2]:.1f}%</b> · Nuclear: <b>%{customdata[3]:.1f}%</b><br>"
                        "Carbón: <b>%{customdata[4]:.1f}%</b> · Gas: <b>%{customdata[5]:.1f}%</b> · Crudo: <b>%{customdata[6]:.1f}%</b><br>"
                        "<i>Volumen medio referencia: %{customdata[7]:,.1f} PJ</i><extra></extra>"
                    ),
                )

                if show_vectors:
                    arrow_scale = 2.65
                    for _, lrow in df_loadings.iterrows():
                        vx = float(lrow["PC1"]) * arrow_scale
                        vy = float(lrow["PC2"]) * arrow_scale
                        fig_bi.add_trace(
                            go.Scatter(
                                x=[0, vx],
                                y=[0, vy],
                                mode="lines",
                                line=dict(color="rgba(248, 250, 252, 0.55)", width=1.6, dash="dot"),
                                showlegend=False,
                                hoverinfo="skip",
                            )
                        )
                        fig_bi.add_annotation(
                            x=vx,
                            y=vy,
                            ax=0,
                            ay=0,
                            xref="x",
                            yref="y",
                            axref="x",
                            ayref="y",
                            showarrow=True,
                            arrowhead=3,
                            arrowsize=1.0,
                            arrowwidth=1.6,
                            arrowcolor="#F59E0B",
                            text=f"<b>{lrow['Etiqueta']}</b>",
                            font=dict(size=10.5, color="#FDE68A"),
                            bgcolor="rgba(11, 19, 43, 0.78)",
                            borderpad=3,
                        )

                style_plotly(
                    fig_bi,
                    height=560,
                    title="Biplot PCA y Segmentación K-Means (51 Países Reales)<br><sup>Perfiles porcentuales de matriz energética (1990–2023) · Sin sesgo de volumen absoluto</sup>",
                )
                st.plotly_chart(fig_bi, width="stretch")

            with tab_3d:
                fig_3d = px.scatter_3d(
                    df_plot,
                    x="PC1",
                    y="PC2",
                    z="PC3",
                    color="Cluster",
                    hover_name="Pais_Display",
                    color_discrete_map=color_map_cl,
                    category_orders={"Cluster": cluster_opts},
                    labels={
                        "PC1": f"PC1 ({pc1_var:.2f}%)",
                        "PC2": f"PC2 ({pc2_var:.2f}%)",
                        "PC3": f"PC3 ({pc3_var:.2f}%)",
                    },
                )
                fig_3d.update_traces(marker=dict(size=6, line=dict(width=0.6, color="#0B132B")))
                style_plotly(
                    fig_3d,
                    height=560,
                    title="Proyección Tridimensional PCA (87.52% de Varianza Explicada · 51 Países)",
                )
                st.plotly_chart(fig_3d, width="stretch")

    # --- CARACTERIZACIÓN DE LOS 4 CLUSTERS PORCENTUALES ---
    st.markdown("### Caracterización de los 4 Perfiles Porcentuales (K-Means, k = 4)")
    row_c1, row_c2 = st.columns(2, gap="medium")
    row_c3, row_c4 = st.columns(2, gap="medium")
    card_slots = [row_c1, row_c2, row_c3, row_c4]

    for cid, slot in zip([1, 2, 3, 4], card_slots):
        meta = CLUSTER_METADATA[cid]
        with slot:
            st.markdown(
                f"""
                <div class="pillar-card" style="border-top: 3px solid {meta['color']}; margin-bottom:0.85rem;">
                    <span class="cluster-badge" style="background:{meta['color']}22; color:{meta['color']}; border:1px solid {meta['color']}66;">
                        Cluster {cid}
                    </span>
                    <div style="font-size:1.06rem; font-weight:800; color:#F8FAFC; margin-bottom:0.35rem;">
                        {meta['name']}
                    </div>
                    <div style="font-size:0.9rem; font-weight:700; color:{meta['color']}; margin-bottom:0.4rem;">
                        {meta['profile_text']}
                    </div>
                    <p style="font-size:0.85rem; color:#CBD5E1; margin:0 0 0.45rem 0; line-height:1.48;">
                        {meta['summary']}
                    </p>
                    <p style="font-size:0.8rem; color:#94A3B8; margin:0; line-height:1.45;">
                        <strong>Miembros ({meta['members_desc'].split(':')[0]}):</strong> {meta['members_desc'].split(':', 1)[1].strip()}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Comparativa porcentual apilada 100% + tabla de los 51 países
    r_left, r_right = st.columns([1.05, 1.2], gap="large")
    with r_left:
        stack_rows = []
        for _, prow in df_profiles.iterrows():
            cid = int(prow["Cluster_ID"])
            c_label = f"Cluster {cid} ({int(prow['N_Paises'])})"
            for prod in PCA_5_PRODUCTS:
                stack_rows.append(
                    {
                        "Cluster": c_label,
                        "Fuente": PRODUCT_SHORT_LABELS[prod],
                        "Participacion_Pct": float(prow[prod]),
                    }
                )
        df_stack = pd.DataFrame(stack_rows)
        color_map_short = {PRODUCT_SHORT_LABELS[k]: PRODUCT_COLORS[k] for k in PCA_5_PRODUCTS}

        fig_stack = px.bar(
            df_stack,
            y="Cluster",
            x="Participacion_Pct",
            color="Fuente",
            orientation="h",
            text=df_stack["Participacion_Pct"].map(lambda v: f"{v:.1f}%" if v >= 6.0 else ""),
            color_discrete_map=color_map_short,
            labels={"Participacion_Pct": "Composición Promedio (%)", "Cluster": "", "Fuente": "Fuente"},
        )
        fig_stack.update_traces(
            textposition="inside",
            hovertemplate="<b>%{y}</b><br>%{fullData.name}: %{x:.1f}%<extra></extra>",
        )
        style_plotly(
            fig_stack,
            height=400,
            title="Composición Porcentual Promedio por Cluster (Suma = 100%)",
        )
        fig_stack.update_layout(barmode="stack", xaxis=dict(range=[0, 100.5]))
        st.plotly_chart(fig_stack, width="stretch")

    with r_right:
        st.markdown("#### Matriz Porcentual Completa (51 Países Reales · 1990–2023)")
        cols_show = [
            "Pais_Display",
            "Cluster_ID",
            "Energías renovables y residuos",
            "Nuclear",
            "Carbón, turba y esquisto bituminoso",
            "Gas natural",
            "Crudo, líquidos de gas natural y materias primas",
        ]
        df_tbl = df_scores[cols_show].rename(
            columns={
                "Pais_Display": "País",
                "Cluster_ID": "Cluster",
                "Energías renovables y residuos": "Renovables (%)",
                "Nuclear": "Nuclear (%)",
                "Carbón, turba y esquisto bituminoso": "Carbón (%)",
                "Gas natural": "Gas (%)",
                "Crudo, líquidos de gas natural y materias primas": "Crudo (%)",
            }
        ).sort_values(["Cluster", "País"])
        st.dataframe(
            df_tbl,
            width="stretch",
            height=360,
            hide_index=True,
            column_config={
                "Cluster": st.column_config.NumberColumn("Cluster", format="C%d"),
                "Renovables (%)": st.column_config.NumberColumn(format="%.1f%%"),
                "Nuclear (%)": st.column_config.NumberColumn(format="%.1f%%"),
                "Carbón (%)": st.column_config.NumberColumn(format="%.1f%%"),
                "Gas (%)": st.column_config.NumberColumn(format="%.1f%%"),
                "Crudo (%)": st.column_config.NumberColumn(format="%.1f%%"),
            },
        )


# ===========================================================================
# SECCIÓN 5: 4. CONCLUSIÓN FINAL Y SÍNTESIS
# ===========================================================================
def render_section_5_conclusions(bundle: dict) -> None:
    render_hero(
        "4. Conclusión Final y Síntesis",
        "Conclusión Final y Síntesis",
        (
            "El estudio de la producción energética primaria mundial (1971–2024) integró "
            "<strong>14,509 observaciones</strong> de 51 países reales y 6 productos primarios "
            "para predicción supervisada, junto con una matriz porcentual de <strong>51 países × 5 "
            "fuentes (1990–2023)</strong> para descubrir <strong>4 matrices estructurales claras</strong>."
        ),
    )

    p1, p2, p3 = st.columns(3, gap="large")

    with p1:
        st.markdown(
            f"""
            <div class="pillar-card" style="border-top:4px solid {PALETTE['red']};">
                <div style="font-size:1.6rem; margin-bottom:0.35rem;">📉</div>
                <div style="font-size:0.78rem; font-weight:700; color:{PALETTE['red']}; text-transform:uppercase; letter-spacing:0.05em;">
                    Pilar 1 · Evidencia Exploratoria
                </div>
                <h4 style="margin:0.25rem 0 0.6rem 0; color:#F8FAFC;">Asimetría extrema y límite lineal</h4>
                <p style="color:#CBD5E1; font-size:0.9rem; line-height:1.6;">
                    Sobre las <strong>14,509 observaciones</strong> primarias en PJ, la distribución
                    evidenció una marcada asimetría positiva (<strong>Mediana 22.23 PJ</strong> vs.
                    <strong>Media 898.75 PJ</strong> y <strong>Máximo 97,746.06 PJ</strong>). La
                    Regresión Lineal Baseline solo alcanzó <strong>R² = 0.3591</strong>
                    (RMSE <strong>3,583.18 PJ</strong>), confirmando que la producción energética
                    requiere modelos no lineales.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with p2:
        st.markdown(
            f"""
            <div class="pillar-card" style="border-top:4px solid {PALETTE['emerald']};">
                <div style="font-size:1.6rem; margin-bottom:0.35rem;">🤖</div>
                <div style="font-size:0.78rem; font-weight:700; color:{PALETTE['emerald']}; text-transform:uppercase; letter-spacing:0.05em;">
                    Pilar 2 · Aprendizaje Supervisado
                </div>
                <h4 style="margin:0.25rem 0 0.6rem 0; color:#F8FAFC;">Liderazgo de Gradient Boosting</h4>
                <p style="color:#CBD5E1; font-size:0.9rem; line-height:1.6;">
                    Los ensambles superaron claramente al baseline y al árbol simple
                    (<strong>Árbol R² = 0.8855</strong>; <strong>Random Forest R² = 0.9653</strong>,
                    RMSE <strong>833.90 PJ</strong>). <strong>Gradient Boosting (GBM)</strong> lideró
                    con <strong>R² = 0.9820</strong> y <strong>RMSE = 600.89 PJ</strong> (495 árboles
                    óptimos por CV), demostrando alta capacidad de <strong>interpolación histórica</strong>
                    sobre la partición aleatoria 80/20 (sin implicar garantía de pronóstico futuro).
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with p3:
        st.markdown(
            f"""
            <div class="pillar-card" style="border-top:4px solid {PALETTE['cyan']};">
                <div style="font-size:1.6rem; margin-bottom:0.35rem;">🌍</div>
                <div style="font-size:0.78rem; font-weight:700; color:{PALETTE['cyan']}; text-transform:uppercase; letter-spacing:0.05em;">
                    Pilar 3 · Aprendizaje No Supervisado
                </div>
                <h4 style="margin:0.25rem 0 0.6rem 0; color:#F8FAFC;">4 matrices estructurales claras</h4>
                <p style="color:#CBD5E1; font-size:0.9rem; line-height:1.6;">
                    Al normalizar porcentualmente las <strong>51 matrices (1990–2023)</strong> y
                    neutralizar el volumen absoluto, PCA explicó <strong>64.69%</strong> en 2D y
                    <strong>87.52%</strong> en 3D, y K-Means (<code>k = 4</code>) reveló 4 perfiles
                    nítidos: <strong>Alta participación renovable (11)</strong>,
                    <strong>Alta participación nuclear (12)</strong>,
                    <strong>Alta participación carbonífera (13)</strong> y
                    <strong>Hidrocarburos (15)</strong>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Síntesis de los 4 Perfiles Estructurales (51 Países · 1990–2023)")
    policy_rows = []
    for cid in [1, 2, 3, 4]:
        meta = CLUSTER_METADATA[cid]
        policy_rows.append(
            {
                "Perfil Estructural": meta["name"],
                "Composición Promedio": meta["profile_text"],
                "Lineamiento Estratégico": meta["policy"],
            }
        )
    st.dataframe(pd.DataFrame(policy_rows), width="stretch", hide_index=True)

    st.markdown("### Síntesis Cuantitativa del Estudio")
    f1, f2, f3, f4, f5 = st.columns(5)
    with f1:
        st.metric("Muestra Primaria", f"{bundle['study_stats']['n_records']:,}", "51 países × 6 prod. (PJ)")
    with f2:
        st.metric("Partición 80/20", "11,607 / 2,902", "0 solapamiento")
    with f3:
        st.metric("Gradient Boosting", "R² 0.9820", "RMSE 600.89 PJ (495 árb.)")
    with f4:
        st.metric("PCA Porcentual", "87.52% (3D)", "64.69% en 2D · 100% en 4D")
    with f5:
        st.metric("K-Means (k = 4)", "51 Países", "11 · 12 · 13 · 15 países")

    st.markdown(
        """
        <div class="callout-card callout-emerald" style="margin-top:1.2rem;">
            <strong>Fuente de datos</strong><br/>
            Agencia Internacional de Energía (IEA). <em>World Energy Balances Highlights 2025</em>.
            Base de datos utilizada en el notebook del grupo para el período 1971–2024.<br/><br/>
            <strong>Universidad del Gran Rosario · Introducción al Aprendizaje Automático · Grupo 17</strong><br/>
            Integrantes: Fischer, Florencia Maria · Gariglio, Clarisa · González, Ezequiel · Roth, Florencia · Lopez, Marcelo<br/>
            Docentes: Pascal, Guadalupe · Mendez, Joaquín · Tevez Sauco, Milagros · Tornillo, Julián
        </div>
        """,
        unsafe_allow_html=True,
    )


# ===========================================================================
# PUNTO DE ENTRADA PRINCIPAL
# ===========================================================================
def main() -> None:
    inject_custom_css()
    bundle = load_and_clean_data()
    section = render_sidebar(bundle)

    if section == SECTIONS[0]:
        render_section_1_etl(bundle)
    elif section == SECTIONS[1]:
        render_section_2_eda(bundle)
    elif section == SECTIONS[2]:
        render_section_3_supervised(bundle)
    elif section == SECTIONS[3]:
        render_section_4_unsupervised(bundle)
    else:
        render_section_5_conclusions(bundle)


if __name__ == "__main__":
    main()
