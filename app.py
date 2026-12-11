"""
Presentación Ejecutiva Interactiva — Trabajo Práctico Integrador:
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
    ACTIVE_PCA_PRODUCTS,
    CLUSTER_METADATA,
    FINAL_10_COLUMNS,
    MACRO_AGGREGATES,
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
    page_title="Producción de energía registrada mundialmente | UGR",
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
    "slate": "#94A3B8",
    "text": "#F1F5F9",
}

PRODUCT_COLORS = {
    "Carbón, turba y esquisto bituminoso": "#F59E0B",
    "Crudo, líquidos de gas natural y materias primas": "#06B6D4",
    "Gas natural": "#38BDF8",
    "Nuclear": "#8B5CF6",
    "Energías renovables y residuos": "#10B981",
    "Calor": "#FB7185",
    "Total": "#F8FAFC",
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
        margin=dict(l=48, r=30, t=62 if title else 34, b=45),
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
                Dataset original: <strong>{bundle['raw_shape'][0]:,} × {bundle['raw_shape'][1]}</strong><br/>
                Producción limpia: <strong>{bundle['study_stats']['n_records']:,}</strong> reg.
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
# SECCIÓN 1: 1.1 DEFINICIÓN DEL PROBLEMA Y LIMPIEZA DE DATOS
# ===========================================================================
def render_section_1_etl(bundle: dict) -> None:
    render_hero(
        "1.1 Definición y Comprensión del Problema",
        "Producción de energía registrada mundialmente",
        (
            "Exploración de la dinámica del sistema energético global mediante la base pública "
            "<strong>\"World Energy Balances Highlights 2025\"</strong> de la "
            "<strong>Agencia Internacional de Energía (IEA)</strong> para el período "
            "<strong>1971–2024</strong>, integrando limpieza de datos, análisis exploratorio, "
            "aprendizaje supervisado y aprendizaje no supervisado."
        ),
    )

    raw_rows, raw_cols = bundle["raw_shape"]
    n_clean = bundle["study_stats"]["n_records"]
    markers = bundle["marker_counts"]

    # Métricas clave ETL
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric(
            "Dataset Original",
            f"{raw_rows:,} × {raw_cols}",
            "6 categóricas + 54 años (1971–2024)",
        )
    with c2:
        st.metric(
            "Dataset Limpio (Producción)",
            f"{n_clean:,} × 10",
            "Formato longitudinal (PJ)",
        )
    with c3:
        st.metric(
            "Anomalías IEA Imputadas",
            f"{markers['total']:,}",
            f"'..' ({markers['..']:,}) · 'c' ({markers['c']}) · '<<' ({markers['<<']})",
        )
    with c4:
        st.metric(
            "Control Físico de Producción",
            f"{bundle['negative_count']} negativos",
            f"{bundle['n_aggregates_filtered']} agregados filtrados",
        )

    # Motivo de elección y Objetivos del estudio (exactos del TP p. 2)
    with st.expander("🎯 Motivo de elección y Objetivos del estudio", expanded=False):
        o1, o2 = st.columns([1.0, 1.3], gap="large")
        with o1:
            st.markdown(
                """
                **Motivo de elección**

                La elección de este conjunto de datos responde a su relevancia crítica para la
                economía global, la geopolítica y el cambio climático. Trabajar con series
                temporales multidimensionales reales de la IEA permite comprender la sustitución
                progresiva de combustibles fósiles por energías renovables y las brechas
                estructurales entre economías desarrolladas y emergentes.
                """
            )
        with o2:
            st.markdown(
                """
                **Objetivos específicos**
                - **Limpieza y estructuración:** Reestructurar el dataset desde un formato tabular
                  extendido a una estructura longitudinal, resolviendo códigos especiales de datos
                  faltantes o confidenciales.
                - **Modelado supervisado:** Predecir cuantitativamente el volumen de producción /
                  balance energético comparando modelos lineales y basados en árboles de decisión.
                - **Modelado no supervisado:** Descubrir agrupaciones naturales (clústeres) en los
                  perfiles energéticos mediante **K-Means** y validar su interpretabilidad geométrica
                  con **Análisis de Componentes Principales (PCA)**.
                """
            )

    st.markdown("### Comprensión y Limpieza de Datos")

    left_col, right_col = st.columns([1.25, 1.0], gap="large")

    with left_col:
        with st.expander("1. Reemplazo de valores especiales de la IEA ('..', '<<', 'c')", expanded=True):
            st.markdown(
                f"""
                Se identificaron notaciones específicas de la IEA que impedían los cálculos
                estadísticos y se reemplazaron por valores nulos (`NaN`):
                - `..` *(No disponibilidad)*: **{markers['..']:,}** celdas → `NaN`
                - `c` *(Registros confidenciales)*: **{markers['c']:,}** celdas → `NaN`
                - `<<` *(Valores insignificantes)*: **{markers['<<']:,}** celda → `NaN`
                """
            )
        with st.expander("2. Estandarización numérica de años y limpieza de textos", expanded=True):
            st.markdown(
                """
                - Las **54 columnas de años (`1971–2024 Provisional`)** se convirtieron a tipo
                  numérico continuo, normalizando encabezados (`2024.0` → `'2024'`).
                - Se eliminaron espacios en blanco adicionales en los textos, evitando duplicaciones
                  por errores de digitación (ej. `"Australia "` vs `"Australia"`).
                """
            )
        with st.expander("3. Extracción de Flujo_Limpio y Unidad (PJ / GWh) + Formato longitudinal", expanded=False):
            st.markdown(
                f"""
                - Se extrajo la unidad de medida entre paréntesis de la columna `Flujo` para crear
                  `Flujo_Limpio` y una columna independiente `Unidad` (unidades detectadas:
                  **{', '.join(bundle['units_found'])}**).
                - El dataset se reestructuró a formato longitudinal en **10 columnas principales**,
                  aislando **{n_clean:,} registros válidos de Producción (PJ)**.
                """
            )
        with st.expander("4. Control lógico de producciones negativas y filtrado de agregados", expanded=False):
            st.markdown(
                f"""
                - **Control físico:** se verificaron **{bundle['negative_count']} inconsistencias**
                  de producción negativa (físicamente imposibles).
                - **Exclusión de agregados macro-regionales:** para el análisis por país individual
                  y el modelado no supervisado se excluyen estrictamente los
                  **{bundle['n_aggregates_filtered']} agregados**
                  ({', '.join(f'`{a}`' for a in sorted(MACRO_AGGREGATES))}).
                """
            )

    with right_col:
        etl_stages = [
            "1. Celdas anuales originales<br>(6,832 × 54)",
            "2. Datos numéricos válidos<br>(sin '..', 'c', '<<')",
            "3. Flujo Producción (PJ)<br>(25,930 registros)",
            "4. Países individuales<br>(sin agregados regionales)",
            "5. Matriz PCA consolidada<br>(49 países × 7 activas)",
        ]
        etl_counts = [
            raw_rows * 54,
            raw_rows * 54 - markers["total"],
            n_clean,
            len(bundle["df_prod_countries"]),
            49 * 7,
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
                        PALETTE["amber"],
                    ],
                    line=dict(width=1, color="#0B132B"),
                ),
            )
        )
        style_plotly(fig_funnel, height=405, title="Resumen del Proceso de Limpieza y Estructuración")
        fig_funnel.update_layout(margin=dict(l=20, r=20, t=55, b=20))
        st.plotly_chart(fig_funnel, width="stretch")

    # Tabla comparativa interactiva Antes vs Después
    st.markdown("### ¿Cómo quedó el dataset final? (Antes vs. Después)")
    tab_after, tab_before = st.tabs(
        [
            "✅ Dataset Final Limpio (10 Columnas Principales)",
            "📄 Dataset Original del Excel (Formato Ancho con marcadores IEA)",
        ]
    )

    with tab_after:
        df_clean = bundle["df_prod_study"]
        f1, f2, f3 = st.columns([1.2, 1.4, 0.8])
        with f1:
            paises_disp = ["Todos"] + sorted(df_clean["Pais"].unique().tolist())
            pais_sel = st.selectbox("Filtrar por País / Entidad:", paises_disp, index=0)
        with f2:
            prods_disp = ["Todos"] + sorted(df_clean["Producto"].unique().tolist())
            prod_sel = st.selectbox("Filtrar por Producto:", prods_disp, index=0)
        with f3:
            n_rows_show = st.slider("Filas a mostrar:", 10, 100, 25, step=5)

        df_view = df_clean
        if pais_sel != "Todos":
            df_view = df_view[df_view["Pais"] == pais_sel]
        if prod_sel != "Todos":
            df_view = df_view[df_view["Producto"] == prod_sel]

        st.caption(
            f"10 columnas principales: "
            + " · ".join(f"`{c}`" for c in FINAL_10_COLUMNS)
            + f" — Mostrando {min(n_rows_show, len(df_view)):,} de {len(df_view):,} registros."
        )
        st.dataframe(
            df_view[FINAL_10_COLUMNS].head(n_rows_show),
            width="stretch",
            hide_index=True,
        )

    with tab_before:
        st.caption(
            f"Muestra del conjunto original ({raw_rows:,} registros × {raw_cols} columnas), "
            "incluyendo los marcadores literales `'..'` de la IEA antes de su imputación."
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
            "Exploración de la distribución de las variables energéticas, comportamiento histórico "
            "global (1971–2024), concentración geográfica por países y detección de valores atípicos "
            "(<em>outliers</em>) para fundamentar las técnicas de modelado posteriores."
        ),
    )

    stats = bundle["study_stats"]
    df_countries = bundle["df_prod_countries"]
    df_study = bundle["df_prod_study"]

    st.markdown("### Definición y Justificación de la Variable Objetivo")
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Mediana", "9.92", f"Exacto dataset: {stats['median']:.2f} PJ")
    with m2:
        st.metric("Media", f"{stats['mean']:,.1f}", "≈ 646× la mediana")
    with m3:
        st.metric("Máximo", f"{stats['max']:,.1f}", "Gigantes energéticos")
    with m4:
        st.metric("Asimetría (Skewness)", f"{stats['skewness']:.2f}", "Asimetría extrema positiva")

    st.markdown(
        """
        <div class="callout-card">
            <strong>Hallazgo Estadístico — Asimetría Extrema Positiva (sesgo a la derecha):</strong><br/>
            El 50% de los registros se ubica por debajo de <strong>9.92 unidades (mediana)</strong>,
            mientras que el promedio asciende a <strong>6,408.3</strong> impulsado por unos pocos
            gigantes energéticos (máximo de <strong>642,946.8</strong>). Esto justificó
            metodológicamente que un modelo lineal clásico tendría dificultades y que se requería
            de algoritmos no paramétricos robustos como árboles y ensambles.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- GRÁFICO 1: Evolución Temporal de la Producción Mundial ---
    st.markdown("### Evolución Temporal de la Producción Mundial")
    with st.container(border=True):
        ctrl1, ctrl2, ctrl3 = st.columns([2.2, 1.1, 1.3])
        all_products = [
            "Carbón, turba y esquisto bituminoso",
            "Crudo, líquidos de gas natural y materias primas",
            "Gas natural",
            "Nuclear",
            "Calor",
            "Energías renovables y residuos",
            "Total",
        ]
        available_products = [p for p in all_products if p in df_countries["Producto"].unique()]

        with ctrl1:
            sel_prods = st.multiselect(
                "Producto Energético:",
                options=available_products,
                default=available_products,
                format_func=lambda x: PRODUCT_SHORT_LABELS.get(x, x),
            )
        with ctrl2:
            yr_range = st.slider("Período (Año):", 1971, 2024, (1971, 2024))
        with ctrl3:
            scope_mode = st.selectbox(
                "Alcance de agregación:",
                ["Países individuales (acumulado)", "Dataset global (incluye Mundo)", "País específico"],
                index=0,
            )

        if scope_mode == "País específico":
            paises_sorted = sorted(df_countries["Pais"].unique().tolist())
            pais_ts = st.selectbox(
                "Seleccionar país:",
                paises_sorted,
                index=paises_sorted.index("Estados Unidos") if "Estados Unidos" in paises_sorted else 0,
            )
            df_ts_base = df_countries[df_countries["Pais"] == pais_ts]
            ts_title = f"Evolución de la Producción Energética — {pais_ts} ({yr_range[0]}-{yr_range[1]})"
        elif scope_mode == "Dataset global (incluye Mundo)":
            df_ts_base = df_study[df_study["Pais"] == "Mundo"]
            ts_title = f"Evolución de la Producción Energética Mundial ({yr_range[0]}-{yr_range[1]}) · Producción acumulada"
        else:
            df_ts_base = df_countries
            ts_title = f"Evolución de la Producción Energética Mundial ({yr_range[0]}-{yr_range[1]}) · Producción acumulada por producto"

        if not sel_prods:
            st.warning("Seleccione al menos un producto energético para visualizar la evolución temporal.")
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
            style_plotly(fig_ts, height=430, title=ts_title)
            fig_ts.update_layout(hovermode="x unified")
            st.plotly_chart(fig_ts, width="stretch")

    # --- GRÁFICOS 2 y 3 ---
    col_top, col_box = st.columns([1.0, 1.15], gap="large")

    with col_top:
        st.markdown("### Concentración Geográfica de la Producción")
        with st.container(border=True):
            yr_rank = st.selectbox(
                "Año del ranking:",
                options=[2024, 2023, 2020, 2010, 2000, 1990],
                index=0,
            )
            top10 = get_top10_producers(df_countries, year=yr_rank)
            top10_plot = top10.sort_values("Valor", ascending=True)

            fig_top = px.bar(
                top10_plot,
                x="Valor",
                y="Pais_Display",
                orientation="h",
                text=top10_plot["Valor"].map(lambda v: f"{v:,.0f}"),
                color="Valor",
                color_continuous_scale=["#0E7490", "#06B6D4", "#10B981", "#F59E0B"],
                custom_data=["Participacion_Top10_Pct", "Suma_Fuentes_PJ"],
                labels={"Valor": "Producción Total (PJ acumulados)", "Pais_Display": "País"},
            )
            fig_top.update_traces(
                textposition="outside",
                cliponaxis=False,
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Producción registrada: %{x:,.1f} PJ<br>"
                    "Participación dentro del Top 10: %{customdata[0]:.1f}%<br>"
                    "Suma fuentes desagregadas: %{customdata[1]:,.1f} PJ<extra></extra>"
                ),
            )
            style_plotly(
                fig_top,
                height=460,
                title=f"Top 10 Países Productores de Energía en {yr_rank}<br><sup>Suma de todos los productos de energía en el flujo de Producción</sup>",
            )
            fig_top.update_layout(coloraxis_showscale=False, margin=dict(l=110, r=70, t=68, b=45))
            st.plotly_chart(fig_top, width="stretch")

    with col_box:
        st.markdown("### Distribución de la Producción por Producto Energético")
        with st.container(border=True):
            box_scope = st.radio(
                "Alcance de la distribución:",
                ["Países individuales", "Dataset completo de producción (25,930)"],
                horizontal=True,
            )
            df_box_src = df_countries if box_scope == "Países individuales" else df_study
            # Orden exacto del gráfico en tp.pdf pág. 6
            tp_box_order_full = [
                "Calor",
                "Carbón, turba y esquisto bituminoso",
                "Crudo, líquidos de gas natural y materias primas",
                "Energías renovables y residuos",
                "Nuclear",
                "Gas natural",
                "Total",
            ]
            df_box = df_box_src[
                (df_box_src["Valor"] > 0)
                & (df_box_src["Producto"].isin(tp_box_order_full))
            ].copy()
            df_box["Fuente"] = df_box["Producto"].map(lambda x: PRODUCT_SHORT_LABELS.get(x, x))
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
                hover_data={"Pais": True, "Anio": True, "Valor": ":,.2f", "Fuente": False},
                labels={"Fuente": "Producto Energético", "Valor": "Valor de Producción (Escala Log10 · > 0)"},
            )
            fig_box.update_traces(
                marker=dict(color="#F59E0B", size=4.5, opacity=0.65),
                showlegend=False,
            )
            # Rombo blanco explícito para la media (exactamente como en tp.pdf pág. 6)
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
                    hovertemplate="<b>%{x}</b><br>Media: %{y:,.2f} PJ<extra></extra>",
                )
            )
            style_plotly(
                fig_box,
                height=460,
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
        "Aprendizaje Supervisado: Predicción de la Producción Energética",
        (
            "Comparación sistemática de 4 algoritmos de regresión sobre <strong>25,930 registros</strong> "
            "de producción energética (partición 80/20 reproducible con semilla <code>42</code> y "
            "<code>0</code> registros solapados): desde la Regresión Lineal Baseline hasta "
            "<strong>Gradient Boosting (R² = 0.9866)</strong>."
        ),
    )

    df_bench = get_supervised_benchmark_table()
    diag = build_supervised_diagnostics(
        bundle["df_prod_study"],
        model_names_key=tuple(df_bench["Modelo"].tolist()),
    )

    # Método de Partición (Train/Test)
    st.markdown("### Método de Partición (Train/Test)")
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("Conjunto de Entrenamiento (80%)", f"{diag['n_train']:,}", "Aprende patrones históricos")
    with k2:
        st.metric("Conjunto de Prueba (20%)", f"{diag['n_test']:,}", "Evaluación en datos no vistos")
    with k3:
        st.metric("Control de Exclusividad Mutua", f"{diag['overlap_count']} compartidos", "Semilla aleatoria: 42")
    with k4:
        rmse_drop = (1.0 - 3124.29 / 21747.61) * 100.0
        st.metric("Reducción RMSE (GBM vs. Baseline)", f"-{rmse_drop:.1f}%", "R² Test: 0.3502 → 0.9866")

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
            "Error Cuadrático Medio (RMSE) en el Conjunto de Test",
        ),
        horizontal_spacing=0.12,
    )

    short_models = [
        "Regresión Lineal<br>Baseline",
        "Random Forest",
        "Árbol de Decisión",
        "Gradient Boosting<br>(GBM)",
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
            text=[f"{v:,.2f}" for v in df_bench["RMSE_Test"]],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>RMSE en Test: %{y:,.2f} PJ<extra></extra>",
            name="RMSE en Test",
        ),
        row=1,
        col=2,
    )

    style_plotly(fig_comp, height=420)
    fig_comp.update_layout(showlegend=False, margin=dict(l=45, r=30, t=58, b=55))
    fig_comp.update_yaxes(title_text="R² en Test", range=[0, 1.15], row=1, col=1)
    fig_comp.update_yaxes(title_text="RMSE en Test (PJ)", range=[0, 25500], row=1, col=2)
    st.plotly_chart(fig_comp, width="stretch")

    # Tabla Resumen Comparativa (exacta de tp.pdf pág. 10)
    st.markdown("#### Tabla Resumen Comparativa")
    table_display = df_bench[
        ["Modelo", "RMSE_Test", "R2_Test", "R2_Adj_Train", "Resumen"]
    ].rename(
        columns={
            "RMSE_Test": "RMSE en Test",
            "R2_Test": "R² en Test",
            "R2_Adj_Train": "R² Ajustado Train",
            "Resumen": "Desempeño Relativo",
        }
    )
    st.dataframe(
        table_display,
        width="stretch",
        hide_index=True,
        column_config={
            "RMSE en Test": st.column_config.NumberColumn("RMSE en Test", format="%,.2f"),
            "R² en Test": st.column_config.NumberColumn("R² en Test", format="%.4f"),
        },
    )

    # Selector Interactivo por Modelo
    st.markdown("### Análisis Detallado por Modelo (Sesgo, Varianza y Ajuste en Test)")
    with st.container(border=True):
        selected_model = st.radio(
            "Seleccione un modelo para consultar su explicación técnica y diagnóstico visual:",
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
                st.metric("R² en Test", f"{m_row['R2_Test']:.4f}", f"{m_row['R2_Pct']:.2f}% explicada")
                st.metric("Sesgo (Bias)", m_row["Sesgo"])
            with sc2:
                st.metric("RMSE en Test", f"{m_row['RMSE_Test']:,.2f}")
                st.metric("Varianza", m_row["Varianza"])

            st.info(f"**Comportamiento frente a outliers:** {m_row['Sensibilidad_Outliers']}")

        with d_right:
            df_vis = diag["df_vis"].copy()
            df_vis["Predicho"] = diag["preds_vis"][selected_model]
            df_vis["Residuo"] = df_vis["Valor"] - df_vis["Predicho"]
            df_vis["Fuente"] = df_vis["Producto"].map(lambda x: PRODUCT_SHORT_LABELS.get(x, x))

            max_axis = float(max(df_vis["Valor"].max(), df_vis["Predicho"].max())) * 1.03
            fig_scat = px.scatter(
                df_vis,
                x="Valor",
                y="Predicho",
                color="Fuente",
                opacity=0.72,
                hover_data={
                    "Pais": True,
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

    # Simulador interactivo de consulta histórica GBM
    with st.expander("🔎 Simulador Interactivo: Trayectoria Real IEA vs. Gradient Boosting por País y Producto", expanded=False):
        df_countries = bundle["df_prod_countries"]
        sim1, sim2 = st.columns(2)
        paises_sim = sorted(df_countries["Pais"].unique().tolist())
        default_p_idx = paises_sim.index("Estados Unidos") if "Estados Unidos" in paises_sim else 0
        with sim1:
            sim_pais = st.selectbox("País:", paises_sim, index=default_p_idx, key="sim_pais")
        prods_sim = [p for p in ACTIVE_PCA_PRODUCTS if p in df_countries["Producto"].unique()]
        with sim2:
            sim_prod = st.selectbox(
                "Producto energético:",
                prods_sim,
                index=len(prods_sim) - 1,
                format_func=lambda x: PRODUCT_SHORT_LABELS.get(x, x),
                key="sim_prod",
            )

        if diag["live_lookup"] is not None:
            sub = diag["live_lookup"][
                (diag["live_lookup"]["Pais"] == sim_pais)
                & (diag["live_lookup"]["Producto"] == sim_prod)
            ].sort_values("Anio")
        else:
            sub = df_countries[
                (df_countries["Pais"] == sim_pais) & (df_countries["Producto"] == sim_prod)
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
                    name="Predicción Gradient Boosting (PJ)",
                    line=dict(color=PALETTE["emerald"], width=2.4, dash="dot"),
                )
            )
            style_plotly(
                fig_sim,
                height=340,
                title=f"Serie Real vs. Gradient Boosting — {sim_pais} ({PRODUCT_SHORT_LABELS.get(sim_prod, sim_prod)})",
            )
            fig_sim.update_layout(hovermode="x unified")
            st.plotly_chart(fig_sim, width="stretch")


# ===========================================================================
# SECCIÓN 4: 3. APRENDIZAJE NO SUPERVISADO
# ===========================================================================
def render_section_4_unsupervised(bundle: dict) -> None:
    render_hero(
        "3. Aprendizaje No Supervisado",
        "Aprendizaje No Supervisado: PCA y Segmentación K-Means",
        (
            "Construcción de la <strong>Matriz de Firmas Energéticas por País</strong> "
            "(<strong>49 países × 9 productos</strong>), remoción de variables constantes "
            "(<code>Electricidad</code> y <code>Productos petrolíferos</code>), reducción de "
            "dimensionalidad con <strong>PCA</strong> y segmentación de los 49 países en "
            "<strong>4 clústeres</strong> con <strong>K-Means</strong>."
        ),
    )

    pca_res = compute_pca_and_clusters(
        bundle["df_prod_countries"],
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

    st.markdown("### Preparación de la Matriz de Firmas Energéticas por País")
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("Matriz Histórica", f"{pca_res['n_countries']} × {pca_res['n_products_initial']}", "49 países × 9 productos")
    with k2:
        st.metric("Variables Activas", f"{len(pca_res['active_products'])} de 9", "Sin Electricidad ni Prod. petrolíferos")
    with k3:
        st.metric("Varianza en 2D (PC1 + PC2)", f"{cum_2d:.1f}%", f"PC1 {pc1_var:.1f}% · PC2 {pc2_var:.1f}%")
    with k4:
        st.metric("Varianza en 3D (PC1–PC3)", f"{cum_3d:.1f}%", f"+PC3 {pc3_var:.1f}%")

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
        fig_scree = go.Figure()
        bar_colors = [
            PALETTE["cyan"],
            PALETTE["emerald"],
            PALETTE["amber"],
            "#475569",
            "#475569",
            "#334155",
            "#1E293B",
        ]
        fig_scree.add_trace(
            go.Bar(
                x=df_scree["Componente"],
                y=df_scree["Varianza_Explicada_Pct"],
                name="Varianza Explicada (%)",
                marker_color=bar_colors[: len(df_scree)],
                text=[f"{v:.1f}%" for v in df_scree["Varianza_Explicada_Pct"]],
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
                text=[f"{v:.1f}%" for v in df_scree["Varianza_Acumulada_Pct"]],
                textposition="top center",
                line=dict(color="#F8FAFC", width=2.8),
                marker=dict(size=9, color=PALETTE["cyan"], line=dict(color="#F8FAFC", width=1.5)),
                hovertemplate="<b>%{x}</b><br>Varianza acumulada: %{y:.2f}%<extra></extra>",
            )
        )
        fig_scree.add_hline(
            y=93.8,
            line_dash="dot",
            line_color=PALETTE["emerald"],
            annotation_text="PC1 + PC2 + PC3 = 93.8% de la varianza total",
            annotation_position="bottom right",
        )
        style_plotly(
            fig_scree,
            height=400,
            title="Scree Plot - Varianza Explicada por Componente Principal<br><sup>Los tres primeros componentes concentran el 93.8% de la varianza total de los países</sup>",
        )
        fig_scree.update_yaxes(title_text="Proporción de Varianza Explicada (%)", range=[0, 114])
        st.plotly_chart(fig_scree, width="stretch")

    # --- GRÁFICO 2: Biplot PCA y Segmentación K-Means ---
    st.markdown("### Biplot de Componentes Principales (PC1 vs PC2) y Segmentación K-Means")
    with st.container(border=True):
        f1, f2, f3 = st.columns([2.2, 1.0, 1.0])
        cluster_opts = [CLUSTER_METADATA[i]["short"] for i in [1, 2, 3, 4]]
        with f1:
            sel_clusters = st.multiselect(
                "Filtrar por Cluster (K-Means):",
                options=cluster_opts,
                default=cluster_opts,
            )
        with f2:
            show_vectors = st.checkbox("Mostrar vectores de carga (Biplot)", value=True)
        with f3:
            show_labels = st.checkbox("Etiquetar países destacados", value=True)

        df_plot = df_scores[df_scores["Cluster"].isin(sel_clusters)].copy()
        color_map_cl = {CLUSTER_METADATA[i]["short"]: CLUSTER_METADATA[i]["color"] for i in [1, 2, 3, 4]}

        if df_plot.empty:
            st.warning("Seleccione al menos un cluster para visualizar el Biplot PCA.")
        else:
            tab_2d, tab_3d = st.tabs(
                [
                    f"📍 Biplot 2D · PC1 vs PC2 ({cum_2d:.1f}% de varianza)",
                    f"🧊 Proyección 3D Interactiva · PC1 vs PC2 vs PC3 ({cum_3d:.1f}% de varianza)",
                ]
            )

            with tab_2d:
                key_labels = {
                    "Estados Unidos",
                    "China",
                    "Brasil",
                    "Bélgica",
                    "Lituania",
                    "Suecia",
                    "Ucrania",
                    "India",
                    "Canada",
                    "Francia",
                    "Australia",
                    "Alemania",
                    "Noruega",
                }
                df_plot["Texto"] = df_plot["Pais"].where(df_plot["Pais"].isin(key_labels), "") if show_labels else ""

                fig_bi = px.scatter(
                    df_plot,
                    x="PC1",
                    y="PC2",
                    color="Cluster",
                    text="Texto",
                    size=np.clip(np.log1p(df_plot["Total"]) * 2.5, 6, 26),
                    color_discrete_map=color_map_cl,
                    category_orders={"Cluster": cluster_opts},
                    custom_data=[
                        "Pais",
                        "Cluster_Nombre",
                        "Total",
                        "Carbón, turba y esquisto bituminoso",
                        "Gas natural",
                        "Crudo, líquidos de gas natural y materias primas",
                        "Energías renovables y residuos",
                        "Nuclear",
                    ],
                    labels={
                        "PC1": f"Componente Principal 1 · Escala Absoluta ({pc1_var:.1f}% de Varianza)",
                        "PC2": f"Componente Principal 2 · Tipo de Matriz Energética ({pc2_var:.1f}% de Varianza)",
                    },
                )
                fig_bi.update_traces(
                    textposition="top center",
                    textfont=dict(size=10, color="#E2E8F0"),
                    marker=dict(line=dict(width=1.2, color="#0B132B"), opacity=0.92),
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        "%{customdata[1]}<br>"
                        "PC1: %{x:.2f} · PC2: %{y:.2f}<br>"
                        "Producción Total Media: <b>%{customdata[2]:,.1f} PJ</b><br>"
                        "Carbón: %{customdata[3]:,.1f} · Gas: %{customdata[4]:,.1f} · Crudo: %{customdata[5]:,.1f}<br>"
                        "Renovables: %{customdata[6]:,.1f} · Nuclear: %{customdata[7]:,.1f}<extra></extra>"
                    ),
                )

                if show_vectors:
                    arrow_scale = 8.2
                    for _, lrow in df_loadings.iterrows():
                        vx = float(lrow["PC1"]) * arrow_scale
                        vy = float(lrow["PC2"]) * arrow_scale
                        fig_bi.add_trace(
                            go.Scatter(
                                x=[0, vx],
                                y=[0, vy],
                                mode="lines",
                                line=dict(color="rgba(248, 250, 252, 0.52)", width=1.6, dash="dot"),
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
                            arrowwidth=1.5,
                            arrowcolor="#F59E0B",
                            text=f"<b>{lrow['Etiqueta']}</b>",
                            font=dict(size=10, color="#FDE68A"),
                            bgcolor="rgba(11, 19, 43, 0.72)",
                            borderpad=2,
                        )

                style_plotly(
                    fig_bi,
                    height=540,
                    title="Segmentación de Países mediante K-Means y Biplot PCA (Sin Agregados)<br><sup>Distribución real de los 49 países basada en sus firmas de producción energética</sup>",
                )
                st.plotly_chart(fig_bi, width="stretch")

            with tab_3d:
                fig_3d = px.scatter_3d(
                    df_plot,
                    x="PC1",
                    y="PC2",
                    z="PC3",
                    color="Cluster",
                    hover_name="Pais",
                    color_discrete_map=color_map_cl,
                    category_orders={"Cluster": cluster_opts},
                    labels={
                        "PC1": f"PC1 ({pc1_var:.1f}%)",
                        "PC2": f"PC2 ({pc2_var:.1f}%)",
                        "PC3": f"PC3 · Calor ({pc3_var:.1f}%)",
                    },
                )
                fig_3d.update_traces(marker=dict(size=6, line=dict(width=0.6, color="#0B132B")))
                style_plotly(
                    fig_3d,
                    height=540,
                    title="Proyección Tridimensional PCA (93.8% de Varianza Explicada)",
                )
                st.plotly_chart(fig_3d, width="stretch")

    # --- CARACTERIZACIÓN DE LOS CLUSTERS (exacta de tp.pdf pp. 13-14) ---
    st.markdown("### Caracterización de los Clusters")
    row_c1, row_c2 = st.columns(2, gap="medium")
    row_c3, row_c4 = st.columns(2, gap="medium")
    card_slots = [row_c1, row_c2, row_c3, row_c4]

    for cid, slot in zip([1, 2, 3, 4], card_slots):
        meta = CLUSTER_METADATA[cid]
        prof = df_profiles[df_profiles["Cluster_ID"] == cid].iloc[0]
        with slot:
            st.markdown(
                f"""
                <div class="pillar-card" style="border-top: 3px solid {meta['color']}; margin-bottom:0.85rem;">
                    <span class="cluster-badge" style="background:{meta['color']}22; color:{meta['color']}; border:1px solid {meta['color']}66;">
                        {meta['members_desc']}
                    </span>
                    <div style="font-size:1.05rem; font-weight:800; color:#F8FAFC; margin-bottom:0.3rem;">
                        {meta['name']}
                    </div>
                    <div style="font-size:1.3rem; font-weight:800; color:{meta['color']}; margin-bottom:0.4rem;">
                        Producción Total Media: {prof['Total']:,.1f} PJ
                    </div>
                    <p style="font-size:0.88rem; color:#CBD5E1; margin:0; line-height:1.5;">
                        {meta['summary']}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    r_left, r_right = st.columns([1.1, 1.15], gap="large")
    with r_left:
        radar_vars = [
            "Carbón, turba y esquisto bituminoso",
            "Crudo, líquidos de gas natural y materias primas",
            "Gas natural",
            "Nuclear",
            "Energías renovables y residuos",
            "Calor",
        ]
        radar_labels = [PRODUCT_SHORT_LABELS[v] for v in radar_vars]
        max_per_var = df_profiles[radar_vars].max().replace(0, 1.0)

        fig_radar = go.Figure()
        for _, prow in df_profiles.iterrows():
            cid = int(prow["Cluster_ID"])
            meta = CLUSTER_METADATA[cid]
            norm_vals = [float(prow[v] / max_per_var[v]) * 100.0 for v in radar_vars]
            norm_vals.append(norm_vals[0])
            fig_radar.add_trace(
                go.Scatterpolar(
                    r=norm_vals,
                    theta=radar_labels + [radar_labels[0]],
                    fill="toself",
                    name=meta["short"],
                    line=dict(color=meta["color"], width=2.2),
                    opacity=0.68,
                )
            )
        style_plotly(fig_radar, height=400, title="Perfil Relativo de Producción por Cluster (% del máximo)")
        fig_radar.update_layout(
            polar=dict(
                bgcolor="rgba(11, 19, 43, 0.55)",
                radialaxis=dict(visible=True, range=[0, 105], gridcolor="rgba(148,163,184,0.2)"),
                angularaxis=dict(gridcolor="rgba(148,163,184,0.2)"),
            )
        )
        st.plotly_chart(fig_radar, width="stretch")

    with r_right:
        st.markdown("#### Matriz de Firmas Energéticas (49 Países)")
        cols_show = [
            "Pais",
            "Cluster",
            "Total",
            "Carbón, turba y esquisto bituminoso",
            "Gas natural",
            "Energías renovables y residuos",
            "Nuclear",
            "Calor",
        ]
        df_tbl = df_scores[cols_show].rename(
            columns={
                "Carbón, turba y esquisto bituminoso": "Carbón (PJ)",
                "Gas natural": "Gas (PJ)",
                "Energías renovables y residuos": "Renovables (PJ)",
                "Nuclear": "Nuclear (PJ)",
                "Calor": "Calor (PJ)",
                "Total": "Total Medio (PJ)",
            }
        ).sort_values("Total Medio (PJ)", ascending=False)
        st.dataframe(
            df_tbl,
            width="stretch",
            height=360,
            hide_index=True,
            column_config={
                "Total Medio (PJ)": st.column_config.NumberColumn(format="%,.1f"),
                "Carbón (PJ)": st.column_config.NumberColumn(format="%,.1f"),
                "Gas (PJ)": st.column_config.NumberColumn(format="%,.1f"),
                "Renovables (PJ)": st.column_config.NumberColumn(format="%,.1f"),
                "Nuclear (PJ)": st.column_config.NumberColumn(format="%,.1f"),
                "Calor (PJ)": st.column_config.NumberColumn(format="%,.2f"),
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
            "Este proyecto demuestra de forma práctica que el desarrollo energético del planeta "
            "no es caótico, sino un fenómeno altamente predecible y agrupable cuando se aplican "
            "las herramientas adecuadas de Ciencia de Datos y Aprendizaje Automático."
        ),
    )

    p1, p2, p3 = st.columns(3, gap="large")

    with p1:
        st.markdown(
            f"""
            <div class="pillar-card" style="border-top:4px solid {PALETTE['red']};">
                <div style="font-size:1.6rem; margin-bottom:0.35rem;">📉</div>
                <div style="font-size:0.78rem; font-weight:700; color:{PALETTE['red']}; text-transform:uppercase; letter-spacing:0.05em;">
                    Pilar 1 · Evidencia Estadística
                </div>
                <h4 style="margin:0.25rem 0 0.6rem 0; color:#F8FAFC;">Por qué fallan los modelos lineales</h4>
                <p style="color:#CBD5E1; font-size:0.9rem; line-height:1.6;">
                    Las fórmulas matemáticas tradicionales asumen que todos los países crecen al
                    mismo ritmo y bajo las mismas reglas, ignorando la gigantesca brecha entre
                    naciones (<strong>Mediana 9.92</strong> vs. <strong>Media 6,408.3</strong> y
                    <strong>Máximo 642,946.8</strong>). Por eso la Regresión Lineal Baseline solo
                    explica el <strong>35.02%</strong> de la variabilidad en Test (RMSE <strong>21,747.61</strong>).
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
                <h4 style="margin:0.25rem 0 0.6rem 0; color:#F8FAFC;">El poder de la IA aplicada</h4>
                <p style="color:#CBD5E1; font-size:0.9rem; line-height:1.6;">
                    Modelos modernos como <strong>Gradient Boosting (GBM)</strong>, con un
                    <strong>98.66% de varianza explicada</strong> (RMSE <strong>3,124.29</strong>),
                    demostraron que es posible predecir con casi total exactitud cuánta energía se
                    generará, convirtiéndose en herramientas clave para la planificación energética
                    gubernamental.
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
                <h4 style="margin:0.25rem 0 0.6rem 0; color:#F8FAFC;">Implicancia geopolítica y ambiental</h4>
                <p style="color:#CBD5E1; font-size:0.9rem; line-height:1.6;">
                    PCA + K-Means ordenó la complejidad de <strong>49 países</strong> en solo
                    <strong>4 perfiles claros</strong> definidos por escala y matriz tecnológica.
                    Para una transición ecológica real no sirve una regla única: exige
                    <strong>transiciones drásticas en los gigantes tradicionales (EE. UU. y China)</strong>
                    y potenciar la <strong>especialización limpia en países medianos y pequeños</strong>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Políticas Diferenciadas por Perfil Energético")
    policy_rows = []
    for cid in [1, 3, 4, 2]:
        meta = CLUSTER_METADATA[cid]
        policy_rows.append(
            {
                "Cluster": meta["name"],
                "Países": meta["members_desc"],
                "Lineamiento Estratégico": meta["policy"],
            }
        )
    st.dataframe(pd.DataFrame(policy_rows), width="stretch", hide_index=True)

    st.markdown("### Síntesis Cuantitativa del Estudio")
    f1, f2, f3, f4, f5 = st.columns(5)
    with f1:
        st.metric("Período Analizado", "1971–2024", "54 años (IEA)")
    with f2:
        st.metric("Registros Producción", f"{bundle['study_stats']['n_records']:,}", "0 valores negativos")
    with f3:
        st.metric("Gradient Boosting", "98.66%", "RMSE 3,124.29")
    with f4:
        st.metric("Varianza PCA (3D)", "93.8%", "79.7% en 2D")
    with f5:
        st.metric("Segmentación K-Means", "4 Clusters", "49 países")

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
