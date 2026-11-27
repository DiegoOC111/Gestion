import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Segmentación de Clientes - Mall", layout="wide")


# Carga cacheada de datos y modelos
@st.cache_resource
def cargar_artefactos():
    scaler = joblib.load("scaler_mall.pkl")
    kmeans = joblib.load("kmeans_mall.pkl")
    df = pd.read_csv("mall_segmentado.csv")
    return scaler, kmeans, df


scaler, kmeans, df = cargar_artefactos()

nombres_segmentos = {
    1: "VIP / Objetivo",
    3: "Cautos / Ahorradores",
    0: "Estándar / Masivo",
    2: "Impulsivos / Jóvenes",
    4: "Sensibles al Precio",
}

estrategias = {
    "VIP / Objetivo": (
        "Retención y exclusividad: programas de lealtad premium y acceso"
        " anticipado a colecciones."
    ),
    "Cautos / Ahorradores": (
        "Conversión de alto potencial: campañas basadas en calidad, garantía y"
        " gastronomía."
    ),
    "Estándar / Masivo": (
        "Base de tráfico recurrente: promociones cruzadas y cupones de ticket"
        " promedio."
    ),
    "Impulsivos / Jóvenes": (
        "Tendencia y experiencia: activaciones en redes sociales, cine, fast"
        " fashion y patio de comidas."
    ),
    "Sensibles al Precio": (
        "Tráfico por oportunidad: días de liquidación, descuentos agresivos y"
        " tiendas outlet."
    ),
}

colores_planos = {
    "VIP / Objetivo": "#27AE60",
    "Cautos / Ahorradores": "#2980B9",
    "Estándar / Masivo": "#7F8C8D",
    "Impulsivos / Jóvenes": "#E67E22",
    "Sensibles al Precio": "#C0392B",
}

# --- BARRA LATERAL: PREDICTOR EN VIVO Y FILTROS ---
st.sidebar.header("Predicción de Nuevo Cliente")
nuevo_ingreso = st.sidebar.slider("Ingreso Anual (k$)", 10, 150, 75)
nuevo_gasto = st.sidebar.slider("Spending Score (1-100)", 1, 100, 80)

# Transformación y predicción
dato_escalado = scaler.transform([[nuevo_ingreso, nuevo_gasto]])
cluster_pred = kmeans.predict(dato_escalado)[0]
segmento_pred = nombres_segmentos[cluster_pred]

st.sidebar.subheader("Resultado de Clasificación")
st.sidebar.info(f"**Segmento:** {segmento_pred}")
st.sidebar.caption(estrategias[segmento_pred])

st.sidebar.divider()
st.sidebar.header("Filtros del Dashboard")
genero_sel = st.sidebar.multiselect(
    "Género", options=df["Gender"].unique(), default=df["Gender"].unique()
)
edad_rango = st.sidebar.slider(
    "Rango de Edad",
    int(df["Age"].min()),
    int(df["Age"].max()),
    (18, 70),
)

df_filtrado = df[
    (df["Gender"].isin(genero_sel))
    & (df["Age"].between(edad_rango[0], edad_rango[1]))
]

# --- CUERPO PRINCIPAL ---
st.title("Segmentación Comercial y Predicción de Clientes (K-Means)")

# 1. Fila de KPIs
k1, k2, k3, k4 = st.columns(4)
k1.metric("Clientes Filtrados", len(df_filtrado))
k2.metric(
    "Ingreso Anual Medio", f"${df_filtrado['Annual Income (k$)'].mean():.1f}k"
)
k3.metric(
    "Spending Score Medio", f"{df_filtrado['Spending Score (1-100)'].mean():.1f}"
)
vip_pct = (df_filtrado["Segmento"] == "VIP / Objetivo").mean() * 100
k4.metric("Participación VIP", f"{vip_pct:.1f}%")

st.divider()

# 2. Gráficos principales
col_izq, col_der = st.columns([1.6, 1])

with col_izq:
    st.subheader("Mapa de Clústeres y Ubicación del Cliente Evaluado")
    fig_scatter = px.scatter(
        df_filtrado,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        color="Segmento",
        color_discrete_map=colores_planos,
        hover_data=["CustomerID", "Age", "Gender", "Education"],
        opacity=0.85,
    )
    # Añadir punto del cliente simulado en el sidebar
    fig_scatter.add_trace(
        go.Scatter(
            x=[nuevo_ingreso],
            y=[nuevo_gasto],
            mode="markers+text",
            marker=dict(
                color="#111111", size=16, symbol="diamond", line=dict(width=2, color="white")
            ),
            text=["Cliente Simulado"],
            textposition="top center",
            name="Cliente Simulado",
        )
    )
    fig_scatter.update_layout(height=450, margin=dict(l=20, r=20, t=30, b=20))
    st.plotly_chart(fig_scatter, use_container_width=True)

with col_der:
    st.subheader("Distribución por Segmento")
    conteo = df_filtrado["Segmento"].value_counts().reset_index()
    conteo.columns = ["Segmento", "Clientes"]
    fig_bar = px.bar(
        conteo,
        x="Clientes",
        y="Segmento",
        orientation="h",
        color="Segmento",
        color_discrete_map=colores_planos,
        text="Clientes",
    )
    fig_bar.update_layout(
        showlegend=False, height=450, margin=dict(l=20, r=20, t=30, b=20)
    )
    st.plotly_chart(fig_bar, use_container_width=True)

# 3. Tabla operativa exportable
st.subheader("Detalle de Audiencias para Campañas")
st.dataframe(df_filtrado, use_container_width=True, hide_index=True)