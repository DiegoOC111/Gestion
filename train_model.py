import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Carga y limpieza
df = pd.read_excel("Mall Customers.xlsx", sheet_name="Sheet1")
df.columns = df.columns.str.strip()
df = df.drop_duplicates(subset=["CustomerID"])

# Escalamiento y entrenamiento
features = ["Annual Income (k$)", "Spending Score (1-100)"]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[features])

kmeans = KMeans(n_clusters=5, init="k-means++", random_state=42, n_init=10)
df["Cluster_ID"] = kmeans.fit_predict(X_scaled)

nombres_segmentos = {
    1: "VIP / Objetivo",
    3: "Cautos / Ahorradores",
    0: "Estándar / Masivo",
    2: "Impulsivos / Jóvenes",
    4: "Sensibles al Precio",
}
df["Segmento"] = df["Cluster_ID"].map(nombres_segmentos)

# Guardar artefactos para Streamlit
joblib.dump(scaler, "scaler_mall.pkl")
joblib.dump(kmeans, "kmeans_mall.pkl")
df.to_csv("mall_segmentado.csv", index=False)