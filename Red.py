import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch

# ==========================================
# 1. Dataset (21 registros)
# ==========================================
datos = [
    ("Sobrecarga", "Alto", 100.0),
    ("Sobrecarga", "Alto", 100.0),
    ("Sobrecarga", "Alto", 100.0),
    ("Sobrecarga", "Alto", 100.0),
    ("Sobrecarga", "Alto", 85.0),
    ("Normal", "Alto", 85.0),
    ("Sobrecarga", "Alto", 78.0),
    ("Normal", "Alto", 82.0),
    ("Normal", "Alto", 76.0),
    ("Normal", "Alto", 80.0),
    ("Sobrecarga", "Bajo", 91.0),
    ("Sobrecarga", "Bajo", 85.0),
    ("Normal", "Bajo", 88.0),
    ("Normal", "Bajo", 85.0),
    ("Normal", "Bajo", 86.0),
    ("Sobrecarga", "Bajo", 77.0),
    ("Normal", "Bajo", 72.0),
    ("Normal", "Bajo", 79.0),
    ("Normal", "Bajo", 70.0),
    ("Normal", "Bajo", 83.0),
    ("Normal", "Bajo", 78.0),
]

df = pd.DataFrame(datos, columns=["Carga", "Tiempo", "Promedio_Cont"])

# ==========================================
# 2. Validaciones de las reglas
# ==========================================
assert len(df) == 21, "El dataset debe tener 21 registros."
assert df["Carga"].isin(["Sobrecarga", "Normal"]).all(), "Valores inválidos en Carga."
assert df["Tiempo"].isin(["Alto", "Bajo"]).all(), "Valores inválidos en Tiempo."
assert df["Promedio_Cont"].between(70.0, 100.0).all(), "Promedio_Cont fuera de [70.0, 100.0]."

# Discretización: Alto si >= 85.0, Bajo si < 85.0
df["Promedio"] = df["Promedio_Cont"].apply(lambda x: "Alto" if x >= 85.0 else "Bajo")

ESTADOS_C = ["Sobrecarga", "Normal"]
ESTADOS_T = ["Alto", "Bajo"]
ESTADOS_P = ["Alto", "Bajo"]

pd.set_option("display.float_format", lambda v: f"{v:.4f}")


def linea(titulo=""):
    print("\n" + "=" * 62)
    if titulo:
        print(titulo)
        print("=" * 62)


# ==========================================
# 3. Resumen general
# ==========================================
linea("DATASET DISCRETIZADO")
print(df.to_string(index=True))

linea("RESUMEN GENERAL")
print(f"Total de registros: {len(df)}")
print(f"Promedio general continuo: {df['Promedio_Cont'].mean():.4f}")

# ==========================================
# 4. Tablas de probabilidad
# ==========================================
# P(C) a priori
P_C = df["Carga"].value_counts(normalize=True).reindex(ESTADOS_C)
conteo_C = df["Carga"].value_counts().reindex(ESTADOS_C)

linea("TABLA A PRIORI P(C)")
print(pd.DataFrame({"Frecuencia": conteo_C, "P(C)": P_C}).to_string())

# P(T | C)
P_T_dado_C = (
    pd.crosstab(df["Carga"], df["Tiempo"], normalize="index")
    .reindex(index=ESTADOS_C, columns=ESTADOS_T, fill_value=0.0)
)

linea("TABLA CONDICIONAL P(T | C)")
print("Frecuencias:")
print(
    pd.crosstab(df["Carga"], df["Tiempo"])
    .reindex(index=ESTADOS_C, columns=ESTADOS_T, fill_value=0)
    .to_string()
)
print("\nProbabilidades (cada fila suma 1):")
print(P_T_dado_C.to_string())

# P(P | C)
P_P_dado_C = (
    pd.crosstab(df["Carga"], df["Promedio"], normalize="index")
    .reindex(index=ESTADOS_C, columns=ESTADOS_P, fill_value=0.0)
)

linea("TABLA CONDICIONAL P(P | C)")
print("Frecuencias:")
print(
    pd.crosstab(df["Carga"], df["Promedio"])
    .reindex(index=ESTADOS_C, columns=ESTADOS_P, fill_value=0)
    .to_string()
)
print("\nProbabilidades (cada fila suma 1):")
print(P_P_dado_C.to_string())


# ==========================================
# Gráfico de la Red Bayesiana (T <-- C --> P) con sus tablas
# ==========================================
def dibujar_red(P_C, P_T_dado_C, P_P_dado_C, archivo="red_bayesiana.png"):
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title(
        "Red Bayesiana: decisión de carga académica\nP(C, T, P) = P(C) · P(T | C) · P(P | C)",
        fontsize=14,
        fontweight="bold",
    )

    # Posiciones de los nodos (grafo divergente)
    pos = {"C": (6.0, 5.6), "T": (2.8, 2.6), "P": (9.2, 2.6)}
    nombres = {"C": "C\nCarga", "T": "T\nTiempo", "P": "P\nPromedio"}
    colores = {"C": "#4C72B0", "T": "#55A868", "P": "#C44E52"}
    radio = 0.85

    for n, (x, y) in pos.items():
        ax.add_patch(
            Circle(
                (x, y),
                radio,
                facecolor=colores[n],
                edgecolor="black",
                lw=2,
                zorder=3,
            )
        )
        ax.text(
            x,
            y,
            nombres[n],
            ha="center",
            va="center",
            color="white",
            fontsize=12,
            fontweight="bold",
            zorder=4,
        )

    # Aristas C -> T y C -> P
    for hijo in ["T", "P"]:
        (x0, y0), (x1, y1) = pos["C"], pos[hijo]
        d = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
        ux, uy = (x1 - x0) / d, (y1 - y0) / d
        inicio = (x0 + ux * radio, y0 + uy * radio)  # borde del nodo padre
        fin = (x1 - ux * radio, y1 - uy * radio)     # borde del nodo hijo
        ax.add_patch(
            FancyArrowPatch(
                inicio,
                fin,
                arrowstyle="-|>",
                mutation_scale=30,
                lw=2.5,
                color="black",
                shrinkA=0,
                shrinkB=0,
                zorder=5,
            )
        )

    def tabla(x, y, titulo, filas, columnas, datos, color):
        t = ax.table(
            cellText=datos,
            rowLabels=filas,
            colLabels=columnas,
            cellLoc="center",
            rowLoc="center",
            bbox=[x, y, 2.6, 1.3],
            transform=ax.transData,
        )
        t.auto_set_font_size(False)
        t.set_fontsize(10)
        for (r, c), celda in t.get_celld().items():
            if r == 0 or c == -1:
                celda.set_facecolor(color)
                celda.set_text_props(color="white", fontweight="bold")
        ax.text(x + 1.3, y + 1.5, titulo, ha="center", fontsize=11, fontweight="bold")

    # Tabla P(C) junto al nodo padre
    tabla(
        8.0,
        5.6,
        "P(C)",
        ["P(C)"],
        list(P_C.index),
        [[f"{v:.4f}" for v in P_C.values]],
        colores["C"],
    )

    # Tabla P(T | C) debajo de T
    tabla(
        1.8,
        0.0,
        "P(T | C)",
        list(P_T_dado_C.index),
        [f"T={c}" for c in P_T_dado_C.columns],
        [[f"{v:.4f}" for v in fila] for fila in P_T_dado_C.values],
        colores["T"],
    )

    # Tabla P(P | C) debajo de P
    tabla(
        8.2,
        0.0,
        "P(P | C)",
        list(P_P_dado_C.index),
        [f"P={c}" for c in P_P_dado_C.columns],
        [[f"{v:.4f}" for v in fila] for fila in P_P_dado_C.values],
        colores["P"],
    )

    plt.tight_layout()
    plt.savefig(archivo, dpi=150, bbox_inches="tight")
    print(f"Gráfico de la red guardado en: {archivo}")
    plt.show()


linea("GRÁFICO DE LA RED BAYESIANA")
dibujar_red(P_C, P_T_dado_C, P_P_dado_C)

# ==========================================
# 5. Probabilidad conjunta mediante la factorización
# ==========================================
def conjunta(c, t, p):
    """P(C=c, T=t, P=p) = P(c) * P(t | c) * P(p | c)"""
    return P_C[c] * P_T_dado_C.loc[c, t] * P_P_dado_C.loc[c, p]


c, t, p = "Sobrecarga", "Alto", "Alto"
pc, ptc, ppc = P_C[c], P_T_dado_C.loc[c, t], P_P_dado_C.loc[c, p]
pj = conjunta(c, t, p)

linea('PROBABILIDAD CONJUNTA P(C="Sobrecarga", T="Alto", P="Alto")')
print("P(C,T,P) = P(C) * P(T|C) * P(P|C)")
print(f"        = {pc:.4f} * {ptc:.4f} * {ppc:.4f}")
print(f"        = {pj:.4f} ({pj * 100:.2f} %)")

# ==========================================
# 6. Inferencia por enumeración P(C | P="Alto")
# ==========================================
evidencia = "Alto"
linea('INFERENCIA POR ENUMERACIÓN P(Carga | Promedio="Alto")')
print("P(C | P=Alto) = alfa * Σ_T P(C) * P(T|C) * P(P=Alto|C)\n")

sin_normalizar = {}
for c in ESTADOS_C:
    terminos = []
    for t in ESTADOS_T:
        valor = conjunta(c, t, evidencia)
        terminos.append(valor)
        print(
            f"  C={c:<10} T={t:<4}: {P_C[c]:.4f} * {P_T_dado_C.loc[c, t]:.4f} * "
            f"{P_P_dado_C.loc[c, evidencia]:.4f} = {valor:.4f}"
        )
    sin_normalizar[c] = sum(terminos)
    print(f"  -> Suma sobre T para C={c}: {sin_normalizar[c]:.4f}\n")

total = sum(sin_normalizar.values())
alfa = 1.0 / total

print("Valores sin normalizar:")
for c in ESTADOS_C:
    print(f"  P'(C={c:<10}, P=Alto) = {sin_normalizar[c]:.4f}")

print(f"\nSuma = {total:.4f}")
print(f"alfa = 1 / {total:.4f} = {alfa:.4f}")

print("\nProbabilidades finales (normalizadas):")
posterior = {c: alfa * v for c, v in sin_normalizar.items()}
for c in ESTADOS_C:
    print(f"  P(C={c:<10} | P=Alto) = {posterior[c]:.4f} ({posterior[c] * 100:.2f} %)")
print(f"  Suma de comprobación = {sum(posterior.values()):.4f}")

# Validación directa contra el dataset (debe coincidir con la inferencia)
directa = (
    df[df["Promedio"] == evidencia]["Carga"]
    .value_counts(normalize=True)
    .reindex(ESTADOS_C)
)

linea("VERIFICACIÓN DIRECTA CON CONTEOS DEL DATASET")
for c in ESTADOS_C:
    ok = "OK" if abs(directa[c] - posterior[c]) < 1e-9 else "NO COINCIDE"
    print(f"  P(C={c:<10} | P=Alto) por conteo = {directa[c]:.4f} [{ok}]")

linea()
