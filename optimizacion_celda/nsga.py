import osmnx as ox
import geopandas as gpd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from shapely.geometry import Polygon
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.core.problem import ElementwiseProblem
from pymoo.termination import get_termination
import pandas as pd
import warnings
import os

warnings.filterwarnings('ignore')

print("=" * 70)
print(" " * 15 + "OPTIMIZACIÓN DE TAMAÑO DE CELDA - NSGA-II")
print("=" * 70)

# ========== FUNCIONES DE CARGA ==========

def cargar_csv(archivo):
    """Carga y procesa un archivo CSV"""
    try:
        df = pd.read_csv(archivo, encoding='utf-8', on_bad_lines='skip')
        if len(df) == 0:
            return None
        
        df.columns = df.columns.str.strip().str.lower()
        if 'x' not in df.columns or 'y' not in df.columns:
            return None

        # convertir a numérico y eliminar filas inválidas
        df['x'] = pd.to_numeric(df['x'], errors='coerce')
        df['y'] = pd.to_numeric(df['y'], errors='coerce')
        df = df.dropna(subset=['x', 'y'])
        if len(df) == 0:
            return None
        
        if df is None or len(df) == 0:
            return None
        
        return df
    except:
        return None

# ========== CARGA DE DATOS ==========
print("\n[1/4] Cargando archivos de delitos...")

datasets = []
archivos_a_buscar = [
        ('data_base/Hurtos_fiscalia.csv', 'Hurto'),
        ('data_base/Homicidios_fiscalia.csv', 'Homicidio'),
        ('data_base/Delitos_Sexuales_fiscalia.csv', 'Delitos Sexuales'),
        ('data_base/Lesiones_fiscalia.csv', 'Lesiones Personales'),
        ('data_base/Violencia_Intrafamiliar_fiscalia.csv', 'Violencia Intrafamiliar'),
        ('data_base/Extorsion_fiscalia.csv', 'Extorsion')
]

archivos_cargados = 0
for archivo, nombre in archivos_a_buscar:
    if os.path.isfile(archivo):
        df = cargar_csv(archivo)
        if df is not None and len(df) > 0:
            datasets.append(df)
            print(f"  {archivo}: {len(df):,} registros")
            archivos_cargados += 1
    else:
        print(f" (no existe): {archivo}")


# Combinar todos los datasets
df = pd.concat(datasets, ignore_index=True)
print(f"\n Total combinado: {len(df):,} registros")

# ========== CARGAR MAPA DE CALI ==========
print("\n[2/4] Cargando límites de Cali...")
cali = ox.geocode_to_gdf("Santiago de Cali, Colombia", which_result=2)
cali = cali.to_crs(3116)

area_cali = cali.geometry.iloc[0]

print(" Mapa de Cali cargado")

# ========== CREAR GEODATAFRAME ==========
print("\n[3/5] Georeferenciando puntos...")
puntos = gpd.GeoDataFrame(
    df, 
    geometry=gpd.points_from_xy(df['x'], df['y']), 
    crs="EPSG:4326"
)
puntos = puntos.to_crs(3116)
puntos = puntos[puntos.within(area_cali)]
print(f" Puntos dentro de Cali: {len(puntos):,}")

# ========== FUNCIONES DE OPTIMIZACIÓN ==========
h_min = 50.0
h_max = 250.0
VARIANCE_SCALE = 1000.0
CELL_COUNT_SCALE = 100.0
E_target = 10.0
E_strict_min = 5.0
E_strict_max = 15.0
V_strict_max = 70.0
E_relaxed_min = 3.0
V_relaxed_max = 75.0

def calcular_metricas(puntos_gdf, cali_gdf, h_m):
    """
    Calcula las métricas de optimización utilizando una grilla hexagonal.

    Parámetros
    ----------
    puntos_gdf : GeoDataFrame
        Eventos georreferenciados dentro de Cali.
    cali_gdf : GeoDataFrame
        Polígono de los límites de Cali.
    h_m : float
        Longitud del lado de cada hexágono, en metros.

    Retorna
    -------
    var_rho_h : float
        Varianza de la rho_i_h de eventos por km².
    N_h : float
        Número total de hexágonos que intersectan Cali.
    V_h : float
        Porcentaje de hexágonos sin eventos.
    """

    # --------------------------------------------------
    # 1. Obtener el área de Cali
    # --------------------------------------------------
    try:
        area_cali_local = cali_gdf.geometry.union_all()
    except AttributeError:
        area_cali_local = cali_gdf.geometry.unary_union

    minx, miny, maxx, maxy = cali_gdf.total_bounds

    # --------------------------------------------------
    # 2. Parámetros geométricos del hexágono
    # --------------------------------------------------
    lado = float(h_m)

    # Distancia horizontal y vertical entre centros
    dx = np.sqrt(3) * lado
    dy = 1.5 * lado

    celdas = []

    # --------------------------------------------------
    # 3. Generar centros de los hexágonos
    # --------------------------------------------------
    # Se amplían los límites para garantizar que también
    # se generen los hexágonos que intersectan los bordes
    # del área de Cali.

    y_inicio = miny - lado
    y_final = maxy + lado

    x_inicio = minx - dx
    x_final = maxx + dx

    fila = 0
    cy = y_inicio

    while cy <= y_final:

        # Desplazamiento horizontal alternado por fila
        desplazamiento = (fila % 2) * (dx / 2)

        cx = x_inicio + desplazamiento

        while cx <= x_final:

            # Vértices del hexágono regular
            vertices = [
                (
                    cx + lado * np.cos(np.radians(30 + 60 * k)),
                    cy + lado * np.sin(np.radians(30 + 60 * k))
                )
                for k in range(6)
            ]

            hexagono = Polygon(vertices)

            # Conservar hexágonos que intersectan Cali.
            # Se mantienen completos, sin recortarlos,
            # para que todas las celdas tengan la misma área.
            if hexagono.intersects(area_cali_local):
                if hexagono.area > 0:
                    celdas.append(hexagono)

            cx += dx

        cy += dy
        fila += 1

    # --------------------------------------------------
    # 4. Verificar que se hayan generado celdas
    # --------------------------------------------------
    if len(celdas) == 0:
        return float('inf'), float('inf'), 100.0

    grid = gpd.GeoDataFrame(
        geometry=celdas,
        crs=cali_gdf.crs
    ).reset_index(drop=True)

    # --------------------------------------------------
    # 5. Contar eventos por hexágono
    # --------------------------------------------------
    join = gpd.sjoin(
        puntos_gdf,
        grid,
        how="inner",
        predicate="within"
    )

    conteo = join.groupby("index_right").size()

    # Incluir también los hexágonos sin eventos
    n_i_h = np.zeros(len(grid), dtype=int)

    n_i_h[conteo.index.to_numpy(dtype=int)] = (
        conteo.to_numpy(dtype=int)
    )

    # --------------------------------------------------
    # 6. Calcular rho_i_h de eventos por km²
    # --------------------------------------------------
    # Área teórica de un hexágono regular:
    # A = (3 * sqrt(3) / 2) * lado²

    area_hex_m2 = (3 * np.sqrt(3) / 2) * lado**2
    area_hex_km2 = area_hex_m2 / 1e6

    rho_i_h = n_i_h / area_hex_km2

    var_rho_h = float(np.var(rho_i_h))

    # --------------------------------------------------
    # 7. Número de celdas
    # --------------------------------------------------
    N_h = float(len(grid))

    # --------------------------------------------------
    # 8. Porcentaje de celdas vacías
    # --------------------------------------------------
    N_0_h = (n_i_h == 0).sum()
    V_h = float(N_0_h / N_h * 100)

    return var_rho_h, N_h, V_h

# ========== PROBLEMA DE OPTIMIZACIÓN ==========
class OptimizacionMapaCalor(ElementwiseProblem):
    """
    Optimización multi-objetivo para tamaño de celda
    """
    def __init__(self):
        super().__init__(
            n_var=1,
            n_obj=3,
            xl=np.array([h_min]),
            xu=np.array([h_max])
        )
    
    def _evaluate(self, x, out, *args, **kwargs):
        h = float(x[0])
        var_rho_h, N_h, V_h = calcular_metricas(puntos, cali, h)
        
        # Normalizar objetivos
        f1_h = var_rho_h / VARIANCE_SCALE
        f2_h = N_h / CELL_COUNT_SCALE
        
        out["F"] = np.array([f1_h, f2_h, V_h], dtype=float)


# ========== EJECUTAR NSGA-II ==========
print("\n[4/4] Ejecutando optimización NSGA-II...")
print("Esto puede tomar varios minutos...\n")

problem = OptimizacionMapaCalor()

algorithm = NSGA2(
    pop_size=50,
    eliminate_duplicates=True
)

termination = get_termination("n_gen", 8)

res = minimize(
    problem,
    algorithm,
    termination,
    seed=42,
    verbose=True,
    save_history=False
)

# ========== ANALIZAR RESULTADOS ==========
print("\n" + "=" * 70)
print("RESULTADOS DE OPTIMIZACIÓN")
print("=" * 70)

h_pareto = res.X
F_pareto = res.F

# Calcular número total de evaluaciones
pop_size = 50
n_generaciones = 8
total_evaluaciones = pop_size * n_generaciones
N_pareto = len(h_pareto)

print(f"\n Información del algoritmo NSGA-II:")
print(f"   • Tamaño de población: {pop_size}")
print(f"   • Número de generaciones: {n_generaciones}")
print(f"   • Total de evaluaciones: {total_evaluaciones}")
print(f"   • Soluciones en frente de Pareto: {N_pareto}")

# Calcular métricas detalladas para cada solución
pareto_solutions = []
for h in h_pareto[:, 0]:
    var_rho_h, N_h, V_h = calcular_metricas(puntos, cali, h)
    N_events = len(puntos)
    E_bar_h = N_events / N_h
    pareto_solutions.append({
        'h': h,
        'var_rho_h': var_rho_h,
        'N_h': int(N_h),
        'V_h': V_h,
        'E_bar_h': E_bar_h
    })

pareto_df = pd.DataFrame(pareto_solutions)
pareto_df = pareto_df.sort_values('E_bar_h', ascending=False)

print("\nTOP 15 SOLUCIONES ÓPTIMAS:")
print("-" * 100)
print(f"{'Tamaño':<12} {'N° Celdas':<12} {'Eventos/Celda':<18} {'% Vacías':<12} {'Varianza':<15}")
print("-" * 100)
for _, row in pareto_df.head(15).iterrows():
    print(f"{row['h']:>7.1f} m    {row['N_h']:>8}    "
          f"{row['E_bar_h']:>13.2f}      {row['V_h']:>8.1f}%    "
          f"{row['var_rho_h']:>12.2f}")

# ========== SELECCIONAR MEJOR SOLUCIÓN DEL FRENTE DE PARETO ==========
print("\n" + "=" * 70)
print("SELECCIÓN DE SOLUCIÓN ÓPTIMA DEL FRENTE DE PARETO")
print("=" * 70)

print(f"\n Configuración del algoritmo NSGA-II:")
print(f"   • Tamaño de población: {pop_size}")
print(f"   • Número de generaciones: {n_generaciones}")
print(f"   • Evaluaciones totales: {total_evaluaciones}")
print(f"   • Soluciones en frente de Pareto: {N_pareto}")

print(f"\n Criterios de selección de la solución final:")
print(f"   1. Eventos por celda: entre {E_strict_min:g} y {E_strict_max:g}")
print(f"   2. Celdas vacías: < {V_strict_max:g}%")
print(f"   3. Objetivo de eventos por celda: {E_target:g}")
print(f"   4. Número de celdas: razonable para visualización")

# Filtrar soluciones válidas
F_feasible = pareto_df[
    (pareto_df['E_bar_h'] >= E_strict_min) &
    (pareto_df['E_bar_h'] <= E_strict_max) &
    (pareto_df['V_h'] < V_strict_max)
]

print(f"\n Soluciones que cumplen criterios estrictos: {len(F_feasible)}")

if len(F_feasible) == 0:
    print(f"   Ninguna solución cumple criterios estrictos, relajando...")
    # Si no hay soluciones que cumplan criterios estrictos, relajar
    F_feasible = pareto_df[
        (pareto_df['E_bar_h'] >= E_relaxed_min) &
        (pareto_df['V_h'] < V_relaxed_max)
    ]
    print(f"  Soluciones con criterios relajados: {len(F_feasible)}")

if len(F_feasible) > 0:
    # Elegir la que tenga eventos/celda más cercano a diez (valor ideal)
    deviation_from_target = F_feasible['E_bar_h'].sub(E_target).abs()
    selected_index = deviation_from_target.idxmin()
    selected_solution = F_feasible.loc[selected_index]
    selection_criterion = f"más cercano a {E_target:g} eventos/celda"
else:
    # Fallback: seleccionar por eventos/celda
    selected_index = pareto_df['E_bar_h'].idxmax()
    selected_solution = pareto_df.loc[selected_index]
    selection_criterion = "máximo eventos/celda (fallback)"

h_selected = selected_solution['h']

print(f"\n   Solución seleccionada por: {selection_criterion}")
print(f"   Distancia al objetivo ({E_target:g} eventos/celda): "
      f"{abs(selected_solution['E_bar_h'] - E_target):.2f}")

print("\n" + "=" * 70)
print(" RECOMENDACIÓN ÓPTIMA ")
print("=" * 70)
print(f"Tamaño de celda:     {h_selected:.1f} metros")
print(f"Número de celdas:    {selected_solution['N_h']:,}")
print(f"Eventos por celda:   {selected_solution['E_bar_h']:.2f}")
print(f"Celdas vacías:       {selected_solution['V_h']:.1f}%")
print(f"Varianza:            {selected_solution['var_rho_h']:.2f}")
print("=" * 70)

# ========== ANÁLISIS ADICIONAL ==========
print("\nANÁLISIS COMPARATIVO:")
print("-" * 70)

# ========== VISUALIZACIÓN ==========
print("\n[5/5] Generando visualización comparativa...")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Gráfico 1: Frente de Pareto (Varianza vs Número de celdas)
ax1 = axes[0, 0]
scatter1 = ax1.scatter(F_pareto[:, 1], F_pareto[:, 0], 
                       c=F_pareto[:, 2], cmap='RdYlGn_r', s=100, alpha=0.7)
ax1.set_xlabel('N° Celdas (normalizado)', fontsize=11)
ax1.set_ylabel('Varianza (normalizada)', fontsize=11)
ax1.set_title('Frente de Pareto: Varianza vs N° Celdas', fontsize=12, weight='bold')
plt.colorbar(scatter1, ax=ax1, label='% Celdas Vacías')
ax1.grid(True, alpha=0.3)

# Gráfico 2: Tamaño vs Eventos por celda
ax2 = axes[0, 1]
ax2.scatter(pareto_df['h'], pareto_df['E_bar_h'], 
            c=pareto_df['V_h'], cmap='RdYlGn_r', s=100, alpha=0.7)
ax2.axhline(y=E_target, color='red', linestyle='--',
            label=f'Objetivo ({E_target:g} eventos/celda)')
ax2.axvline(x=h_selected, color='green', linestyle='--', linewidth=2, 
            label=f'Óptimo ({h_selected:.0f}m)')
ax2.set_xlabel('Tamaño de Celda (metros)', fontsize=11)
ax2.set_ylabel('Eventos por Celda', fontsize=11)
ax2.set_title('Tamaño de Celda vs Densidad de Eventos', fontsize=12, weight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)

# Gráfico 3: Tamaño vs % Celdas vacías
ax3 = axes[1, 0]
ax3.plot(pareto_df['h'], pareto_df['V_h'], 'o-', 
         markersize=8, linewidth=2, color='steelblue')
ax3.axvline(x=h_selected, color='green', linestyle='--', linewidth=2,
            label=f'Óptimo ({h_selected:.0f}m)')
ax3.axhline(y=70, color='red', linestyle='--', alpha=0.5, label='Límite aceptable')
ax3.set_xlabel('Tamaño de Celda (metros)', fontsize=11)
ax3.set_ylabel('% Celdas Vacías', fontsize=11)
ax3.set_title('Tamaño de Celda vs Celdas Vacías', fontsize=12, weight='bold')
ax3.legend()
ax3.grid(True, alpha=0.3)

# Gráfico 4: Tamaño vs Número de celdas
ax4 = axes[1, 1]
ax4.plot(pareto_df['h'], pareto_df['N_h'], 's-', 
         markersize=8, linewidth=2, color='darkorange')
ax4.axvline(x=h_selected, color='green', linestyle='--', linewidth=2,
            label=f'Óptimo ({h_selected:.0f}m)')
ax4.set_xlabel('Tamaño de Celda (metros)', fontsize=11)
ax4.set_ylabel('Número de Celdas', fontsize=11)
ax4.set_title('Tamaño de Celda vs Número Total de Celdas', fontsize=12, weight='bold')
ax4.legend()
ax4.grid(True, alpha=0.3)

plt.suptitle(f'Optimización Multi-Objetivo - Tamaño Óptimo: {h_selected:.0f}m', 
             fontsize=14, weight='bold', y=0.995)
plt.tight_layout()
fig_path = os.path.join(os.path.dirname(__file__), 'resultados_optimizacion_nsga.png')
fig.savefig(fig_path, dpi=300, bbox_inches='tight')
plt.close(fig)
print(f"Grafica comparativa guardada en: {fig_path}")

print("\n" + "=" * 70)
print(" OPTIMIZACIÓN COMPLETADA")
print("=" * 70)
print(f"\nResumen:")
print(f"  • Total de eventos analizados: {len(puntos):,}")
print(f"  • Evaluaciones realizadas (NSGA-II): {total_evaluaciones}")
print(f"  • Soluciones en frente de Pareto: {N_pareto}")
print(f"  • Tamaño óptimo de celda: {h_selected:.1f} metros")
print(f"  • Cobertura del mapa: {100 - selected_solution['V_h']:.1f}%")
print("\nUsa este valor en tu código de georeferenciación:")
print(f"  LADO_HEX = {h_selected:.1f}  # metros\n")


from pathlib import Path
import json

resultados_dir = Path(__file__).resolve().parent.parent / "optimizacion_celda"
resultados_dir.mkdir(exist_ok=True)

# 1. Exportar mejorcelda
config = {
    'celda': float(h_selected),
    'metodo': 'NSGA II',
}

out_config = resultados_dir / "nsgacelda2.json"
out_config.write_text(json.dumps(config, indent=2))
print(f" Exportado: {out_config}")
