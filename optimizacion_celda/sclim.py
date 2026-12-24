import osmnx as ox
import geopandas as gpd
import numpy as np
from shapely.geometry import box
from skopt import gp_minimize, forest_minimize
from skopt.space import Real
from skopt.utils import use_named_args
import pandas as pd
import warnings
from pathlib import Path
warnings.filterwarnings('ignore')

print("=" * 80)
print(" " * 20 + "OPTIMIZACIÓN BAYESIANA - TAMAÑO DE CELDA")
print("=" * 80)

# ========== FUNCIONES DE CARGA ==========

def cargar_csv(archivo):
    """Carga y procesa un archivo CSV"""
    try:
        df = pd.read_csv(archivo, encoding='utf-8', on_bad_lines='skip')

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
print("\n[1/5] Cargando archivos de delitos...")

base_dir = Path(__file__).resolve().parent.parent / "data_base"
datasets = []
archivos_a_buscar = [
    'Hurtos_fiscalia.csv',
    'Homicidios_fiscalia.csv',
    'Delitos_Sexuales_fiscalia.csv',
    'Extorsion_fiscalia.csv',
    'Lesiones_fiscalia.csv',
    'Violencia_Intrafamiliar_fiscalia.csv',
]

archivos_cargados = 0
for archivo in archivos_a_buscar:
    ruta = base_dir / archivo
    if ruta.is_file():
        df = cargar_csv(str(ruta))
        if df is not None and len(df) > 0:
            datasets.append(df)
            archivos_cargados += 1


if archivos_cargados == 0:
    print("\n✗ ERROR: No se encontró ningún archivo CSV válido")
    exit()

# Combinar datasets
df = pd.concat(datasets, ignore_index=True)
print(f"\n✓ Total combinado: {len(df):,} registros")

# ========== CARGAR MAPA DE CALI ==========
print("\n[2/5] Cargando límites de Cali...")
cali = ox.geocode_to_gdf("Santiago de Cali, Colombia", which_result=2)

cali = cali.to_crs(3116)

try:
    area_cali = cali.geometry.union_all()
except AttributeError:
    area_cali = cali.geometry.unary_union

print(" Mapa de Cali cargado")

# ========== CREAR GEODATAFRAME ==========
print("\n Georeferenciando puntos...")
puntos = gpd.GeoDataFrame(
    df, 
    geometry=gpd.points_from_xy(df['x'], df['y']), 
    crs="EPSG:4326"
)
puntos = puntos.to_crs(3116)
puntos = puntos[puntos.within(area_cali)]
print(f"Puntos dentro de Cali: {len(puntos):,}")

N_events = len(puntos)

# ========== FUNCIÓN DE MÉTRICAS ==========
def calcular_metricas_completas(puntos_gdf, cali_gdf, h_m):
    """Calcula todas las métricas relevantes"""
    minx, miny, maxx, maxy = cali_gdf.total_bounds
    
    x_coords = np.arange(minx, maxx + h_m, h_m)
    y_coords = np.arange(miny, maxy + h_m, h_m)
    
    celdas = []
    for x in x_coords[:-1]:
        for y in y_coords[:-1]:
            celda = box(x, y, x + h_m, y + h_m)
            if celda.intersects(area_cali):
                celdas.append(celda)
    
    if len(celdas) == 0:
        return None
    
    grid = gpd.GeoDataFrame(geometry=celdas, crs=cali_gdf.crs)
    join = gpd.sjoin(puntos_gdf, grid, how="inner", predicate="within")
    conteo = join.groupby("index_right").size()
    
    n_i_h = np.zeros(len(grid))
    n_i_h[conteo.index] = conteo.values
    
    N_h = len(grid)
    E_bar_h = N_events / N_h
    N_0_h = np.sum(n_i_h == 0)
    V_h = 100 * N_0_h / N_h
    
    area_hex_km2 = ((3 * np.sqrt(3) / 2) * h_m**2) / 1e6
    rho_i_h = n_i_h / area_hex_km2
    varianza = np.var(rho_i_h)
    sigma_rho_h = np.std(rho_i_h)
    rho_bar_h = np.mean(rho_i_h)
    CV_h = sigma_rho_h / (rho_bar_h + 1e-6)
    
    celdas_con_datos = n_i_h[n_i_h > 0]
    if len(celdas_con_datos) > 0:
        min_eventos = celdas_con_datos.min()
        max_eventos = celdas_con_datos.max()
        mediana_eventos = np.median(celdas_con_datos)
        q25 = np.percentile(celdas_con_datos, 25)
        q75 = np.percentile(celdas_con_datos, 75)
        iqr = q75 - q25
    else:
        min_eventos = max_eventos = mediana_eventos = q25 = q75 = iqr = 0
    
    return {
        'N_h': N_h,
        'E_bar_h': E_bar_h,
        'V_h': V_h,
        'varianza': varianza,
        'sigma_rho_h': sigma_rho_h,
        'CV_h': CV_h,
        'min_eventos': min_eventos,
        'max_eventos': max_eventos,
        'mediana_eventos': mediana_eventos,
        'q25': q25,
        'q75': q75,
        'iqr': iqr
    }

# ========== FUNCIÓN OBJETIVO ==========
historico_evaluaciones = []
contador_evaluaciones = [0]

def funcion_objetivo_compuesta(h):
    """
    Función objetivo para MINIMIZAR
    Menor valor = mejor solución
    """
    h = float(h)
    contador_evaluaciones[0] += 1
    
    metricas = calcular_metricas_completas(puntos, cali, h)
    
    if metricas is None:
        return 1000.0
    
    E_bar_h = metricas['E_bar_h']
    V_h = metricas['V_h']
    N_h = metricas['N_h']
    CV_h = metricas['CV_h']
    varianza = metricas['varianza']
    
    # COMPONENTE 1: Eventos por celda (objetivo: 8-12)
    E_target = 10
    if E_bar_h < 5:
        P_E_h = (5 - E_bar_h) ** 2 * 10
    elif E_bar_h > 20:
        P_E_h = (E_bar_h - 20) ** 2 * 0.5
    else:
        P_E_h = abs(E_bar_h - E_target) ** 2
    
    # COMPONENTE 2: Celdas vacías
    if V_h < 15:
        P_V_h = V_h * 0.5
    elif V_h < 30:
        P_V_h = V_h * 2
    else:
        P_V_h = V_h * 5
    
    # COMPONENTE 3: Número de celdas (100-2000 ideal)
    if N_h < 50:
        P_N_h = (50 - N_h) * 2
    elif N_h > 2000:
        P_N_h = (N_h - 2000) * 0.1
    else:
        P_N_h = 0
    
    # COMPONENTE 4: Coeficiente de variación (0.8-2.5 ideal)
    if CV_h < 0.5:
        P_CV_h = (0.5 - CV_h) ** 2 * 20
    elif CV_h > 3.0:
        P_CV_h = (CV_h - 3.0) ** 2 * 10
    else:
        P_CV_h = 0
    
    w_E = 2.0
    w_V = 1.5
    w_N = 0.3
    w_CV = 0.8

    f_h = (
        w_E * P_E_h +
        w_V * P_V_h +
        w_N * P_N_h +
        w_CV * P_CV_h
    )
    
    score_calidad = max(0, 100 - f_h * 2)
    
    historico_evaluaciones.append({
        'iteracion': contador_evaluaciones[0],
        'h': h,
        'f_h': f_h,
        'score_calidad': score_calidad,
        'E_bar_h': E_bar_h,
        'V_h': V_h,
        'N_h': N_h,
        'CV_h': CV_h,
        'varianza': varianza
    })
    
    if contador_evaluaciones[0] % 5 == 0:
        print(f"  Evaluación {contador_evaluaciones[0]:3d}: h={h:7.1f}m | "
              f"score={f_h:7.2f} | eventos/celda={E_bar_h:5.2f}")
    
    return f_h

# ========== ESPACIO DE BÚSQUEDA ==========
space = [Real(50.0, 250.0, name='h')]

@use_named_args(space)
def objetivo_wrapper(h):
    return funcion_objetivo_compuesta(h)

# ========== OPTIMIZACIÓN ==========
print("\n[4/5] Ejecutando optimización bayesiana...")
print("=" * 80)

metodos = {
    'Gaussian Process': 'gp',
    'Random Forest': 'forest'
}

resultados_metodos = {}

for nombre_metodo, codigo in metodos.items():
    print(f"\n{'='*80}")
    print(f" Método: {nombre_metodo}")
    print(f"{'='*80}")
    
    historico_evaluaciones.clear()
    contador_evaluaciones[0] = 0
    
    if codigo == 'gp':
        resultado = gp_minimize(
            objetivo_wrapper,
            space,
            n_calls=50,
            n_initial_points=15,
            acq_func='EI',
            random_state=42
                    
        )
        
    else:  # Random Forest
        # Nota: forest_minimize usa ExtraTreesRegressor por defecto
        # No se puede usar RandomForestRegressor con oob_score en este contexto
        # porque genera conflictos con return_std en la optimización bayesiana
        
        resultado = forest_minimize(
            objetivo_wrapper,
            space,
            n_calls=50,
            n_initial_points=15,
            random_state=42
        ) 
    
    # Guardar resultados
    resultados_metodos[nombre_metodo] = {
        'resultado': resultado,
        'historico': historico_evaluaciones.copy(),
        'h_optimo': resultado.x[0],
        'score_optimo': resultado.fun
    }
    
    # Mostrar resultados del método
    print(f"\n {nombre_metodo} completado")
    print(f"   Tamaño óptimo: {resultado.x[0]:.1f} m")
    print(f"   Score: {resultado.fun:.3f}")
    print(f"   Total de evaluaciones: {len(resultado.x_iters)}")
    
    # Mostrar información específica del Gaussian Process
    if codigo == 'gp':
        modelo_gp = resultado.models[-1]
        
        # Calcular error de predicción: mu, sigma = model.predict(X, return_std=True)
        X_evaluados = np.array(resultado.x_iters).reshape(-1, 1)
        y_real = np.array(resultado.func_vals)
        mu, sigma = modelo_gp.predict(X_evaluados, return_std=True)  # mu=predicción, sigma=incertidumbre
        
        errores_absolutos = np.abs(y_real - mu)
        mae = np.mean(errores_absolutos)
        mediana_error = np.median(errores_absolutos)
        
        # Analizar incertidumbre cerca del óptimo
        idx_optimo = np.argmin(y_real)  # Índice del mejor valor real
        h_optimo = X_evaluados[idx_optimo][0]
        
        # Calcular distancias al óptimo
        distancias_al_optimo = np.abs(X_evaluados.flatten() - h_optimo)
        
        # Puntos cercanos al óptimo (dentro de 10m)
        cercanos = distancias_al_optimo < 10
        if np.sum(cercanos) > 0:
            incertidumbre_cerca = np.mean(sigma[cercanos])
        else:
            incertidumbre_cerca = np.nan
        
        # Puntos lejanos al óptimo (más de 30m)
        lejanos = distancias_al_optimo > 30
        if np.sum(lejanos) > 0:
            incertidumbre_lejos = np.mean(sigma[lejanos])
        else:
            incertidumbre_lejos = np.nan

    # Mostrar parámetros del modelo Random Forest
    if codigo == 'forest':
        modelo_rf = resultado.models[-1]
        params = modelo_rf.get_params()
        tipo_modelo = type(modelo_rf).__name__
        
        # Formatear valores para mejor legibilidad
        max_depth_str = params.get('max_depth') if params.get('max_depth') is not None else 'Sin límite'
        max_features_str = params.get('max_features') if params.get('max_features') is not None else 'auto'

        # Calcular error de predicción: abs(y_real - y_pred)
        X_evaluados = np.array(resultado.x_iters).reshape(-1, 1)  # Puntos evaluados
        y_real = np.array(resultado.func_vals)  # Valores reales obtenidos
        y_pred = modelo_rf.predict(X_evaluados)  # Predicciones del modelo
        
        errores_absolutos = np.abs(y_real - y_pred)
        mae = np.mean(errores_absolutos)  # Mean Absolute Error
        mediana_error = np.median(errores_absolutos)  # Mediana del error

# ========== COMPARACIÓN ==========
print("\n[5/5] Comparando resultados...")
print("=" * 80)
print("COMPARACIÓN DE MÉTODOS")
print("=" * 80)

comparacion = []
for nombre, datos in resultados_metodos.items():
    h_opt = datos['h_optimo']
    metricas = calcular_metricas_completas(puntos, cali, h_opt)
    
    comparacion.append({
        'metodo': nombre,
        'h': h_opt,
        'score_opt': datos['score_optimo'],
        'E_bar_h': metricas['E_bar_h'],
        'V_h': metricas['V_h'],
        'N_h': metricas['N_h'],
        'CV_h': metricas['CV_h']
    })

df_comparacion = pd.DataFrame(comparacion)

print("\n" + "-"*95)
print(f"{'Método':<22} {'Tamaño (m)':<12} {'Score':<10} {'Eventos/Celda':<15} {'% Vacías':<12} {'N° Celdas':<10}")
print("-"*95)
for _, row in df_comparacion.iterrows():
    print(f"{row['metodo']:<22} {row['h']:>9.1f}    {row['score_opt']:>7.3f}    "
          f"{row['E_bar_h']:>11.2f}      {row['V_h']:>8.1f}%    {int(row['N_h']):>8}")
print("-"*95)

# Seleccionar mejor método
mejor_metodo_idx = df_comparacion['score_opt'].idxmin()
mejor_metodo = df_comparacion.loc[mejor_metodo_idx]
mejorcelda = mejor_metodo['h']

# Exportar resultado
mejorcelda = float(mejor_metodo['h'])

from pathlib import Path
import json

out_mod = Path(__file__).resolve().parent / "mejorcelda.py"
out_mod.write_text(f"mejorcelda = {mejorcelda!r}\n")

out_json = Path(__file__).resolve().parent / "mejorcelda.json"
out_json.write_text(json.dumps({"mejorcelda": mejorcelda}))

print(f"\n✓ Valor exportado a: {out_mod} and {out_json}")

print("\n" + "=" * 80)
print(" RESULTADO ÓPTIMO")
print("=" * 80)
print(f"Método ganador:          {mejor_metodo['metodo']}")
print(f"Tamaño óptimo de celda:  {mejorcelda:.1f} metros")
print(f"Eventos por celda:       {mejor_metodo['E_bar_h']:.2f}")
print(f"Celdas vacías:           {mejor_metodo['V_h']:.1f}%")
print(f"Número de celdas:        {int(mejor_metodo['N_h']):,}")
print(f"Coeficiente variación:   {mejor_metodo['CV_h']:.2f}")
print(f"Score de optimización:   {mejor_metodo['score_opt']:.3f}")
print("=" * 80)

# ========== EXPORTAR SOLO RESULTADOS PRINCIPALES ==========
print("[7/6] Exportando resultados principales...")

from pathlib import Path
import json

resultados_dir = Path(__file__).resolve().parent.parent / "optimizacion_celda"
resultados_dir.mkdir(exist_ok=True)

# 1. Exportar mejorcelda
config = {
    'mejorcelda': float(mejorcelda),
    'mejor_metodo': mejor_metodo['metodo'],
}

out_config = resultados_dir / "mejorcelda.json"
out_config.write_text(json.dumps(config, indent=2))
print(f"✓ Exportado: {out_config}")

# 2. Exportar métodos con sus tamaños óptimos
metodos_export = {}
for nombre, datos in resultados_metodos.items():
    metodos_export[nombre] = {
        'h_optimo': float(datos['h_optimo']),
        'score_optimo': float(datos['score_optimo'])
    }

out_config = resultados_dir / "metodos_optimizacion.json"
out_config.write_text(json.dumps(metodos_export, indent=2))
print(f"✓ Exportado: {out_config}")

print(f"\n✓ Archivos exportados en: {resultados_dir}")
print("=" * 80)