import osmnx as ox
import geopandas as gpd
import numpy as np
import matplotlib
matplotlib.use('Agg')
from skopt import gp_minimize, forest_minimize
from skopt.space import Real
from skopt.utils import use_named_args
import pandas as pd
import warnings
from pathlib import Path
from shapely.geometry import Polygon
warnings.filterwarnings('ignore')

print("=" * 80)
print(" " * 20 + "OPTIMIZACIÃ“N BAYESIANA - TAMAÃ‘O DE CELDA")
print("=" * 80)

# ========== FUNCIONES DE CARGA ==========

def cargar_csv(archivo):
    """Carga y procesa un archivo CSV"""
    try:
        df = pd.read_csv(archivo, encoding='utf-8', on_bad_lines='skip')

        df.columns = df.columns.str.strip().str.lower()
        if 'x' not in df.columns or 'y' not in df.columns:
            return None

        # convertir a numÃ©rico y eliminar filas invÃ¡lidas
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

# Combinar datasets
df = pd.concat(datasets, ignore_index=True)
print(f"\n Total combinado: {len(df):,} registros")

# ========== CARGAR MAPA DE CALI ==========
print("\n[2/5] Cargando lÃ­mites de Cali...")
cali = ox.geocode_to_gdf("Santiago de Cali, Colombia", which_result=2)
cali = cali.to_crs(3116)

try:
    area_cali = cali.geometry.union_all()
except AttributeError:
    area_cali = cali.geometry.unary_union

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

N_events = len(puntos)

# ========== FUNCIÃ“N DE MÃ‰TRICAS ==========

def calcular_metricas_completas(puntos_gdf, cali_gdf, h_m):
    """
    Calcula mÃ©tricas utilizando una cuadrÃ­cula de hexÃ¡gonos regulares completos.

    h_m representa la longitud del lado del hexÃ¡gono, en metros.

    Los hexÃ¡gonos no se recortan con el lÃ­mite de Cali.
    Ãšnicamente se conservan los que intersectan el Ã¡rea de estudio.
    """

    # --------------------------------------------------
    # 1. Obtener el Ã¡rea de Cali
    # --------------------------------------------------
    try:
        area_cali_local = cali_gdf.geometry.union_all()
    except AttributeError:
        area_cali_local = cali_gdf.geometry.unary_union

    minx, miny, maxx, maxy = cali_gdf.total_bounds

    # --------------------------------------------------
    # 2. ParÃ¡metros geomÃ©tricos del hexÃ¡gono
    # --------------------------------------------------
    lado = float(h_m)

    dx = np.sqrt(3) * lado
    dy = 1.5 * lado

    # --------------------------------------------------
    # 3. Generar centros de los hexÃ¡gonos
    # --------------------------------------------------
    y_centros = np.arange(
        miny - 2 * lado,
        maxy + 2 * lado,
        dy
    )

    x_base = np.arange(
        minx - 2 * lado,
        maxx + 2 * lado,
        dx
    )

    celdas = []

    for fila, cy in enumerate(y_centros):

        # Desplazamiento alternado de las filas
        desplazamiento = (fila % 2) * (dx / 2)

        for cx_base in x_base:

            cx = cx_base + desplazamiento

            # Crear los seis vÃ©rtices del hexÃ¡gono
            vertices = [
                (
                    cx + lado * np.cos(np.radians(30 + 60 * k)),
                    cy + lado * np.sin(np.radians(30 + 60 * k))
                )
                for k in range(6)
            ]

            hexagono = Polygon(vertices)

            # Conservar el hexÃ¡gono COMPLETO si intersecta Cali
            if hexagono.intersects(area_cali_local):
                celdas.append(hexagono)

    # --------------------------------------------------
    # 4. Verificar generaciÃ³n de celdas
    # --------------------------------------------------
    if len(celdas) == 0:
        return None

    grid = gpd.GeoDataFrame(
        geometry=celdas,
        crs=cali_gdf.crs
    ).reset_index(drop=True)

    # --------------------------------------------------
    # 5. Asignar eventos a los hexÃ¡gonos completos
    # --------------------------------------------------
    join = gpd.sjoin(
        puntos_gdf,
        grid,
        how="inner",
        predicate="within"
    )

    conteo = join.groupby("index_right").size()

    # Incluir tambiÃ©n los hexÃ¡gonos sin eventos
    n_i_h = np.zeros(len(grid), dtype=int)

    n_i_h[conteo.index.to_numpy(dtype=int)] = (
        conteo.to_numpy(dtype=int)
    )

    # Verificar eventos asignados
    N_events = join.index.nunique()
    N_unassigned_events = len(puntos_gdf) - N_events

    # --------------------------------------------------
    # 6. MÃ©tricas generales
    # --------------------------------------------------
    N_h = len(grid)

    E_bar_h = N_events / N_h

    N_0_h = np.sum(n_i_h == 0)
    V_h = (N_0_h / N_h) * 100

    # --------------------------------------------------
    # 7. Calcular rho_i_h usando el Ã¡rea COMPLETA
    # --------------------------------------------------
    # Ãrea teÃ³rica de un hexÃ¡gono regular:
    # A = (3 * sqrt(3) / 2) * ladoÂ²

    area_hex_m2 = (3 * np.sqrt(3) / 2) * lado**2
    area_hex_km2 = area_hex_m2 / 1e6

    # Todas las celdas tienen exactamente la misma Ã¡rea
    rho_i_h = n_i_h / area_hex_km2

    # --------------------------------------------------
    # 8. EstadÃ­sticas de rho_i_h
    # --------------------------------------------------
    varianza = float(np.var(rho_i_h))
    sigma_rho_h = float(np.std(rho_i_h))
    rho_bar_h = float(np.mean(rho_i_h))

    CV_h = sigma_rho_h / (rho_bar_h + 1e-6)

    # --------------------------------------------------
    # 9. EstadÃ­sticas de eventos por celda
    # --------------------------------------------------
    celdas_con_datos = n_i_h[
        n_i_h > 0
    ]

    if len(celdas_con_datos) > 0:

        min_eventos = int(celdas_con_datos.min())
        max_eventos = int(celdas_con_datos.max())
        mediana_eventos = float(np.median(celdas_con_datos))

        q25 = float(np.percentile(celdas_con_datos, 25))
        q75 = float(np.percentile(celdas_con_datos, 75))

        iqr = q75 - q25

    else:
        min_eventos = 0
        max_eventos = 0
        mediana_eventos = 0
        q25 = 0
        q75 = 0
        iqr = 0

    # --------------------------------------------------
    # 10. Retornar resultados
    # --------------------------------------------------
    return {
        'N_h': N_h,
        'N_events': N_events,
        'N_0_h': N_0_h,
        'N_unassigned_events': N_unassigned_events,
        'E_bar_h': E_bar_h,
        'V_h': V_h,
        'varianza': varianza,
        'rho_bar_h': rho_bar_h,
        'sigma_rho_h': sigma_rho_h,
        'CV_h': CV_h,
        'min_eventos': min_eventos,
        'max_eventos': max_eventos,
        'mediana_eventos': mediana_eventos,
        'q25': q25,
        'q75': q75,
        'iqr': iqr,
        'area_hex_m2': area_hex_m2,
        'area_hex_km2': area_hex_km2
    }

# ========== FUNCIÃ“N OBJETIVO ==========
historico_evaluaciones = []
contador_evaluaciones = [0]

def funcion_objetivo_compuesta(h):
    """
    FunciÃ³n objetivo para MINIMIZAR
    Menor valor = mejor soluciÃ³n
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
    
    # COMPONENTE 1: Eventos por celda (objetivo: 10)
    if E_bar_h < 5:
        P_E_h = 10 * (5 - E_bar_h) ** 2
    elif E_bar_h <= 20:
        P_E_h = (E_bar_h - 10) ** 2
    else:
        P_E_h = 0.5 * (E_bar_h - 20) ** 2
    
    # COMPONENTE 2: Celdas vacÃ­as
    if V_h < 15:
        P_V_h = V_h * 0.5
    elif V_h < 30:
        P_V_h = V_h * 2
    else:
        P_V_h = V_h * 5
    
    # COMPONENTE 3: NÃºmero de celdas (100-2000 ideal)
    if N_h < 50:
        P_N_h = (50 - N_h) * 2
    elif N_h > 2000:
        P_N_h = (N_h - 2000) * 0.1
    else:
        P_N_h = 0
    
    # COMPONENTE 4: Coeficiente de variaciÃ³n (0.8-2.5 ideal)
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
        print(f"  EvaluaciÃ³n {contador_evaluaciones[0]:3d}: h={h:7.1f}m | "
              f"score={f_h:7.2f} | eventos/celda={E_bar_h:5.2f}")
    
    return f_h

# ========== ESPACIO DE BÃšSQUEDA ==========
space = [Real(50.0, 250.0, name='h')]

@use_named_args(space)
def objetivo_wrapper(h):
    return funcion_objetivo_compuesta(h)

# ========== OPTIMIZACIÃ“N ==========
print("\n[4/5] Ejecutando optimizaciÃ³n bayesiana...")
print("=" * 80)

metodos = {
    'Gaussian Process': 'gp',
    'Random Forest': 'forest'
}

resultados_metodos = {}

for nombre_metodo, codigo in metodos.items():
    print(f"\n{'='*80}")
    print(f" MÃ©todo: {nombre_metodo}")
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
        # porque genera conflictos con return_std en la optimizaciÃ³n bayesiana
        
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
    
    # Mostrar resultados del mÃ©todo
    print(f"\n {nombre_metodo} completado")
    print(f"   TamaÃ±o Ã³ptimo: {resultado.x[0]:.1f} m")
    print(f"   Score: {resultado.fun:.3f}")
    print(f"   Total de evaluaciones: {len(resultado.x_iters)}")
    
    # Mostrar informaciÃ³n especÃ­fica del Gaussian Process
    if codigo == 'gp':
        modelo_gp = resultado.models[-1]
        
        print(f"\n    ParÃ¡metros del Gaussian Process:")
        print(f"      â€¢ Kernel: {modelo_gp.kernel_}")
        print(f"      â€¢ n_restarts_optimizer: {modelo_gp.n_restarts_optimizer}")
        print(f"      â€¢ normalize_y: {modelo_gp.normalize_y}")
        
        # Calcular error de predicciÃ³n: mu, sigma = model.predict(X, return_std=True)
        X_evaluados = np.array(resultado.x_iters).reshape(-1, 1)
        y_real = np.array(resultado.func_vals)
        mu, sigma = modelo_gp.predict(X_evaluados, return_std=True)  # mu=predicciÃ³n, sigma=incertidumbre
        
        errores_absolutos = np.abs(y_real - mu)
        mae = np.mean(errores_absolutos)
        mediana_error = np.median(errores_absolutos)
        
        # Analizar incertidumbre cerca del Ã³ptimo
        idx_optimo = np.argmin(y_real)  # Ãndice del mejor valor real
        h_optimo = X_evaluados[idx_optimo][0]
        
        # Calcular distancias al Ã³ptimo
        distancias_al_optimo = np.abs(X_evaluados.flatten() - h_optimo)
        
        # Puntos cercanos al Ã³ptimo (dentro de 10m)
        cercanos = distancias_al_optimo < 10
        if np.sum(cercanos) > 0:
            incertidumbre_cerca = np.mean(sigma[cercanos])
        else:
            incertidumbre_cerca = np.nan
        
        # Puntos lejanos al Ã³ptimo (mÃ¡s de 30m)
        lejanos = distancias_al_optimo > 30
        if np.sum(lejanos) > 0:
            incertidumbre_lejos = np.mean(sigma[lejanos])
        else:
            incertidumbre_lejos = np.nan
        
        print(f"\n    Error de predicciÃ³n del modelo:")
        print(f"      â€¢ MAE (promedio): {mae:.3f}")
        print(f"      â€¢ Mediana del error: {mediana_error:.3f}")
        print(f"      â€¢ Error mÃ­nimo: {np.min(errores_absolutos):.3f}")
        print(f"      â€¢ Error mÃ¡ximo: {np.max(errores_absolutos):.3f}")
        
        print(f"\n   Scores evaluados durante la optimizaciÃ³n:")
        print(f"      â€¢ Mejor score (mÃ­nimo): {np.min(y_real):.6f}")
        print(f"      â€¢ Peor score (mÃ¡ximo): {np.max(y_real):.6f}")
        print(f"      â€¢ Rango: {np.max(y_real) - np.min(y_real):.6f}")
        
        print(f"\n    AnÃ¡lisis de incertidumbre (Ïƒ):")
        print(f"      â€¢ Incertidumbre promedio global: {np.mean(sigma):.3f}")
        if not np.isnan(incertidumbre_cerca):
            print(f"      â€¢ Cerca del Ã³ptimo (<10m): {incertidumbre_cerca:.3f}")
        if not np.isnan(incertidumbre_lejos):
            print(f"      â€¢ Lejos del Ã³ptimo (>30m): {incertidumbre_lejos:.3f}")
        if not np.isnan(incertidumbre_cerca) and not np.isnan(incertidumbre_lejos):
            reduccion = ((incertidumbre_lejos - incertidumbre_cerca) / incertidumbre_lejos) * 100
            print(f"      â€¢ ReducciÃ³n de incertidumbre: {reduccion:.1f}%")
        print(f"        La incertidumbre disminuye cerca del Ã³ptimo encontrado")
    
    # Mostrar parÃ¡metros del modelo Random Forest
    if codigo == 'forest':
        modelo_rf = resultado.models[-1]
        params = modelo_rf.get_params()
        tipo_modelo = type(modelo_rf).__name__
        
        # Formatear valores para mejor legibilidad
        max_depth_str = params.get('max_depth') if params.get('max_depth') is not None else 'Sin lÃ­mite'
        max_features_str = params.get('max_features') if params.get('max_features') is not None else 'auto'
        

        # Calcular error de predicciÃ³n: abs(y_real - y_pred)
        X_evaluados = np.array(resultado.x_iters).reshape(-1, 1)  # Puntos evaluados
        y_real = np.array(resultado.func_vals)  # Valores reales obtenidos
        y_pred = modelo_rf.predict(X_evaluados)  # Predicciones del modelo
        
        errores_absolutos = np.abs(y_real - y_pred)
        mae = np.mean(errores_absolutos)  # Mean Absolute Error
        mediana_error = np.median(errores_absolutos)  # Mediana del error

# ========== COMPARACIÃ“N ==========
print("\n[5/5] Comparando resultados...")
print("=" * 80)
print("COMPARACIÃ“N DE MÃ‰TODOS")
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
print(f"{'MÃ©todo':<22} {'TamaÃ±o (m)':<12} {'Score':<10} {'Eventos/Celda':<15} {'% VacÃ­as':<12} {'NÂ° Celdas':<10}")
print("-"*95)
for _, row in df_comparacion.iterrows():
    print(f"{row['metodo']:<22} {row['h']:>9.1f}    {row['score_opt']:>7.3f}    "
          f"{row['E_bar_h']:>11.2f}      {row['V_h']:>8.1f}%    {int(row['N_h']):>8}")
print("-"*95)

# Seleccionar mejor mÃ©todo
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

print(f"\n Valor exportado a: {out_mod} and {out_json}")

print("\n" + "=" * 80)
print("RESULTADO Ã“PTIMO")
print("=" * 80)
print(f"MÃ©todo ganador:          {mejor_metodo['metodo']}")
print(f"TamaÃ±o Ã³ptimo de celda:  {mejorcelda:.1f} metros")
print(f"Eventos por celda:       {mejor_metodo['E_bar_h']:.2f}")
print(f"Celdas vacÃ­as:           {mejor_metodo['V_h']:.1f}%")
print(f"NÃºmero de celdas:        {int(mejor_metodo['N_h']):,}")
print(f"Coeficiente variaciÃ³n:   {mejor_metodo['CV_h']:.2f}")
print(f"Score de optimizaciÃ³n:   {mejor_metodo['score_opt']:.3f}")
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
print(f" Exportado: {out_config}")

# 2. Exportar mÃ©todos con sus tamaÃ±os Ã³ptimos
metodos_export = {}
for nombre, datos in resultados_metodos.items():
    metodos_export[nombre] = {
        'h_optimo': float(datos['h_optimo']),
        'score_optimo': float(datos['score_optimo'])
    }

out_config = resultados_dir / "metodos_optimizacion3.json"
out_config.write_text(json.dumps(metodos_export, indent=2))
print(f" Exportado: {out_config}")

print(f"\n Archivos exportados en: {resultados_dir}")
print("=" * 80)