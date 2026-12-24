import json 
from pathlib import Path
import numpy as np 
from scipy.interpolate import griddata 
import scipy.io as sio
from shapely.geometry import shape


# Leer GeoJSON (el pipeline lo exporta dentro de images/)
base_dir = Path(__file__).resolve().parent
geojson_candidates = (
    base_dir.parent / 'images' / 'grid_cali.geojson',
    base_dir / 'images' / 'grid_cali.geojson',
    base_dir / 'grid_cali.geojson',
)
geojson_path = next((path for path in geojson_candidates if path.exists()), geojson_candidates[0])

with geojson_path.open('r', encoding='utf-8') as f: 
    geojson_data = json.load(f)

x_real, y_real, I_i_values = [], [], []
bounds_real = [float('inf'), float('inf'), float('-inf'), float('-inf')]

# Extraer coordenadas y valor de riesgo
for feature in geojson_data['features']: 
    geom = feature['geometry'] 
    props = feature['properties'] 
    # Acepta ambos nombres de atributo; el valor predeterminado es el que
    # exporta georeferencia.py.
    I_i = props.get('indice_inseguridad', props.get('risk'))
    try:
        I_i = float(I_i)
    except (TypeError, ValueError):
        continue
    if not np.isfinite(I_i):
        continue

    # La grilla exportada contiene polígonos; usar su centroide. También se
    # admiten geometrías Point si el GeoJSON de entrada las contiene.
    try:
        geometry = shape(geom)
        if geometry.is_empty:
            continue
        point = geometry if geometry.geom_type == 'Point' else geometry.centroid
        gx, gy = point.x, point.y
    except (TypeError, ValueError, KeyError):
        continue

    min_x, min_y, max_x, max_y = geometry.bounds
    bounds_real[0] = min(bounds_real[0], min_x)
    bounds_real[1] = min(bounds_real[1], min_y)
    bounds_real[2] = max(bounds_real[2], max_x)
    bounds_real[3] = max(bounds_real[3], max_y)
    x_real.append(gx)
    y_real.append(gy)
    I_i_values.append(I_i)

# Generar malla regular para toda la extensión del mapa de Cali
if not I_i_values:
    raise ValueError(
        f'No se encontraron valores de riesgo válidos en {geojson_path}'
    )

x_min, y_min, x_max, y_max = bounds_real
if x_max <= x_min or y_max <= y_min:
    raise ValueError(f'La extensión del mapa en {geojson_path} no es válida: {bounds_real}')

# Normalizar toda la extensión del mapa al rango usado por MATLAB.
x_norm = (np.asarray(x_real) - x_min) / (x_max - x_min) * 1000
y_norm = (np.asarray(y_real) - y_min) / (y_max - y_min) * 1000
x_norm_grid, y_norm_grid = np.meshgrid(np.linspace(0, 1000, 101), np.linspace(0, 1000, 101))

# Interpolación lineal; completar fuera del casco convexo con el vecino más
# cercano para que la matriz no contenga NaN (incluye el caso de un solo punto).
normalized_points = np.column_stack((x_norm, y_norm))
I_values = np.asarray(I_i_values, dtype=float)
if len(I_values) >= 3:
    I_grid = griddata(normalized_points, I_values, (x_norm_grid, y_norm_grid), method='linear')
else:
    I_grid = np.full(x_norm_grid.shape, np.nan, dtype=float)

missing = ~np.isfinite(I_grid)
if missing.any():
    I_grid[missing] = griddata(normalized_points, I_values, (x_norm_grid[missing], y_norm_grid[missing]), method='nearest')
    
# Guardar matriz R_grid para MATLAB 
sio.savemat(base_dir / 'R_grid.mat', {'R_grid': I_grid}) 
print("¡Matriz R_grid.mat creada exitosamente!")
