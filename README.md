# Cartographer Visualizer

Scripts de visualización interactiva para entender el funcionamiento interno de **Google Cartographer 2D SLAM**.

Cada script es independiente — no requiere ROS. Solo necesita Python 3 con `numpy` y `matplotlib`.

```bash
pip install numpy matplotlib
```

---

## Estructura

Los scripts siguen el orden del pipeline de Cartographer:

```
Scan LiDAR
    ↓
Motion Filter        → cartographer_params_viz.py
    ↓
Scan Matcher         → scan_matcher_demo.py
(Local SLAM)           scan_matcher_step_by_step.py
                       scan_matcher_translation.py
                       scan_matcher_combined.py
                       scan_matcher_3d_search.py
    ↓
Submap               → submap_building.py
    ↓
Loop Closure         → lc_01_drift.py
(Global SLAM)          lc_02_node_vs_submap.py
                       loop_closure_demo.py
```

---

## Scripts

### `cartographer_params_viz.py`
Visualizador interactivo con **sliders** para los 6 parámetros principales de Cartographer.

Muestra en tiempo real cómo cada parámetro afecta al sistema:
- `motion_filter.max_distance` y `max_angle` → cuándo se crea un nodo
- `linear_search_window` y `angular_search_window` → tamaño de la ventana del scan matcher
- `submaps.resolution` → paso entre candidatos
- `submaps.num_range_data` → cuántos nodos caben en un submap

Métricas actualizadas en tiempo real: candidatos totales, CPU relativo, factores de seguridad.

```bash
python3 cartographer_params_viz.py
```

---

### `scan_matcher_demo.py`
Visión general del **correlative scan matcher**. El robot está en una pose con error de odometría. El matcher busca en una ventana 2D (X, yaw) la pose que mejor coincide con el submap.

Muestra: mapa + poses, heatmap de scores, comparación de scans.

```bash
python3 scan_matcher_demo.py
```

---

### `scan_matcher_step_by_step.py`
El scan matcher explicado **paso a paso** con un giro de 30°.

- T0: robot en yaw=0°, scan acumulado en submap
- T1: robot giró, odometría dice 30° pero la pose real es 25°
- 3 candidatos evaluados: 25°, 30°, 35°
- Cada punto del scan se muestra en verde (hit) o rojo (miss)

```bash
python3 scan_matcher_step_by_step.py
```

---

### `scan_matcher_translation.py`
El scan matcher para **traslación** (avanzar recto).

Mismo concepto que el anterior pero la búsqueda es en X en lugar de yaw. Muestra cómo el scan se desplaza en lugar de rotar y cómo el matcher encuentra la posición correcta.

```bash
python3 scan_matcher_translation.py
```

---

### `scan_matcher_combined.py`
Búsqueda simultánea en **X y yaw** (2 dimensiones).

Muestra un heatmap 2D donde cada celda es un candidato (x, yaw) con su score. El pico del heatmap es la pose corregida.

```bash
python3 scan_matcher_combined.py
```

---

### `scan_matcher_3d_search.py`
Búsqueda real en **3 dimensiones: X, Y y yaw**.

Como no se puede visualizar un cubo directamente, se muestran 3 proyecciones (vistas del cubo desde cada lado):
- Vista X vs Y (máximo sobre todos los yaw)
- Vista X vs yaw (máximo sobre todos los Y)
- Vista Y vs yaw (máximo sobre todos los X)

Si el ambiente tiene simetría (pasillo), aparecen múltiples picos.

```bash
python3 scan_matcher_3d_search.py
```

---

### `submap_building.py`
Construcción incremental de un **submap** con 90 nodos.

4 snapshots del mismo submap en distintos momentos (10, 30, 60, 90 nodos). Muestra cómo las celdas pasan de desconocido (gris) a libre (blanco) u ocupado (negro) mediante log-odds.

Panel explicativo con la fórmula de actualización y las curvas de convergencia de probabilidad para celdas con hits y misses.

```bash
python3 submap_building.py
```

---

### `lc_01_drift.py`
**Paso 1 del loop closure**: acumulación de drift en la odometría.

Compara 3 niveles de error (buena, normal, mala odometría) mostrando:
- Trayectorias en el mapa con drift visible
- Error de posición vs número de nodo
- Error X vs Y por separado (los giros mezclan los errores)
- Error angular (yaw) — el más dañino

```bash
python3 lc_01_drift.py
```

---

### `lc_02_node_vs_submap.py`
**Paso 2 del loop closure**: comparación de un nodo contra un submap cerrado.

El robot volvió a una zona ya mapeada. La odometría tiene drift acumulado. El matcher busca en una ventana grande (±50cm, ±20°) — mucho mayor que el scan matcher local — y encuentra la pose real con alta confianza.

Muestra: submap cerrado, nodo con drift, heatmap de búsqueda, resultado corregido.

```bash
python3 lc_02_node_vs_submap.py
```

---

### `loop_closure_demo.py`
**Demostración completa** del loop closure en un circuito cerrado.

El robot recorre un circuito, acumula drift, y al cerrarlo se detectan constraints contra los submaps anteriores. Muestra:
- Trayectoria con drift vs real
- Submaps cerrados y scores de cada constraint
- Barras de score con umbral `min_score`
- Trayectoria corregida tras la optimización del pose graph

```bash
python3 loop_closure_demo.py
```

---

## Parámetros de Cartographer que se exploran

| Parámetro | Script |
|-----------|--------|
| `motion_filter.max_distance_meters` | `cartographer_params_viz.py` |
| `motion_filter.max_angle_radians` | `cartographer_params_viz.py` |
| `real_time_correlative_scan_matcher.linear_search_window` | `scan_matcher_*.py` |
| `real_time_correlative_scan_matcher.angular_search_window` | `scan_matcher_*.py` |
| `submaps.resolution` | `cartographer_params_viz.py`, `submap_building.py` |
| `submaps.num_range_data` | `submap_building.py` |
| `probability_grid_range_data_inserter.hit_probability` | `submap_building.py` |
| `probability_grid_range_data_inserter.miss_probability` | `submap_building.py` |
| `constraint_builder.min_score` | `lc_02_node_vs_submap.py`, `loop_closure_demo.py` |
| `optimize_every_n_nodes` | `loop_closure_demo.py` |
