#!/usr/bin/env python3
"""
Visualizador interactivo de parámetros de Cartographer

Muestra en tiempo real cómo 6 parámetros interactúan entre sí:
  1. motion_filter.max_distance_meters
  2. motion_filter.max_angle_radians
  3. real_time_correlative_scan_matcher.linear_search_window
  4. real_time_correlative_scan_matcher.angular_search_window
  5. submaps.resolution
  6. submaps.num_range_data

Ejecutar:
  python3 cartographer_params_viz.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.widgets import Slider
from matplotlib.gridspec import GridSpec

# ─────────────────────────────────────────
# VALORES INICIALES (los de tu cartographer.lua)
# ─────────────────────────────────────────
INIT = {
    'max_dist':     0.1,    # m
    'max_angle':    5.7,    # grados
    'lin_window':   0.12,   # m
    'ang_window':   10.0,   # grados
    'resolution':   0.05,   # m
    'num_range':    90,     # scans por submap
}

# ─────────────────────────────────────────
# CÁLCULOS
# ─────────────────────────────────────────
def compute_stats(p):
    """Calcula todas las métricas derivadas de los 6 parámetros."""
    # Candidatos del scan matcher
    lin_steps = int(2 * p['lin_window'] / p['resolution']) + 1
    ang_steps = int(2 * np.deg2rad(p['ang_window']) / np.deg2rad(0.5)) + 1
    candidates = lin_steps * lin_steps * ang_steps

    # Nodos por metro (distancia)
    nodes_per_meter = 1.0 / p['max_dist']

    # Nodos por rotación completa (360°)
    nodes_per_rotation = 360.0 / p['max_angle']

    # Cobertura de un submap
    submap_length = p['num_range'] * p['max_dist']  # metros de trayectoria

    # Relación ventana / motion filter (factor de seguridad)
    safety_lin = p['lin_window'] / p['max_dist']
    safety_ang = p['ang_window'] / p['max_angle']

    # CPU relativo (normalizado respecto a valores base)
    base_candidates = 9 * 9 * 41  # con valores típicos
    cpu_relative = candidates / base_candidates

    return {
        'lin_steps':        lin_steps,
        'ang_steps':        ang_steps,
        'candidates':       candidates,
        'nodes_per_meter':  nodes_per_meter,
        'nodes_per_rot':    nodes_per_rotation,
        'submap_length':    submap_length,
        'safety_lin':       safety_lin,
        'safety_ang':       safety_ang,
        'cpu_relative':     cpu_relative,
    }

def cpu_bar_color(cpu):
    if cpu < 1.5:   return '#2ecc71'   # verde
    if cpu < 3.0:   return '#f39c12'   # naranja
    return '#e74c3c'                    # rojo

def safety_color(factor):
    if factor >= 5:  return '#2ecc71'
    if factor >= 2:  return '#f39c12'
    return '#e74c3c'

# ─────────────────────────────────────────
# MAPA PARA VISUALIZAR NODOS Y VENTANA
# ─────────────────────────────────────────
MAP_W, MAP_H = 6.0, 4.0

def draw_map_panel(ax, p, stats):
    ax.clear()

    # Fondo
    ax.set_facecolor('#f8f9fa')
    ax.set_xlim(0, MAP_W)
    ax.set_ylim(0, MAP_H)

    # Paredes
    for x0,y0,x1,y1 in [(0.1,0.1,5.9,0.1),(0.1,3.9,5.9,3.9),
                          (0.1,0.1,0.1,3.9),(5.9,0.1,5.9,3.9),
                          (2.5,0.1,2.5,2.0),(3.5,2.0,3.5,3.9)]:
        ax.plot([x0,x1],[y0,y1], 'k-', lw=2)

    # Trayectoria del robot (ruta de ejemplo)
    traj_x = np.array([0.5, 1.0, 1.5, 2.0, 2.0, 2.0, 1.5, 1.0, 0.5, 0.5])
    traj_y = np.array([0.5, 0.5, 0.5, 0.5, 1.0, 1.5, 1.5, 1.5, 1.5, 0.5])
    ax.plot(traj_x, traj_y, '--', color='#bdc3c7', lw=1.5, zorder=1)

    # Nodos cada max_dist metros — el residuo de distancia se lleva entre segmentos
    node_positions = [(traj_x[0], traj_y[0])]
    dist_since_last_node = 0.0   # distancia acumulada desde el último nodo

    for i in range(1, len(traj_x)):
        seg_len = np.hypot(traj_x[i]-traj_x[i-1], traj_y[i]-traj_y[i-1])
        if seg_len == 0:
            continue
        dist_along_seg = 0.0
        # ¿cuánto falta para el próximo nodo al entrar en este segmento?
        dist_to_next = p['max_dist'] - dist_since_last_node
        while dist_to_next <= seg_len - dist_along_seg:
            dist_along_seg += dist_to_next
            t = dist_along_seg / seg_len
            nx_ = traj_x[i-1] + t*(traj_x[i]-traj_x[i-1])
            ny_ = traj_y[i-1] + t*(traj_y[i]-traj_y[i-1])
            node_positions.append((nx_, ny_))
            dist_since_last_node = 0.0
            dist_to_next = p['max_dist']
        # residuo que queda al salir del segmento
        dist_since_last_node += seg_len - dist_along_seg

    # Dibujar ventana de búsqueda en algunos nodos (no todos para no saturar)
    show_every = max(1, len(node_positions)//5)
    for i, (nx_, ny_) in enumerate(node_positions):
        if i % show_every == 0:
            rect = mpatches.FancyBboxPatch(
                (nx_ - p['lin_window'], ny_ - p['lin_window']),
                2*p['lin_window'], 2*p['lin_window'],
                boxstyle="square,pad=0",
                linewidth=1, edgecolor='#e67e22', facecolor='#ffeaa7', alpha=0.3,
                zorder=2
            )
            ax.add_patch(rect)

    # Dibujar nodos
    if node_positions:
        nx_arr = [n[0] for n in node_positions]
        ny_arr = [n[1] for n in node_positions]
        ax.scatter(nx_arr, ny_arr, s=30, color='#3498db',
                   edgecolors='#2980b9', linewidths=0.8, zorder=5,
                   label=f'Nodos ({len(node_positions)} en esta trayectoria)')

    # Robot actual (último nodo)
    if node_positions:
        rx, ry = node_positions[-1]
        ax.plot(rx, ry, 's', color='#e74c3c', markersize=12,
                markeredgecolor='black', zorder=6, label='Robot')

    ax.set_title("Trayectoria — nodos (azul) y ventanas de búsqueda (naranja)",
                 fontsize=9)
    ax.set_xlabel("X (m)", fontsize=8)
    ax.set_ylabel("Y (m)", fontsize=8)
    ax.legend(fontsize=7, loc='upper right')
    ax.grid(True, alpha=0.3)

# ─────────────────────────────────────────
# PANEL DE MÉTRICAS
# ─────────────────────────────────────────
def draw_metrics_panel(ax, p, stats):
    ax.clear()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # Título
    ax.text(5, 9.6, "Métricas derivadas", ha='center', fontsize=11,
            fontweight='bold')

    rows = [
        # (label, valor, unidad, color_func, valor_para_color)
        ("Candidatos scan matcher",
         f"{stats['candidates']:,}",
         f"= {stats['lin_steps']}×{stats['lin_steps']}×{stats['ang_steps']}",
         cpu_bar_color, stats['cpu_relative']),

        ("CPU relativo",
         f"{stats['cpu_relative']:.1f}×",
         "respecto a valores base",
         cpu_bar_color, stats['cpu_relative']),

        ("Nodos por metro",
         f"{stats['nodes_per_meter']:.1f}",
         "nodos/m",
         lambda x: '#3498db', 0),

        ("Nodos por rotación 360°",
         f"{stats['nodes_per_rot']:.0f}",
         "nodos",
         lambda x: '#3498db', 0),

        ("Submap cubre",
         f"{stats['submap_length']:.1f} m",
         f"de trayectoria ({p['num_range']:.0f} scans)",
         lambda x: '#3498db', 0),

        ("Factor seguridad lineal",
         f"{stats['safety_lin']:.1f}×",
         f"(window/max_dist)",
         safety_color, stats['safety_lin']),

        ("Factor seguridad angular",
         f"{stats['safety_ang']:.1f}×",
         f"(ang_window/max_angle)",
         safety_color, stats['safety_ang']),
    ]

    y_start = 8.8
    dy = 1.15
    for i, (label, val, unit, color_fn, cv) in enumerate(rows):
        y = y_start - i * dy
        color = color_fn(cv)

        # Fondo de la fila
        bg = mpatches.FancyBboxPatch((0.1, y-0.35), 9.8, 0.85,
            boxstyle="round,pad=0.05",
            facecolor=color, alpha=0.15, zorder=1)
        ax.add_patch(bg)

        ax.text(0.3, y+0.15, label, fontsize=9, va='center', color='#2c3e50')
        ax.text(6.5, y+0.15, val,   fontsize=10, va='center',
                fontweight='bold', color=color, ha='left')
        ax.text(8.2, y+0.15, unit,  fontsize=7,  va='center',
                color='#7f8c8d', ha='left')

    # Leyenda de colores
    ax.text(0.3, 0.4, "● Verde = OK    ● Naranja = atención    ● Rojo = problema",
            fontsize=8, color='#7f8c8d')

# ─────────────────────────────────────────
# PANEL RESUMEN DE PARÁMETROS
# ─────────────────────────────────────────
def draw_summary_panel(ax, p, stats):
    ax.clear()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')

    ax.text(5, 9.6, "Relación entre parámetros", ha='center',
            fontsize=11, fontweight='bold')

    # Diagrama de flujo simplificado
    lines = [
        (9.0, "MOTION FILTER  →  ¿cuándo crear un nodo?", '#8e44ad'),
        (8.2, f"  max_distance = {p['max_dist']:.3f} m  |  "
              f"max_angle = {p['max_angle']:.1f}°  |  max_time = 5s", '#8e44ad'),
        (7.2, "              ↓", '#7f8c8d'),
        (6.6, "SCAN MATCHER  →  ¿dónde está exactamente el robot?", '#2980b9'),
        (5.8, f"  linear_window  = {p['lin_window']:.3f} m  "
              f"({stats['lin_steps']} pasos de {p['resolution']:.3f}m)", '#2980b9'),
        (5.2, f"  angular_window = {p['ang_window']:.1f}°  "
              f"({stats['ang_steps']} pasos de 0.5°)", '#2980b9'),
        (4.2, "              ↓", '#7f8c8d'),
        (3.6, "SUBMAP  →  acumula nodos hasta cerrarse", '#27ae60'),
        (2.8, f"  resolution     = {p['resolution']:.3f} m/celda", '#27ae60'),
        (2.2, f"  num_range_data = {p['num_range']:.0f} scans  "
              f"→ cubre ~{stats['submap_length']:.1f} m", '#27ae60'),
        (1.2, "              ↓", '#7f8c8d'),
        (0.6, "LOOP CLOSURE  →  compara submapas cerrados", '#c0392b'),
    ]

    for y, text, color in lines:
        ax.text(0.3, y, text, fontsize=9, color=color, va='center')

# ─────────────────────────────────────────
# FIGURA PRINCIPAL
# ─────────────────────────────────────────
def main():
    fig = plt.figure(figsize=(18, 12))
    fig.suptitle("Parámetros de Cartographer — Visualización Interactiva",
                 fontsize=14, fontweight='bold')

    gs = GridSpec(2, 3, figure=fig,
                  top=0.90, bottom=0.28,
                  hspace=0.4, wspace=0.3)

    ax_map     = fig.add_subplot(gs[0, :2])
    ax_metrics = fig.add_subplot(gs[0, 2])
    ax_summary = fig.add_subplot(gs[1, :])

    # ── Sliders ──────────────────────────
    slider_specs = [
        # (label,           left,  bottom, valmin, valmax, valinit, fmt)
        ("max_distance (m)",  0.08,  0.18,  0.02, 0.50, INIT['max_dist'],   "%.3f"),
        ("max_angle (°)",     0.08,  0.13,  1.0,  20.0, INIT['max_angle'],  "%.1f"),
        ("linear_window (m)", 0.57,  0.18,  0.02, 0.50, INIT['lin_window'], "%.3f"),
        ("angular_window (°)",0.57,  0.13,  2.0,  45.0, INIT['ang_window'], "%.1f"),
        ("resolution (m)",    0.08,  0.08,  0.025,0.10, INIT['resolution'], "%.3f"),
        ("num_range_data",    0.57,  0.08,  20,   200,  INIT['num_range'],  "%.0f"),
    ]

    sliders = []
    for label, left, bottom, vmin, vmax, vinit, fmt in slider_specs:
        ax_sl = fig.add_axes([left, bottom, 0.35, 0.025])
        sl = Slider(ax_sl, label, vmin, vmax, valinit=vinit,
                    color='#3498db', track_color='#ecf0f1')
        sl.valtext.set_text(fmt % vinit)
        sliders.append((sl, fmt))

    def get_params():
        return {
            'max_dist':   sliders[0][0].val,
            'max_angle':  sliders[1][0].val,
            'lin_window': sliders[2][0].val,
            'ang_window': sliders[3][0].val,
            'resolution': sliders[4][0].val,
            'num_range':  sliders[5][0].val,
        }

    def update(_):
        p = get_params()
        # Actualizar texto de sliders
        for sl, fmt in sliders:
            sl.valtext.set_text(fmt % sl.val)
        stats = compute_stats(p)
        draw_map_panel(ax_map, p, stats)
        draw_metrics_panel(ax_metrics, p, stats)
        draw_summary_panel(ax_summary, p, stats)
        fig.canvas.draw_idle()

    for sl, _ in sliders:
        sl.on_changed(update)

    # Dibujo inicial
    p0 = get_params()
    s0 = compute_stats(p0)
    draw_map_panel(ax_map, p0, s0)
    draw_metrics_panel(ax_metrics, p0, s0)
    draw_summary_panel(ax_summary, p0, s0)

    # Etiquetas de grupos de sliders
    fig.text(0.27, 0.225, "── MOTION FILTER ──",
             ha='center', fontsize=9, color='#8e44ad', fontweight='bold')
    fig.text(0.76, 0.225, "── SCAN MATCHER ──",
             ha='center', fontsize=9, color='#2980b9', fontweight='bold')
    fig.text(0.27, 0.060, "── SUBMAP ──",
             ha='center', fontsize=9, color='#27ae60', fontweight='bold')
    fig.text(0.76, 0.060, "── SUBMAP ──",
             ha='center', fontsize=9, color='#27ae60', fontweight='bold')

    plt.show()

if __name__ == "__main__":
    main()
