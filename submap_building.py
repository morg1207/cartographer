#!/usr/bin/env python3
"""
Construcción de un Submap — Paso a Paso

¿Qué muestra este script?
  Un submap es una grilla de probabilidades que se construye
  acumulando nodos (scans corregidos por el scan matcher).

  Cada rayo del LiDAR actualiza la grilla:
    - Rayo libre (no impacta nada): celdas a lo largo del rayo → bajan probabilidad
    - Impacto (golpea obstáculo):   celda final               → sube probabilidad

  Parámetros clave:
    hit_probability  = 0.55  → cada impacto sube la celda un poco
    miss_probability = 0.49  → cada paso libre baja la celda un poco
    num_range_data   = 90    → el submap se cierra después de 90 nodos

  Se muestran 4 snapshots: submap con 10, 30, 60 y 90 nodos.

Ejecutar:
  python3 submap_building.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

# ─────────────────────────────────────────
# PARÁMETROS (igual que cartographer.lua)
# ─────────────────────────────────────────
HIT_PROBABILITY  = 0.55   # prob. que sube la celda al recibir un impacto
MISS_PROBABILITY = 0.49   # prob. que baja la celda al pasar un rayo libre
NUM_RANGE_DATA   = 90     # nodos hasta cerrar el submap
RESOLUTION       = 0.05   # m/celda

# Función de odds (Cartographer usa log-odds internamente)
def prob_to_odds(p):
    return p / (1.0 - p)

def odds_to_prob(o):
    return o / (1.0 + o)

# Log-odds para actualización
LOG_HIT  = np.log(prob_to_odds(HIT_PROBABILITY))
LOG_MISS = np.log(prob_to_odds(MISS_PROBABILITY))

# ─────────────────────────────────────────
# MAPA DE REFERENCIA (verdad del mundo)
# ─────────────────────────────────────────
MAP_W, MAP_H = 5.0, 4.0
NX = int(MAP_W / RESOLUTION)
NY = int(MAP_H / RESOLUTION)

def create_world():
    """Mundo real con paredes — el robot no lo conoce, solo lo sensa."""
    world = np.zeros((NY, NX))
    def fill_wall(x0, y0, x1, y1):
        steps = int(np.hypot(x1-x0, y1-y0) / (RESOLUTION/2))
        for i in range(steps+1):
            t = i / max(steps, 1)
            gx = int((x0 + t*(x1-x0)) / RESOLUTION)
            gy = int((y0 + t*(y1-y0)) / RESOLUTION)
            for dx in [-1,0,1]:
                for dy in [-1,0,1]:
                    nx_, ny_ = gx+dx, gy+dy
                    if 0 <= nx_ < NX and 0 <= ny_ < NY:
                        world[ny_, nx_] = 1.0
    fill_wall(0.1, 0.1, 4.9, 0.1)
    fill_wall(0.1, 3.9, 4.9, 3.9)
    fill_wall(0.1, 0.1, 0.1, 3.9)
    fill_wall(4.9, 0.1, 4.9, 3.9)
    fill_wall(2.5, 0.5, 2.5, 2.5)
    fill_wall(1.5, 2.5, 3.5, 2.5)
    return world

# ─────────────────────────────────────────
# LIDAR
# ─────────────────────────────────────────
def simulate_lidar(world, rx, ry, ryaw, n_rays=90, max_range=4.0):
    """Retorna lista de (end_x, end_y, hit) por rayo."""
    angles = np.linspace(0, 2*np.pi, n_rays, endpoint=False)
    rays = []
    for a in angles:
        world_a = ryaw + a
        dx, dy = np.cos(world_a), np.sin(world_a)
        hit = False
        ex, ey = rx + max_range*dx, ry + max_range*dy
        for dist in np.arange(0.1, max_range, RESOLUTION/2):
            wx = rx + dist*dx
            wy = ry + dist*dy
            gx, gy = int(wx/RESOLUTION), int(wy/RESOLUTION)
            if not (0 <= gx < NX and 0 <= gy < NY):
                ex, ey = wx, wy
                break
            if world[gy, gx] > 0.5:
                ex, ey = wx, wy
                hit = True
                break
        rays.append((ex, ey, hit))
    return rays

# ─────────────────────────────────────────
# ACTUALIZAR SUBMAP (log-odds)
# ─────────────────────────────────────────
def update_submap(log_odds, rx, ry, rays):
    """
    Actualiza la grilla con un nuevo scan.
    - Celdas a lo largo del rayo: log_odds += LOG_MISS
    - Celda de impacto:           log_odds += LOG_HIT
    """
    for ex, ey, hit in rays:
        # Bresenham simplificado: muestrear a lo largo del rayo
        dist = np.hypot(ex-rx, ey-ry)
        if dist < 0.01:
            continue
        dx = (ex-rx)/dist
        dy = (ey-ry)/dist
        for d in np.arange(0.1, dist - RESOLUTION, RESOLUTION):
            fx = rx + d*dx
            fy = ry + d*dy
            gx, gy = int(fx/RESOLUTION), int(fy/RESOLUTION)
            if 0 <= gx < NX and 0 <= gy < NY:
                log_odds[gy, gx] += LOG_MISS
        # Celda de impacto
        if hit:
            gx, gy = int(ex/RESOLUTION), int(ey/RESOLUTION)
            if 0 <= gx < NX and 0 <= gy < NY:
                log_odds[gy, gx] += LOG_HIT

    # Clampear log-odds para evitar saturación (igual que Cartographer)
    np.clip(log_odds, -10, 10, out=log_odds)

# ─────────────────────────────────────────
# TRAYECTORIA DEL ROBOT
# ─────────────────────────────────────────
def generate_trajectory(n_nodes):
    """Genera n_nodes poses a lo largo de una trayectoria rectangular."""
    # Ruta: recorre el interior del mapa en U
    waypoints = [
        (0.5, 0.8, 0.0),
        (2.0, 0.8, 0.0),
        (2.0, 1.8, np.pi/2),
        (2.0, 3.5, np.pi/2),
        (0.8, 3.5, np.pi),
    ]
    # Interpolar n_nodes puntos sobre la ruta
    poses = []
    total_segs = len(waypoints) - 1
    nodes_per_seg = max(1, n_nodes // total_segs)

    for i in range(total_segs):
        x0, y0, yaw0 = waypoints[i]
        x1, y1, yaw1 = waypoints[i+1]
        for j in range(nodes_per_seg):
            t = j / nodes_per_seg
            x   = x0 + t*(x1-x0)
            y   = y0 + t*(y1-y0)
            yaw = yaw0 + t*(yaw1-yaw0)
            poses.append((x, y, yaw))
            if len(poses) >= n_nodes:
                return poses
    return poses

# ─────────────────────────────────────────
# DIBUJAR UN SNAPSHOT DEL SUBMAP
# ─────────────────────────────────────────
def draw_submap_snapshot(ax, log_odds, world, poses_so_far, n_nodes, snapshot_n):
    """Dibuja el estado actual del submap con las poses del robot."""

    # Convertir log-odds a probabilidad
    prob = odds_to_prob(np.exp(log_odds))

    extent = [0, MAP_W, 0, MAP_H]

    # Fondo gris (desconocido = 0.5)
    ax.set_facecolor('#808080')

    # Submap: libre=blanco, ocupado=negro, desconocido=gris
    # Crear imagen RGB
    img = np.zeros((NY, NX, 3))
    for iy in range(NY):
        for ix in range(NX):
            p = prob[iy, ix]
            if abs(log_odds[iy, ix]) < 0.01:   # no actualizado → gris
                img[iy, ix] = [0.5, 0.5, 0.5]
            elif p < 0.4:                        # libre → blanco
                v = 1.0 - p
                img[iy, ix] = [v, v, v]
            elif p > 0.6:                        # ocupado → negro→rojo
                v = 1.0 - p
                img[iy, ix] = [v*0.3, v*0.3, v*0.3]
            else:                                # incierto → gris
                img[iy, ix] = [0.5, 0.5, 0.5]

    ax.imshow(img, origin='lower', extent=extent, aspect='auto')

    # Trayectoria recorrida
    if poses_so_far:
        xs = [p[0] for p in poses_so_far]
        ys = [p[1] for p in poses_so_far]
        ax.plot(xs, ys, '-', color='#3498db', lw=1.5, alpha=0.7, zorder=4)
        ax.scatter(xs, ys, s=12, color='#3498db', zorder=5, alpha=0.8)

    # Robot actual
    if poses_so_far:
        rx, ry, ryaw = poses_so_far[-1]
        size = 0.15
        verts_l = np.array([[size,0],[-size*0.6,size*0.5],[-size*0.6,-size*0.5]])
        R = np.array([[np.cos(ryaw),-np.sin(ryaw)],[np.sin(ryaw),np.cos(ryaw)]])
        verts = (R @ verts_l.T).T + np.array([rx, ry])
        ax.add_patch(plt.Polygon(verts, facecolor='#e74c3c',
                                  edgecolor='black', lw=1.5, zorder=8))

    # Estadísticas de la grilla
    n_updated = np.sum(np.abs(log_odds) > 0.01)
    n_free    = np.sum(prob < 0.4)
    n_occ     = np.sum(prob > 0.6)
    pct = int(snapshot_n / NUM_RANGE_DATA * 100)

    ax.set_title(
        f"{snapshot_n}/{NUM_RANGE_DATA} nodos  ({pct}%)\n"
        f"Libres: {n_free}   Ocupadas: {n_occ}   Desc.: {NX*NY - n_updated}",
        fontsize=9, pad=6
    )
    ax.set_xlim(0, MAP_W); ax.set_ylim(0, MAP_H)
    ax.set_xlabel("X (m)", fontsize=8); ax.set_ylabel("Y (m)", fontsize=8)
    ax.grid(False)

# ─────────────────────────────────────────
# PANEL: cómo se actualiza una celda
# ─────────────────────────────────────────
def draw_cell_update_panel(ax):
    ax.set_xlim(0, 10); ax.set_ylim(0, 10)
    ax.axis('off')

    ax.text(5, 9.6, "¿Cómo se actualiza cada celda?",
            ha='center', fontsize=11, fontweight='bold')

    # Diagrama de un rayo
    ax.annotate("", xy=(8.5, 6.5), xytext=(1.5, 6.5),
                arrowprops=dict(arrowstyle="-|>", color='#e74c3c',
                                lw=2, mutation_scale=18))
    ax.text(5, 7.0, "rayo del LiDAR", ha='center', fontsize=9, color='#e74c3c')

    # Celdas a lo largo del rayo (miss)
    for x in [2.0, 3.0, 4.0, 5.0, 6.0, 7.0]:
        ax.add_patch(mpatches.Rectangle(
            (x-0.4, 6.0), 0.8, 0.8,
            facecolor='#ecf0f1', edgecolor='#bdc3c7', lw=1))
        ax.text(x, 5.6, f"miss\n{MISS_PROBABILITY}", ha='center',
                fontsize=7, color='#7f8c8d')

    # Celda de impacto (hit)
    ax.add_patch(mpatches.Rectangle(
        (8.1, 6.0), 0.8, 0.8,
        facecolor='#2c3e50', edgecolor='black', lw=1.5))
    ax.text(8.5, 5.6, f"hit\n{HIT_PROBABILITY}", ha='center',
            fontsize=7, color='#e74c3c', fontweight='bold')

    # Explicación log-odds
    ax.text(0.3, 4.8,
        "Cartographer usa log-odds para actualizar cada celda:",
        fontsize=9)
    ax.text(0.3, 4.1,
        f"  celda libre:   log_odds += log({MISS_PROBABILITY}/(1-{MISS_PROBABILITY})) "
        f"= {LOG_MISS:.4f}  → probabilidad baja",
        fontsize=8.5, color='#27ae60')
    ax.text(0.3, 3.4,
        f"  celda impacto: log_odds += log({HIT_PROBABILITY}/(1-{HIT_PROBABILITY}))  "
        f"= {LOG_HIT:.4f}  → probabilidad sube",
        fontsize=8.5, color='#e74c3c')

    ax.text(0.3, 2.5,
        "Con cada nodo nuevo la certeza aumenta gradualmente:",
        fontsize=9)

    # Evolución de probabilidad de una celda ocupada
    log_o = 0.0
    xs_evo, ys_evo = [], []
    for i in range(30):
        log_o += LOG_HIT
        np.clip(log_o, -10, 10)
        xs_evo.append(i)
        ys_evo.append(odds_to_prob(np.exp(log_o)))

    ax2 = ax.inset_axes([0.03, 0.02, 0.45, 0.22])
    ax2.plot(xs_evo, ys_evo, color='#e74c3c', lw=2)
    ax2.axhline(0.5, color='gray', lw=0.8, ls='--')
    ax2.set_xlabel("# impactos recibidos", fontsize=7)
    ax2.set_ylabel("probabilidad", fontsize=7)
    ax2.set_title("Celda ocupada: prob. vs impactos", fontsize=7)
    ax2.set_ylim(0, 1); ax2.grid(True, alpha=0.3)
    ax2.tick_params(labelsize=6)

    log_o2 = 0.0
    xs_m, ys_m = [], []
    for i in range(30):
        log_o2 += LOG_MISS
        np.clip(log_o2, -10, 10)
        xs_m.append(i)
        ys_m.append(odds_to_prob(np.exp(log_o2)))

    ax3 = ax.inset_axes([0.53, 0.02, 0.45, 0.22])
    ax3.plot(xs_m, ys_m, color='#27ae60', lw=2)
    ax3.axhline(0.5, color='gray', lw=0.8, ls='--')
    ax3.set_xlabel("# veces libre", fontsize=7)
    ax3.set_ylabel("probabilidad", fontsize=7)
    ax3.set_title("Celda libre: prob. vs pasos libres", fontsize=7)
    ax3.set_ylim(0, 1); ax3.grid(True, alpha=0.3)
    ax3.tick_params(labelsize=6)

# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
def main():
    world = create_world()

    snapshots = [10, 30, 60, 90]

    fig = plt.figure(figsize=(20, 14))
    fig.suptitle(
        f"Construcción del Submap — {NUM_RANGE_DATA} nodos  |  "
        f"hit_prob={HIT_PROBABILITY}  miss_prob={MISS_PROBABILITY}  "
        f"resolution={RESOLUTION}m",
        fontsize=13, fontweight='bold', y=0.98
    )
    # Fila 0: 4 snapshots del submap
    # Fila 1: panel explicativo (celda update) ocupando toda la fila
    gs = GridSpec(2, 4, figure=fig,
                  top=0.93, bottom=0.08,
                  hspace=0.55, wspace=0.30)

    # Construir el submap incrementalmente
    log_odds = np.zeros((NY, NX))
    all_poses = generate_trajectory(NUM_RANGE_DATA)
    snap_idx = 0

    for node_i, (rx, ry, ryaw) in enumerate(all_poses):
        rays = simulate_lidar(world, rx, ry, ryaw, n_rays=90)
        update_submap(log_odds, rx, ry, rays)

        if (node_i + 1) in snapshots:
            ax = fig.add_subplot(gs[0, snap_idx])
            draw_submap_snapshot(
                ax, log_odds.copy(), world,
                all_poses[:node_i+1], node_i+1, node_i+1
            )
            snap_idx += 1

    # Leyenda de los snapshots (debajo de la fila 0)
    legend_elements = [
        mpatches.Patch(facecolor='white',   edgecolor='gray',  label='Libre  (prob < 0.4)'),
        mpatches.Patch(facecolor='#2c3e50', edgecolor='gray',  label='Ocupado  (prob > 0.6)'),
        mpatches.Patch(facecolor='#808080', edgecolor='gray',  label='Desconocido'),
        plt.Line2D([0],[0], color='#3498db', lw=2,             label='Trayectoria + nodos'),
        mpatches.Patch(facecolor='#e74c3c', edgecolor='black', label='Robot actual'),
    ]
    fig.legend(handles=legend_elements, loc='upper center',
               ncol=5, fontsize=9,
               bbox_to_anchor=(0.5, 0.535),
               framealpha=0.9, edgecolor='#bdc3c7')

    # Panel explicativo ocupa toda la fila inferior
    ax_exp = fig.add_subplot(gs[1, :])
    draw_cell_update_panel(ax_exp)

    plt.savefig("/tmp/submap_building.png", dpi=120, bbox_inches='tight')
    print("Imagen guardada en: /tmp/submap_building.png")
    plt.show()

if __name__ == "__main__":
    main()
