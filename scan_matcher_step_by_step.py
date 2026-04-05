#!/usr/bin/env python3
"""
Scan Matcher — Paso a Paso

Escenario:
  T0: Robot en (2, 2) mirando a 0°. Se captura un scan y se construye el submap.
  T1: Robot gira. Pose REAL = 25°. Odometría dice 30° (error de 5°).
      Llega un nuevo scan. El matcher prueba 3 candidatos: 20°, 25°, 30°.
      Cada punto del nuevo scan se proyecta sobre el submap → verde=hit, rojo=miss.

Ejecutar:
  python3 scan_matcher_step_by_step.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

# ─────────────────────────────────────────
# MAPA SIMPLE
# ─────────────────────────────────────────
RESOLUTION = 0.05   # m/celda
MAP_W = 5.0         # metros
MAP_H = 4.0         # metros
NX = int(MAP_W / RESOLUTION)
NY = int(MAP_H / RESOLUTION)

def create_map():
    grid = np.zeros((NY, NX))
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
                        grid[ny_, nx_] = 1.0
    # Paredes
    fill_wall(0.1, 0.1, 4.9, 0.1)
    fill_wall(0.1, 3.9, 4.9, 3.9)
    fill_wall(0.1, 0.1, 0.1, 3.9)
    fill_wall(4.9, 0.1, 4.9, 3.9)
    # Objeto interior
    fill_wall(3.0, 1.5, 3.0, 2.8)
    fill_wall(3.0, 2.8, 4.2, 2.8)
    return grid

# ─────────────────────────────────────────
# LIDAR SIMULADO
# ─────────────────────────────────────────
def simulate_lidar(grid, rx, ry, ryaw, n_rays=36, max_range=3.5):
    """Lanza n_rays rayos desde (rx,ry,ryaw). Retorna puntos de impacto."""
    angles = np.linspace(0, 2*np.pi, n_rays, endpoint=False)
    hits = []
    for a in angles:
        world_a = ryaw + a
        dx = np.cos(world_a)
        dy = np.sin(world_a)
        for dist in np.arange(0.1, max_range, RESOLUTION/2):
            wx = rx + dist*dx
            wy = ry + dist*dy
            gx = int(wx/RESOLUTION)
            gy = int(wy/RESOLUTION)
            if not (0 <= gx < NX and 0 <= gy < NY):
                break
            if grid[gy, gx] > 0.5:
                hits.append((wx, wy))
                break
    return np.array(hits)

# ─────────────────────────────────────────
# PROYECTAR SCAN Y CALCULAR SCORE
# ─────────────────────────────────────────
def project_and_score(grid, scan_world, capture_x, capture_y, capture_yaw,
                      candidate_x, candidate_y, candidate_yaw):
    """
    El scan fue capturado en (capture_x, capture_y, capture_yaw).
    Lo proyectamos asumiendo que el robot está en candidate_pose.
    Retorna: puntos proyectados, lista de hits (bool), score.
    """
    if len(scan_world) == 0:
        return np.array([]), [], 0.0

    # 1. Pasar puntos a frame del robot (referenciados al momento de captura)
    cos_c = np.cos(-capture_yaw)
    sin_c = np.sin(-capture_yaw)
    rel = scan_world - np.array([capture_x, capture_y])
    local_x = cos_c * rel[:,0] - sin_c * rel[:,1]
    local_y = sin_c * rel[:,0] + cos_c * rel[:,1]

    # 2. Proyectar desde candidate_pose al mundo
    cos_p = np.cos(candidate_yaw)
    sin_p = np.sin(candidate_yaw)
    proj_x = candidate_x + cos_p * local_x - sin_p * local_y
    proj_y = candidate_y + sin_p * local_x + cos_p * local_y
    projected = np.column_stack([proj_x, proj_y])

    # 3. Verificar cada punto contra el submap
    hit_flags = []
    for px, py in projected:
        gx = int(px / RESOLUTION)
        gy = int(py / RESOLUTION)
        if 0 <= gx < NX and 0 <= gy < NY and grid[gy, gx] > 0.5:
            hit_flags.append(True)
        else:
            hit_flags.append(False)

    score = sum(hit_flags) / len(hit_flags)
    return projected, hit_flags, score

# ─────────────────────────────────────────
# DIBUJAR ROBOT (TRIÁNGULO)
# ─────────────────────────────────────────
def draw_robot(ax, x, y, yaw, color, size=0.16, alpha=1.0, zorder=10):
    verts_local = np.array([
        [ size,        0.0        ],
        [-size*0.6,    size*0.5   ],
        [-size*0.6,   -size*0.5   ],
    ])
    R = np.array([[np.cos(yaw), -np.sin(yaw)],
                  [np.sin(yaw),  np.cos(yaw)]])
    verts = (R @ verts_local.T).T + np.array([x, y])
    tri = plt.Polygon(verts, closed=True, facecolor=color,
                      edgecolor='black', lw=1.5, alpha=alpha, zorder=zorder)
    ax.add_patch(tri)
    # Línea de dirección
    ax.plot([x, x + size*1.5*np.cos(yaw)],
            [y, y + size*1.5*np.sin(yaw)],
            color='black', lw=1.8, alpha=alpha, zorder=zorder+1)

# ─────────────────────────────────────────
# PANEL AUXILIAR: dibujar candidato
# ─────────────────────────────────────────
def draw_candidate_panel(ax, grid, scan_world,
                         capture_pose, candidate_pose,
                         true_pose, title, highlight=False):
    cx, cy, cyaw = candidate_pose
    tx, ty, tyaw = true_pose
    cap_x, cap_y, cap_yaw = capture_pose

    projected, hits, score = project_and_score(
        grid, scan_world, cap_x, cap_y, cap_yaw, cx, cy, cyaw
    )

    extent = [0, MAP_W, 0, MAP_H]
    ax.imshow(grid, origin='lower', extent=extent,
              cmap='Greys', vmin=0, vmax=1, alpha=0.85)

    # Rayos desde el robot candidato hasta cada punto proyectado
    for (px, py), hit in zip(projected, hits):
        color_ray = '#2ecc71' if hit else '#e74c3c'
        ax.plot([cx, px], [cy, py], color=color_ray, lw=0.6, alpha=0.35)

    # Puntos proyectados
    if len(projected):
        colors = ['#27ae60' if h else '#c0392b' for h in hits]
        ax.scatter(projected[:,0], projected[:,1],
                   c=colors, s=18, zorder=8, edgecolors='black', linewidths=0.3)

    # Robot candidato
    draw_robot(ax, cx, cy, cyaw, '#3498db', zorder=10)

    # Pose real (referencia)
    draw_robot(ax, tx, ty, tyaw, '#2ecc71', size=0.10, alpha=0.5, zorder=9)

    n_hits = sum(hits)
    n_total = len(hits)
    ax.set_title(f"{title}\n"
                 f"yaw = {np.rad2deg(cyaw):.0f}°  →  "
                 f"{n_hits}/{n_total} hits  =  score {score*100:.1f}%",
                 fontsize=10,
                 color='#27ae60' if highlight else 'black',
                 fontweight='bold' if highlight else 'normal')
    ax.set_xlim(0, MAP_W)
    ax.set_ylim(0, MAP_H)
    ax.set_xlabel("X (m)", fontsize=8)
    ax.set_ylabel("Y (m)", fontsize=8)
    ax.grid(True, alpha=0.2)

    # Borde destacado si es el ganador
    if highlight:
        for spine in ax.spines.values():
            spine.set_edgecolor('#27ae60')
            spine.set_linewidth(3)

    return score

# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
def main():
    grid = create_map()

    # ── T0: pose inicial ──────────────────
    t0_x, t0_y, t0_yaw = 2.0, 2.0, np.deg2rad(0)

    # ── T1: el robot giró ─────────────────
    true_yaw  = np.deg2rad(25)   # pose REAL después del giro
    odom_yaw  = np.deg2rad(30)   # odometría dice esto (error de +5°)
    t1_x, t1_y = t0_x, t0_y     # asumimos que solo giró, sin traslación

    # Scan capturado en T1 desde la pose REAL
    scan_t1 = simulate_lidar(grid, t1_x, t1_y, true_yaw, n_rays=60)

    # Candidatos a evaluar (centrados en la odometría ±5°)
    candidates = [
        (t1_x, t1_y, np.deg2rad(25), "Candidato A  (odom -5°)", False),
        (t1_x, t1_y, np.deg2rad(30), "Candidato B ← Odometría", False),
        (t1_x, t1_y, np.deg2rad(35), "Candidato C  (odom +5°)", False),
    ]

    # ── Layout ───────────────────────────
    fig = plt.figure(figsize=(18, 10))
    fig.suptitle(
        "Correlative Scan Matcher — Paso a Paso\n"
        "El robot giró. ¿En qué ángulo coincide mejor el nuevo scan con el submap?",
        fontsize=13, fontweight='bold'
    )
    gs = GridSpec(2, 4, figure=fig, hspace=0.45, wspace=0.35)

    # Panel T0
    ax_t0 = fig.add_subplot(gs[0, 0])
    extent = [0, MAP_W, 0, MAP_H]
    ax_t0.imshow(grid, origin='lower', extent=extent,
                 cmap='Greys', vmin=0, vmax=1, alpha=0.85)
    scan_t0 = simulate_lidar(grid, t0_x, t0_y, t0_yaw, n_rays=60)
    for px, py in scan_t0:
        ax_t0.plot([t0_x, px], [t0_y, py], color='#9b59b6', lw=0.6, alpha=0.35)
    if len(scan_t0):
        ax_t0.scatter(scan_t0[:,0], scan_t0[:,1], s=14, color='#8e44ad',
                      zorder=7, edgecolors='black', linewidths=0.3)
    draw_robot(ax_t0, t0_x, t0_y, t0_yaw, '#f39c12', zorder=10)
    ax_t0.set_title("T0 — Pose inicial\nyaw=0° · Scan acumulado en submap",
                    fontsize=9)
    ax_t0.set_xlim(0, MAP_W); ax_t0.set_ylim(0, MAP_H)
    ax_t0.set_xlabel("X (m)", fontsize=8); ax_t0.set_ylabel("Y (m)", fontsize=8)
    ax_t0.grid(True, alpha=0.2)

    # Panel T1 — nuevo scan
    ax_t1 = fig.add_subplot(gs[0, 1])
    ax_t1.imshow(grid, origin='lower', extent=extent,
                 cmap='Greys', vmin=0, vmax=1, alpha=0.85)
    for px, py in scan_t1:
        ax_t1.plot([t1_x, px], [t1_y, py], color='#2980b9', lw=0.6, alpha=0.35)
    if len(scan_t1):
        ax_t1.scatter(scan_t1[:,0], scan_t1[:,1], s=14, color='#2471a3',
                      zorder=7, edgecolors='black', linewidths=0.3)
    draw_robot(ax_t1, t1_x, t1_y, true_yaw, '#2ecc71', zorder=10)
    draw_robot(ax_t1, t1_x, t1_y, odom_yaw, '#e74c3c', size=0.10, alpha=0.6, zorder=9)
    ax_t1.set_title("T1 — Robot giró\n"
                    "Verde=pose real (25°)  Rojo=odometría (30°)\n"
                    "Nuevo scan capturado — ¿dónde colocarlo?",
                    fontsize=9)
    ax_t1.set_xlim(0, MAP_W); ax_t1.set_ylim(0, MAP_H)
    ax_t1.set_xlabel("X (m)", fontsize=8); ax_t1.set_ylabel("Y (m)", fontsize=8)
    ax_t1.grid(True, alpha=0.2)

    # Leyenda T1
    ax_leg = fig.add_subplot(gs[0, 2:])
    ax_leg.axis('off')
    legend_text = (
        "¿Qué hace el scan matcher?\n\n"
        "1. Toma el nuevo scan del LiDAR (T1)\n\n"
        "2. Para cada candidato (yaw=20°, 25°, 30°):\n"
        "   • Rota los puntos del scan a ese ángulo\n"
        "   • Los proyecta sobre el submap (grilla de T0)\n"
        "   • Cuenta cuántos caen sobre celdas ocupadas\n"
        "   • score = hits / total_puntos\n\n"
        "3. El candidato con mayor score gana\n"
        "   → ese es el ángulo real del robot\n\n"
        "En los paneles de abajo:\n"
        "  ● Verde = punto que golpea pared (hit) ✓\n"
        "  ● Rojo  = punto que cae en espacio libre (miss) ✗\n"
        "  ▲ Azul  = pose del candidato\n"
        "  ▲ Verde = pose real (referencia)"
    )
    ax_leg.text(0.05, 0.95, legend_text, transform=ax_leg.transAxes,
                fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='#ecf0f1', alpha=0.8))

    # Paneles de candidatos (fila inferior)
    capture_pose = (t1_x, t1_y, true_yaw)
    true_pose    = (t1_x, t1_y, true_yaw)
    scores = []
    for i, (cx, cy, cyaw, title, highlight) in enumerate(candidates):
        ax_c = fig.add_subplot(gs[1, i+1])
        score = draw_candidate_panel(
            ax_c, grid, scan_t1,
            capture_pose, (cx, cy, cyaw),
            true_pose, title, highlight
        )
        scores.append((title, np.rad2deg(cyaw), score))

    # Resultado en consola
    print("\n" + "="*50)
    print("RESULTADO DEL SCAN MATCHER")
    print("="*50)
    for title, yaw_deg, score in scores:
        winner = " ← GANADOR" if score == max(s for _,_,s in scores) else ""
        print(f"  {title:30s}  yaw={yaw_deg:.0f}°  score={score*100:.1f}%{winner}")
    print("="*50)
    print(f"\nPose real:      yaw=25°")
    print(f"Odometría:      yaw=30°  (error +5°)")
    winner_yaw = candidates[ [s for _,_,s in scores].index(max(s for _,_,s in scores)) ][2]
    print(f"Pose corregida: yaw={np.rad2deg(winner_yaw):.0f}°")
    print()

    plt.savefig("/tmp/scan_matcher_steps.png", dpi=120, bbox_inches='tight')
    print("Imagen guardada en: /tmp/scan_matcher_steps.png")
    plt.show()


if __name__ == "__main__":
    main()
