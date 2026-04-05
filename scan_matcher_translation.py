#!/usr/bin/env python3
"""
Scan Matcher — Traslación

Escenario:
  T0: Robot en (1.5, 2.0, yaw=0°). Scan acumulado en submap.
  T1: Robot avanza 0.4m en X.
      Pose REAL = (1.9, 2.0, 0°).
      Odometría dice (1.95, 2.0, 0°) — error de 5cm en X.
      El matcher prueba 3 candidatos centrados en la odometría:
        A: x=1.85  (odom - 10cm)
        B: x=1.95  (odometría exacta)
        C: x=2.05  (odom + 10cm)

  Cada punto del nuevo scan se proyecta sobre el submap.
  Verde = hit (cae sobre pared), Rojo = miss (cae en espacio libre).
  El candidato con más hits gana → corrección de la odometría.

Ejecutar:
  python3 scan_matcher_translation.py
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# ─────────────────────────────────────────
# MAPA
# ─────────────────────────────────────────
RESOLUTION = 0.05
MAP_W = 5.0
MAP_H = 4.0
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
    fill_wall(0.1, 0.1, 4.9, 0.1)
    fill_wall(0.1, 3.9, 4.9, 3.9)
    fill_wall(0.1, 0.1, 0.1, 3.9)
    fill_wall(4.9, 0.1, 4.9, 3.9)
    fill_wall(3.0, 1.5, 3.0, 2.8)
    fill_wall(3.0, 2.8, 4.2, 2.8)
    fill_wall(1.0, 0.8, 1.0, 1.6)
    return grid

# ─────────────────────────────────────────
# LIDAR
# ─────────────────────────────────────────
def simulate_lidar(grid, rx, ry, ryaw, n_rays=60, max_range=3.5):
    angles = np.linspace(0, 2*np.pi, n_rays, endpoint=False)
    hits = []
    for a in angles:
        world_a = ryaw + a
        dx, dy = np.cos(world_a), np.sin(world_a)
        for dist in np.arange(0.1, max_range, RESOLUTION/2):
            wx, wy = rx + dist*dx, ry + dist*dy
            gx, gy = int(wx/RESOLUTION), int(wy/RESOLUTION)
            if not (0 <= gx < NX and 0 <= gy < NY): break
            if grid[gy, gx] > 0.5:
                hits.append((wx, wy))
                break
    return np.array(hits)

# ─────────────────────────────────────────
# PROYECTAR Y SCORE
# ─────────────────────────────────────────
def project_and_score(grid, scan_world, cap_x, cap_y, cap_yaw,
                      cand_x, cand_y, cand_yaw):
    if len(scan_world) == 0:
        return np.array([]), [], 0.0
    cos_c, sin_c = np.cos(-cap_yaw), np.sin(-cap_yaw)
    rel = scan_world - np.array([cap_x, cap_y])
    lx = cos_c * rel[:,0] - sin_c * rel[:,1]
    ly = sin_c * rel[:,0] + cos_c * rel[:,1]
    cos_p, sin_p = np.cos(cand_yaw), np.sin(cand_yaw)
    proj_x = cand_x + cos_p * lx - sin_p * ly
    proj_y = cand_y + sin_p * lx + cos_p * ly
    projected = np.column_stack([proj_x, proj_y])
    hit_flags = []
    for px, py in projected:
        gx, gy = int(px/RESOLUTION), int(py/RESOLUTION)
        hit_flags.append(0 <= gx < NX and 0 <= gy < NY and grid[gy, gx] > 0.5)
    return projected, hit_flags, sum(hit_flags)/len(hit_flags)

# ─────────────────────────────────────────
# ROBOT (TRIÁNGULO)
# ─────────────────────────────────────────
def draw_robot(ax, x, y, yaw, color, size=0.16, alpha=1.0, zorder=10):
    verts_local = np.array([
        [ size,       0.0      ],
        [-size*0.6,   size*0.5 ],
        [-size*0.6,  -size*0.5 ],
    ])
    R = np.array([[np.cos(yaw), -np.sin(yaw)],
                  [np.sin(yaw),  np.cos(yaw)]])
    verts = (R @ verts_local.T).T + np.array([x, y])
    ax.add_patch(plt.Polygon(verts, closed=True, facecolor=color,
                             edgecolor='black', lw=1.5, alpha=alpha, zorder=zorder))
    ax.plot([x, x + size*1.5*np.cos(yaw)],
            [y, y + size*1.5*np.sin(yaw)],
            color='black', lw=1.8, alpha=alpha, zorder=zorder+1)

# ─────────────────────────────────────────
# PANEL CANDIDATO
# ─────────────────────────────────────────
def draw_candidate_panel(ax, grid, scan_world, cap_pose, cand_pose,
                         true_pose, title, highlight=False):
    cx, cy, cyaw = cand_pose
    tx, ty, tyaw = true_pose
    projected, hits, score = project_and_score(grid, scan_world, *cap_pose, cx, cy, cyaw)

    extent = [0, MAP_W, 0, MAP_H]
    ax.imshow(grid, origin='lower', extent=extent, cmap='Greys',
              vmin=0, vmax=1, alpha=0.85)

    for (px, py), hit in zip(projected, hits):
        ax.plot([cx, px], [cy, py],
                color='#2ecc71' if hit else '#e74c3c', lw=0.6, alpha=0.35)
    if len(projected):
        ax.scatter(projected[:,0], projected[:,1],
                   c=['#27ae60' if h else '#c0392b' for h in hits],
                   s=18, zorder=8, edgecolors='black', linewidths=0.3)

    draw_robot(ax, cx, cy, cyaw, '#3498db', zorder=10)
    draw_robot(ax, tx, ty, tyaw, '#2ecc71', size=0.10, alpha=0.5, zorder=9)

    n_hits = sum(hits)
    ax.set_title(f"{title}\nx={cx:.2f}m  →  {n_hits}/{len(hits)} hits  =  {score*100:.1f}%",
                 fontsize=10,
                 color='#27ae60' if highlight else 'black',
                 fontweight='bold' if highlight else 'normal')
    ax.set_xlim(0.5, 3.5); ax.set_ylim(0.5, 3.5)
    ax.set_xlabel("X (m)", fontsize=8); ax.set_ylabel("Y (m)", fontsize=8)
    ax.grid(True, alpha=0.2)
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

    # T0 — pose inicial
    t0_x, t0_y, t0_yaw = 1.5, 2.0, 0.0

    # T1 — robot avanzó 0.4m en X
    true_x  = 1.9            # pose REAL
    odom_x  = 1.95           # odometría dice esto (+5cm de error)
    t1_y, t1_yaw = t0_y, t0_yaw  # Y y yaw no cambian

    scan_t1 = simulate_lidar(grid, true_x, t1_y, t1_yaw, n_rays=60)

    # Candidatos centrados en la odometría (±10cm)
    candidates = [
        (odom_x - 0.10, t1_y, t1_yaw, "A:  odom - 10cm"),
        (odom_x,        t1_y, t1_yaw, "B:  Odometría exacta"),
        (odom_x + 0.10, t1_y, t1_yaw, "C:  odom + 10cm"),
    ]

    # ── Figura ───────────────────────────
    fig = plt.figure(figsize=(18, 10))
    fig.suptitle(
        "Scan Matcher — Traslación\n"
        "El robot avanzó. ¿En qué posición X coincide mejor el nuevo scan?",
        fontsize=13, fontweight='bold'
    )
    gs = GridSpec(2, 4, figure=fig, hspace=0.45, wspace=0.35)
    extent = [0, MAP_W, 0, MAP_H]

    # Panel T0
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(grid, origin='lower', extent=extent, cmap='Greys', vmin=0, vmax=1, alpha=0.85)
    scan_t0 = simulate_lidar(grid, t0_x, t0_y, t0_yaw, n_rays=60)
    for px, py in scan_t0:
        ax0.plot([t0_x, px], [t0_y, py], color='#9b59b6', lw=0.6, alpha=0.3)
    if len(scan_t0):
        ax0.scatter(scan_t0[:,0], scan_t0[:,1], s=14, color='#8e44ad',
                    zorder=7, edgecolors='black', linewidths=0.3)
    draw_robot(ax0, t0_x, t0_y, t0_yaw, '#f39c12', zorder=10)
    # Flecha de movimiento
    ax0.annotate("", xy=(true_x, t1_y), xytext=(t0_x, t0_y),
                 arrowprops=dict(arrowstyle="-|>", color='gray', lw=2,
                                 mutation_scale=18))
    ax0.set_title("T0 — Pose inicial\nx=1.5m · Scan en submap", fontsize=9)
    ax0.set_xlim(0.5, 3.5); ax0.set_ylim(0.5, 3.5)
    ax0.set_xlabel("X (m)", fontsize=8); ax0.set_ylabel("Y (m)", fontsize=8)
    ax0.grid(True, alpha=0.2)

    # Panel T1
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.imshow(grid, origin='lower', extent=extent, cmap='Greys', vmin=0, vmax=1, alpha=0.85)
    for px, py in scan_t1:
        ax1.plot([true_x, px], [t1_y, py], color='#2980b9', lw=0.6, alpha=0.3)
    if len(scan_t1):
        ax1.scatter(scan_t1[:,0], scan_t1[:,1], s=14, color='#2471a3',
                    zorder=7, edgecolors='black', linewidths=0.3)
    draw_robot(ax1, true_x,  t1_y, t1_yaw, '#2ecc71', zorder=10)
    draw_robot(ax1, odom_x,  t1_y, t1_yaw, '#e74c3c', size=0.10, alpha=0.6, zorder=9)
    ax1.set_title(f"T1 — Robot avanzó 0.4m\n"
                  f"Verde=real (x={true_x})  Rojo=odom (x={odom_x})\n"
                  f"Nuevo scan — ¿dónde colocarlo?", fontsize=9)
    ax1.set_xlim(0.5, 3.5); ax1.set_ylim(0.5, 3.5)
    ax1.set_xlabel("X (m)", fontsize=8); ax1.set_ylabel("Y (m)", fontsize=8)
    ax1.grid(True, alpha=0.2)

    # Leyenda
    ax_leg = fig.add_subplot(gs[0, 2:])
    ax_leg.axis('off')
    ax_leg.text(0.05, 0.95,
        "Traslación: ¿cómo busca el matcher en X?\n\n"
        "Cuando el robot avanza, el scan se DESPLAZA.\n"
        "El submap tiene las paredes en posiciones fijas.\n\n"
        "El matcher pregunta:\n"
        "  'Si coloco el nuevo scan en x=1.85, ¿cuántos\n"
        "   puntos caen sobre las paredes del submap?'\n"
        "  'Si lo coloco en x=1.95, ¿cuántos caen?'\n"
        "  'Si lo coloco en x=2.05, ¿cuántos caen?'\n\n"
        "La posición con más coincidencias gana.\n\n"
        "Nota: el ángulo (yaw=0°) no cambia aquí —\n"
        "solo se busca en la dirección X.",
        transform=ax_leg.transAxes, fontsize=10,
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='#ecf0f1', alpha=0.8))

    # Candidatos
    cap_pose  = (true_x, t1_y, t1_yaw)
    true_pose = (true_x, t1_y, t1_yaw)
    scores = []
    for i, (cx, cy, cyaw, title) in enumerate(candidates):
        # Marca el ganador después de calcular todos
        ax_c = fig.add_subplot(gs[1, i+1])
        score = draw_candidate_panel(
            ax_c, grid, scan_t1,
            cap_pose, (cx, cy, cyaw), true_pose,
            title, highlight=False  # lo actualizamos abajo
        )
        scores.append(score)

    # Re-dibujar ganador con borde verde
    best_i = int(np.argmax(scores))
    ax_best = fig.axes[5 + best_i]  # índice en la figura
    for spine in ax_best.spines.values():
        spine.set_edgecolor('#27ae60')
        spine.set_linewidth(3)
    old_title = ax_best.get_title()
    ax_best.set_title(old_title, color='#27ae60', fontweight='bold', fontsize=10)

    # Consola
    print("\n" + "="*55)
    print("RESULTADO — TRASLACIÓN")
    print("="*55)
    for i, ((cx, cy, cyaw, title), score) in enumerate(zip(candidates, scores)):
        winner = " ← GANADOR" if i == best_i else ""
        print(f"  {title:25s}  x={cx:.2f}m  score={score*100:.1f}%{winner}")
    print("="*55)
    print(f"\nPose real:      x={true_x:.2f}m")
    print(f"Odometría:      x={odom_x:.2f}m  (error +{(odom_x-true_x)*100:.0f}cm)")
    print(f"Pose corregida: x={candidates[best_i][0]:.2f}m")
    print()

    plt.savefig("/tmp/scan_matcher_translation.png", dpi=120, bbox_inches='tight')
    print("Imagen guardada en: /tmp/scan_matcher_translation.png")
    plt.show()

if __name__ == "__main__":
    main()
