#!/usr/bin/env python3
"""
Scan Matcher — Combinado (Traslación + Rotación)

Escenario:
  T0: Robot en (1.5, 2.0, yaw=0°). Scan acumulado en submap.
  T1: Robot avanzó 0.4m Y giró 20°.
      Pose REAL     = (1.9, 2.0, yaw=20°)
      Odometría     = (1.96, 2.0, yaw=25°)  — error: +6cm en X, +5° en yaw

  El matcher busca en una grilla 2D: eje X vs eje yaw.
  Para cada combinación (x, yaw) calcula el score.
  Resultado: heatmap 2D donde el pico es la pose correcta.

Ejecutar:
  python3 scan_matcher_combined.py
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
# SCORE
# ─────────────────────────────────────────
def compute_score(grid, scan_world, cap_x, cap_y, cap_yaw,
                  cand_x, cand_y, cand_yaw):
    if len(scan_world) == 0:
        return 0.0
    cos_c, sin_c = np.cos(-cap_yaw), np.sin(-cap_yaw)
    rel = scan_world - np.array([cap_x, cap_y])
    lx = cos_c * rel[:,0] - sin_c * rel[:,1]
    ly = sin_c * rel[:,0] + cos_c * rel[:,1]
    cos_p, sin_p = np.cos(cand_yaw), np.sin(cand_yaw)
    proj_x = cand_x + cos_p * lx - sin_p * ly
    proj_y = cand_y + sin_p * lx + cos_p * ly
    hits = 0
    for px, py in zip(proj_x, proj_y):
        gx, gy = int(px/RESOLUTION), int(py/RESOLUTION)
        if 0 <= gx < NX and 0 <= gy < NY and grid[gy, gx] > 0.5:
            hits += 1
    return hits / len(scan_world)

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
# MAIN
# ─────────────────────────────────────────
def main():
    grid = create_map()

    # Poses
    t0_x,   t0_y,   t0_yaw   = 1.5, 2.0, 0.0
    true_x, true_y, true_yaw = 1.9, 2.0, np.deg2rad(20)
    odom_x, odom_y, odom_yaw = 1.96, 2.0, np.deg2rad(25)

    scan_t1 = simulate_lidar(grid, true_x, true_y, true_yaw, n_rays=60)

    # ── Heatmap 2D: X vs yaw ─────────────
    lin_window = 0.15          # ±15cm
    ang_window = np.deg2rad(15) # ±15°
    step_lin   = RESOLUTION
    step_ang   = np.deg2rad(1)

    x_vals   = np.arange(odom_x   - lin_window, odom_x   + lin_window + step_lin, step_lin)
    yaw_vals = np.arange(odom_yaw - ang_window, odom_yaw + ang_window + step_ang, step_ang)

    total = len(x_vals) * len(yaw_vals)
    print(f"\nCalculando heatmap: {len(x_vals)} valores X × {len(yaw_vals)} ángulos = {total} candidatos...")

    heatmap = np.zeros((len(yaw_vals), len(x_vals)))
    for iy, yaw in enumerate(yaw_vals):
        for ix, x in enumerate(x_vals):
            heatmap[iy, ix] = compute_score(
                grid, scan_t1,
                true_x, true_y, true_yaw,
                x, odom_y, yaw
            )

    best_flat = np.argmax(heatmap)
    best_iy, best_ix = np.unravel_index(best_flat, heatmap.shape)
    best_x   = x_vals[best_ix]
    best_yaw = yaw_vals[best_iy]
    best_score = heatmap[best_iy, best_ix]

    print(f"\n{'='*55}")
    print("RESULTADO — COMBINADO (X + yaw)")
    print(f"{'='*55}")
    print(f"  Pose real:       x={true_x:.3f}m  yaw={np.rad2deg(true_yaw):.1f}°")
    print(f"  Odometría:       x={odom_x:.3f}m  yaw={np.rad2deg(odom_yaw):.1f}°")
    print(f"  Pose corregida:  x={best_x:.3f}m  yaw={np.rad2deg(best_yaw):.1f}°  score={best_score*100:.1f}%")
    print(f"  Error residual:  Δx={abs(best_x-true_x)*100:.1f}cm  Δyaw={abs(np.rad2deg(best_yaw-true_yaw)):.2f}°")
    print(f"{'='*55}\n")

    # ── Figura ───────────────────────────
    fig = plt.figure(figsize=(18, 10))
    fig.suptitle(
        "Scan Matcher — Combinado (Traslación + Rotación)\n"
        "Búsqueda simultánea en X y yaw → heatmap 2D de scores",
        fontsize=13, fontweight='bold'
    )
    gs = GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    extent_map = [0, MAP_W, 0, MAP_H]

    # ── Panel 1: Situación T0 + T1 ───────
    ax_sit = fig.add_subplot(gs[0, 0])
    ax_sit.imshow(grid, origin='lower', extent=extent_map,
                  cmap='Greys', vmin=0, vmax=1, alpha=0.85)
    scan_t0 = simulate_lidar(grid, t0_x, t0_y, t0_yaw, n_rays=60)
    for px, py in scan_t0:
        ax_sit.plot([t0_x, px], [t0_y, py], color='#9b59b6', lw=0.5, alpha=0.25)
    # Flecha de movimiento
    ax_sit.annotate("", xy=(true_x, true_y), xytext=(t0_x, t0_y),
                    arrowprops=dict(arrowstyle="-|>", color='gray', lw=2, mutation_scale=16))
    draw_robot(ax_sit, t0_x,   t0_y,   t0_yaw,   '#f39c12', size=0.14, zorder=10)
    draw_robot(ax_sit, true_x, true_y, true_yaw,  '#2ecc71', size=0.14, zorder=11)
    draw_robot(ax_sit, odom_x, odom_y, odom_yaw,  '#e74c3c', size=0.10, alpha=0.7, zorder=10)
    ax_sit.set_title("Situación\nNaranja=T0  Verde=real T1  Rojo=odometría T1", fontsize=9)
    ax_sit.set_xlim(0.5, 3.5); ax_sit.set_ylim(0.5, 3.5)
    ax_sit.set_xlabel("X (m)", fontsize=8); ax_sit.set_ylabel("Y (m)", fontsize=8)
    ax_sit.grid(True, alpha=0.2)

    # ── Panel 2: Heatmap 2D ──────────────
    ax_heat = fig.add_subplot(gs[0, 1])
    im = ax_heat.imshow(
        heatmap * 100,
        origin='lower',
        extent=[x_vals[0], x_vals[-1],
                np.rad2deg(yaw_vals[0]), np.rad2deg(yaw_vals[-1])],
        cmap='RdYlGn', vmin=0, vmax=100,
        aspect='auto'
    )
    plt.colorbar(im, ax=ax_heat, label='Score (%)')

    # Marcadores
    ax_heat.plot(odom_x,  np.rad2deg(odom_yaw),  'rv', markersize=10,
                 label=f'Odometría ({odom_x:.2f}m, {np.rad2deg(odom_yaw):.0f}°)', zorder=5)
    ax_heat.plot(true_x,  np.rad2deg(true_yaw),   'g*', markersize=14,
                 label=f'Pose real ({true_x:.2f}m, {np.rad2deg(true_yaw):.0f}°)', zorder=6)
    ax_heat.plot(best_x,  np.rad2deg(best_yaw),   'b^', markersize=10,
                 label=f'Ganador ({best_x:.2f}m, {np.rad2deg(best_yaw):.0f}°)', zorder=7)

    ax_heat.set_xlabel("X candidato (m)", fontsize=9)
    ax_heat.set_ylabel("Yaw candidato (°)", fontsize=9)
    ax_heat.set_title("Heatmap 2D — Score por (X, yaw)\nCada celda = un candidato evaluado", fontsize=9)
    ax_heat.legend(fontsize=7, loc='upper right')

    # ── Panel 3: Explicación ─────────────
    ax_exp = fig.add_subplot(gs[0, 2])
    ax_exp.axis('off')
    ax_exp.text(0.05, 0.95,
        "¿Cómo leer el heatmap?\n\n"
        "Cada celda es un candidato (x, yaw).\n"
        "El color indica el score:\n"
        "  Rojo   = pocos hits (malo)\n"
        "  Verde  = muchos hits (bueno)\n\n"
        "El PICO del heatmap (celda más verde)\n"
        "es donde el scan coincide mejor\n"
        "con el submap → esa es la pose real.\n\n"
        "Nota cómo el pico está desplazado\n"
        "respecto a la odometría (triángulo rojo)\n"
        "→ Cartographer corrige ese error.\n\n"
        "Esto se hace para CADA scan que llega\n"
        "(cada vez que el robot se mueve lo\n"
        "suficiente según el motion filter).",
        transform=ax_exp.transAxes, fontsize=10,
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='#ecf0f1', alpha=0.8))

    # ── Panel 4: Scan en odometría ───────
    ax_odom = fig.add_subplot(gs[1, 0])
    ax_odom.imshow(grid, origin='lower', extent=extent_map,
                   cmap='Greys', vmin=0, vmax=1, alpha=0.85)
    proj_o, hits_o, score_o = project_and_score(
        grid, scan_t1, true_x, true_y, true_yaw,
        odom_x, odom_y, odom_yaw
    )
    for (px, py), hit in zip(proj_o, hits_o):
        ax_odom.plot([odom_x, px], [odom_y, py],
                     color='#2ecc71' if hit else '#e74c3c', lw=0.6, alpha=0.35)
    if len(proj_o):
        ax_odom.scatter(proj_o[:,0], proj_o[:,1],
                        c=['#27ae60' if h else '#c0392b' for h in hits_o],
                        s=16, zorder=8, edgecolors='black', linewidths=0.3)
    draw_robot(ax_odom, odom_x, odom_y, odom_yaw, '#e74c3c', zorder=10)
    draw_robot(ax_odom, true_x, true_y, true_yaw, '#2ecc71', size=0.10, alpha=0.4, zorder=9)
    ax_odom.set_title(f"Scan en pose odometría\n"
                      f"x={odom_x:.2f}m, yaw={np.rad2deg(odom_yaw):.0f}°  →  score={score_o*100:.1f}%",
                      fontsize=9)
    ax_odom.set_xlim(0.5, 3.5); ax_odom.set_ylim(0.5, 3.5)
    ax_odom.set_xlabel("X (m)", fontsize=8); ax_odom.set_ylabel("Y (m)", fontsize=8)
    ax_odom.grid(True, alpha=0.2)

    # ── Panel 5: Scan en pose corregida ──
    ax_best = fig.add_subplot(gs[1, 1])
    ax_best.imshow(grid, origin='lower', extent=extent_map,
                   cmap='Greys', vmin=0, vmax=1, alpha=0.85)
    proj_b, hits_b, score_b = project_and_score(
        grid, scan_t1, true_x, true_y, true_yaw,
        best_x, odom_y, best_yaw
    )
    for (px, py), hit in zip(proj_b, hits_b):
        ax_best.plot([best_x, px], [odom_y, py],
                     color='#2ecc71' if hit else '#e74c3c', lw=0.6, alpha=0.35)
    if len(proj_b):
        ax_best.scatter(proj_b[:,0], proj_b[:,1],
                        c=['#27ae60' if h else '#c0392b' for h in hits_b],
                        s=16, zorder=8, edgecolors='black', linewidths=0.3)
    draw_robot(ax_best, best_x, odom_y, best_yaw, '#3498db', zorder=10)
    draw_robot(ax_best, true_x, true_y, true_yaw, '#2ecc71', size=0.10, alpha=0.4, zorder=9)
    ax_best.set_title(f"Scan en pose CORREGIDA\n"
                      f"x={best_x:.2f}m, yaw={np.rad2deg(best_yaw):.0f}°  →  score={score_b*100:.1f}%",
                      fontsize=9, color='#27ae60', fontweight='bold')
    for spine in ax_best.spines.values():
        spine.set_edgecolor('#27ae60')
        spine.set_linewidth(3)
    ax_best.set_xlim(0.5, 3.5); ax_best.set_ylim(0.5, 3.5)
    ax_best.set_xlabel("X (m)", fontsize=8); ax_best.set_ylabel("Y (m)", fontsize=8)
    ax_best.grid(True, alpha=0.2)

    # ── Panel 6: Resumen ─────────────────
    ax_sum = fig.add_subplot(gs[1, 2])
    ax_sum.axis('off')
    ax_sum.text(0.05, 0.95,
        "Resumen de corrección\n\n"
        f"  Pose real:\n"
        f"    x   = {true_x:.3f} m\n"
        f"    yaw = {np.rad2deg(true_yaw):.1f}°\n\n"
        f"  Odometría (con error):\n"
        f"    x   = {odom_x:.3f} m  (+{(odom_x-true_x)*100:.0f}cm)\n"
        f"    yaw = {np.rad2deg(odom_yaw):.1f}°  (+{np.rad2deg(odom_yaw-true_yaw):.0f}°)\n\n"
        f"  Pose corregida por matcher:\n"
        f"    x   = {best_x:.3f} m\n"
        f"    yaw = {np.rad2deg(best_yaw):.1f}°\n\n"
        f"  Error residual:\n"
        f"    Δx   = {abs(best_x-true_x)*100:.1f} cm\n"
        f"    Δyaw = {abs(np.rad2deg(best_yaw-true_yaw)):.2f}°\n\n"
        f"  Score odometría:  {score_o*100:.1f}%\n"
        f"  Score corregida:  {score_b*100:.1f}%",
        transform=ax_sum.transAxes, fontsize=10,
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='#eafaf1', alpha=0.9))

    plt.savefig("/tmp/scan_matcher_combined.png", dpi=120, bbox_inches='tight')
    print("Imagen guardada en: /tmp/scan_matcher_combined.png")
    plt.show()

if __name__ == "__main__":
    main()
