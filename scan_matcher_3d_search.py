#!/usr/bin/env python3
"""
Scan Matcher — Búsqueda 3D real (X, Y, yaw)

Escenario:
  T0: Robot en (1.5, 2.0, yaw=0°). Scan acumulado en submap.
  T1: Robot avanzó y giró.
      Pose REAL     = (1.9, 2.1, yaw=20°)
      Odometría     = (1.96, 2.16, yaw=25°) — error: +6cm X, +6cm Y, +5° yaw

  El matcher evalúa candidatos en 3D: (X, Y, yaw).
  Total candidatos = Nx × Ny × Nyaw

  Para visualizar el espacio 3D de scores se colapsa una dimensión
  tomando el máximo — como ver un cubo desde 3 lados:
    Heatmap 1: X vs Y     (máximo sobre todos los yaw)
    Heatmap 2: X vs yaw   (máximo sobre todos los Y)
    Heatmap 3: Y vs yaw   (máximo sobre todos los X)

Ejecutar:
  python3 scan_matcher_3d_search.py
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
            for ddx in [-1,0,1]:
                for ddy in [-1,0,1]:
                    nx_, ny_ = gx+ddx, gy+ddy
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
    true_x, true_y, true_yaw = 1.9, 2.1, np.deg2rad(20)
    odom_x, odom_y, odom_yaw = 1.96, 2.16, np.deg2rad(25)

    scan_t1 = simulate_lidar(grid, true_x, true_y, true_yaw, n_rays=60)

    # ── Ventana de búsqueda 3D ───────────
    lin_w = 0.15
    ang_w = np.deg2rad(15)
    step_l = RESOLUTION
    step_a = np.deg2rad(2)   # paso de 2° para no tardar demasiado

    x_vals   = np.arange(odom_x   - lin_w, odom_x   + lin_w + step_l, step_l)
    y_vals   = np.arange(odom_y   - lin_w, odom_y   + lin_w + step_l, step_l)
    yaw_vals = np.arange(odom_yaw - ang_w, odom_yaw + ang_w + step_a, step_a)

    total = len(x_vals) * len(y_vals) * len(yaw_vals)
    print(f"\nVentana 3D:")
    print(f"  X:   {len(x_vals)} valores  ({x_vals[0]:.2f} → {x_vals[-1]:.2f} m)")
    print(f"  Y:   {len(y_vals)} valores  ({y_vals[0]:.2f} → {y_vals[-1]:.2f} m)")
    print(f"  yaw: {len(yaw_vals)} valores  ({np.rad2deg(yaw_vals[0]):.0f}° → {np.rad2deg(yaw_vals[-1]):.0f}°)")
    print(f"  TOTAL candidatos: {total}")
    print(f"\nCalculando scores...")

    # Cubo de scores: shape = (Nyaw, Ny, Nx)
    scores_3d = np.zeros((len(yaw_vals), len(y_vals), len(x_vals)))
    for iyaw, yaw in enumerate(yaw_vals):
        for iy, y in enumerate(y_vals):
            for ix, x in enumerate(x_vals):
                scores_3d[iyaw, iy, ix] = compute_score(
                    grid, scan_t1,
                    true_x, true_y, true_yaw,
                    x, y, yaw
                )

    # Ganador
    best_flat = np.argmax(scores_3d)
    best_iyaw, best_iy, best_ix = np.unravel_index(best_flat, scores_3d.shape)
    best_x   = x_vals[best_ix]
    best_y   = y_vals[best_iy]
    best_yaw = yaw_vals[best_iyaw]
    best_score = scores_3d[best_iyaw, best_iy, best_ix]

    print(f"\n{'='*55}")
    print("RESULTADO — BÚSQUEDA 3D")
    print(f"{'='*55}")
    print(f"  Pose real:       x={true_x:.3f}  y={true_y:.3f}  yaw={np.rad2deg(true_yaw):.1f}°")
    print(f"  Odometría:       x={odom_x:.3f}  y={odom_y:.3f}  yaw={np.rad2deg(odom_yaw):.1f}°")
    print(f"  Pose corregida:  x={best_x:.3f}  y={best_y:.3f}  yaw={np.rad2deg(best_yaw):.1f}°")
    print(f"  Score ganador:   {best_score*100:.1f}%")
    print(f"  Error residual:  Δx={abs(best_x-true_x)*100:.1f}cm  "
          f"Δy={abs(best_y-true_y)*100:.1f}cm  "
          f"Δyaw={abs(np.rad2deg(best_yaw-true_yaw)):.2f}°")
    print(f"{'='*55}\n")

    # Colapsar el cubo en 3 proyecciones (máximo)
    # XY:   máximo sobre todos los yaw  → shape (Ny, Nx)
    # Xyaw: máximo sobre todos los Y    → shape (Nyaw, Nx)
    # Yyaw: máximo sobre todos los X    → shape (Nyaw, Ny)
    proj_xy   = np.max(scores_3d, axis=0)        # colapsa yaw
    proj_xyaw = np.max(scores_3d, axis=1)        # colapsa Y
    proj_yyaw = np.max(scores_3d, axis=2)        # colapsa X

    # ── Figura ───────────────────────────
    fig = plt.figure(figsize=(18, 12))
    fig.suptitle(
        "Scan Matcher — Búsqueda 3D (X, Y, yaw)\n"
        "El cubo de scores visto desde 3 lados: colapso por máximo en cada dimensión",
        fontsize=13, fontweight='bold'
    )
    gs = GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    # ── Panel 0: Situación ───────────────
    ax_sit = fig.add_subplot(gs[0, 0])
    extent_map = [0, MAP_W, 0, MAP_H]
    ax_sit.imshow(grid, origin='lower', extent=extent_map,
                  cmap='Greys', vmin=0, vmax=1, alpha=0.85)
    ax_sit.annotate("", xy=(true_x, true_y), xytext=(t0_x, t0_y),
                    arrowprops=dict(arrowstyle="-|>", color='gray',
                                    lw=2, mutation_scale=16))
    draw_robot(ax_sit, t0_x,   t0_y,   t0_yaw,   '#f39c12', size=0.13, zorder=10)
    draw_robot(ax_sit, true_x, true_y, true_yaw,  '#2ecc71', size=0.13, zorder=11)
    draw_robot(ax_sit, odom_x, odom_y, odom_yaw,  '#e74c3c', size=0.10, alpha=0.7, zorder=10)
    # Ventana de búsqueda en XY
    import matplotlib.patches as mpatches
    rect = mpatches.Rectangle(
        (odom_x - lin_w, odom_y - lin_w), 2*lin_w, 2*lin_w,
        linewidth=1.5, edgecolor='orange', facecolor='orange', alpha=0.15,
        label=f'Ventana XY ±{lin_w*100:.0f}cm'
    )
    ax_sit.add_patch(rect)
    ax_sit.set_title("Situación\nNaranja=T0  Verde=real  Rojo=odom\nRecuadro=ventana búsqueda", fontsize=9)
    ax_sit.set_xlim(0.5, 3.5); ax_sit.set_ylim(0.5, 3.5)
    ax_sit.set_xlabel("X (m)", fontsize=8); ax_sit.set_ylabel("Y (m)", fontsize=8)
    ax_sit.legend(fontsize=7); ax_sit.grid(True, alpha=0.2)

    # ── Panel 1: Heatmap X vs Y ──────────
    ax_xy = fig.add_subplot(gs[0, 1])
    im1 = ax_xy.imshow(
        proj_xy * 100, origin='lower',
        extent=[x_vals[0], x_vals[-1], y_vals[0], y_vals[-1]],
        cmap='RdYlGn', vmin=0, vmax=100, aspect='auto'
    )
    plt.colorbar(im1, ax=ax_xy, label='Score (%)')
    ax_xy.plot(odom_x,  odom_y,  'rv', markersize=10, label='Odometría', zorder=5)
    ax_xy.plot(true_x,  true_y,  'g*', markersize=14, label='Pose real', zorder=6)
    ax_xy.plot(best_x,  best_y,  'b^', markersize=10, label='Ganador',   zorder=7)
    ax_xy.set_title("Vista 1: X vs Y\n(máximo sobre todos los yaw)", fontsize=10)
    ax_xy.set_xlabel("X candidato (m)", fontsize=9)
    ax_xy.set_ylabel("Y candidato (m)", fontsize=9)
    ax_xy.legend(fontsize=7); ax_xy.grid(True, alpha=0.2)

    # ── Panel 2: Heatmap X vs yaw ────────
    ax_xyaw = fig.add_subplot(gs[0, 2])
    im2 = ax_xyaw.imshow(
        proj_xyaw * 100, origin='lower',
        extent=[x_vals[0], x_vals[-1],
                np.rad2deg(yaw_vals[0]), np.rad2deg(yaw_vals[-1])],
        cmap='RdYlGn', vmin=0, vmax=100, aspect='auto'
    )
    plt.colorbar(im2, ax=ax_xyaw, label='Score (%)')
    ax_xyaw.plot(odom_x,  np.rad2deg(odom_yaw), 'rv', markersize=10, label='Odometría', zorder=5)
    ax_xyaw.plot(true_x,  np.rad2deg(true_yaw), 'g*', markersize=14, label='Pose real', zorder=6)
    ax_xyaw.plot(best_x,  np.rad2deg(best_yaw), 'b^', markersize=10, label='Ganador',   zorder=7)
    ax_xyaw.set_title("Vista 2: X vs yaw\n(máximo sobre todos los Y)", fontsize=10)
    ax_xyaw.set_xlabel("X candidato (m)", fontsize=9)
    ax_xyaw.set_ylabel("yaw candidato (°)", fontsize=9)
    ax_xyaw.legend(fontsize=7); ax_xyaw.grid(True, alpha=0.2)

    # ── Panel 3: Heatmap Y vs yaw ────────
    ax_yyaw = fig.add_subplot(gs[1, 0])
    im3 = ax_yyaw.imshow(
        proj_yyaw * 100, origin='lower',
        extent=[y_vals[0], y_vals[-1],
                np.rad2deg(yaw_vals[0]), np.rad2deg(yaw_vals[-1])],
        cmap='RdYlGn', vmin=0, vmax=100, aspect='auto'
    )
    plt.colorbar(im3, ax=ax_yyaw, label='Score (%)')
    ax_yyaw.plot(odom_y,  np.rad2deg(odom_yaw), 'rv', markersize=10, label='Odometría', zorder=5)
    ax_yyaw.plot(true_y,  np.rad2deg(true_yaw), 'g*', markersize=14, label='Pose real', zorder=6)
    ax_yyaw.plot(best_y,  np.rad2deg(best_yaw), 'b^', markersize=10, label='Ganador',   zorder=7)
    ax_yyaw.set_title("Vista 3: Y vs yaw\n(máximo sobre todos los X)", fontsize=10)
    ax_yyaw.set_xlabel("Y candidato (m)", fontsize=9)
    ax_yyaw.set_ylabel("yaw candidato (°)", fontsize=9)
    ax_yyaw.legend(fontsize=7); ax_yyaw.grid(True, alpha=0.2)

    # ── Panel 4: Scan odometría vs corregida ──
    ax_comp = fig.add_subplot(gs[1, 1])
    ax_comp.imshow(grid, origin='lower', extent=extent_map,
                   cmap='Greys', vmin=0, vmax=1, alpha=0.85)
    _, hits_o, score_o = project_and_score(
        grid, scan_t1, true_x, true_y, true_yaw,
        odom_x, odom_y, odom_yaw)
    _, hits_b, score_b = project_and_score(
        grid, scan_t1, true_x, true_y, true_yaw,
        best_x, best_y, best_yaw)
    draw_robot(ax_comp, odom_x, odom_y, odom_yaw, '#e74c3c', size=0.13, zorder=10)
    draw_robot(ax_comp, best_x, best_y, best_yaw, '#3498db', size=0.13, zorder=11)
    draw_robot(ax_comp, true_x, true_y, true_yaw, '#2ecc71', size=0.10, alpha=0.5, zorder=9)
    ax_comp.set_title(f"Rojo=odom ({score_o*100:.1f}%)  Azul=corregida ({score_b*100:.1f}%)\n"
                      f"Verde=pose real (referencia)", fontsize=9)
    ax_comp.set_xlim(0.5, 3.5); ax_comp.set_ylim(0.5, 3.5)
    ax_comp.set_xlabel("X (m)", fontsize=8); ax_comp.set_ylabel("Y (m)", fontsize=8)
    ax_comp.grid(True, alpha=0.2)

    # ── Panel 5: Resumen ─────────────────
    ax_sum = fig.add_subplot(gs[1, 2])
    ax_sum.axis('off')
    ax_sum.text(0.05, 0.95,
        "¿Cómo leer las 3 vistas?\n\n"
        "Cada vista colapsa una dimensión\n"
        "tomando el MÁXIMO score:\n\n"
        "  Vista X vs Y:\n"
        "    'En qué posición XY hay mejor\n"
        "     coincidencia (en cualquier yaw)'\n\n"
        "  Vista X vs yaw:\n"
        "    'En qué combinación de X y ángulo\n"
        "     hay mejor coincidencia (en cualquier Y)'\n\n"
        "  Vista Y vs yaw:\n"
        "    'En qué combinación de Y y ángulo\n"
        "     hay mejor coincidencia (en cualquier X)'\n\n"
        "Si el pico aparece en el mismo punto\n"
        "en las 3 vistas → match inequívoco.\n"
        "Si hay múltiples picos → ambiente\n"
        "ambiguo (pasillos, simetría).",
        transform=ax_sum.transAxes, fontsize=10,
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='#ecf0f1', alpha=0.8))

    plt.savefig("/tmp/scan_matcher_3d.png", dpi=120, bbox_inches='tight')
    print("Imagen guardada en: /tmp/scan_matcher_3d.png")
    plt.show()

if __name__ == "__main__":
    main()
