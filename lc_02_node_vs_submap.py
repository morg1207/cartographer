#!/usr/bin/env python3
"""
Loop Closure — Script 2: Comparación Nodo vs Submap

¿Qué muestra?
  Cuando el robot vuelve a una zona ya mapeada, Cartographer compara
  el scan del nodo actual contra el submap cerrado de esa zona.

  Esto es igual al scan matcher (Script 1-4) PERO:
    - Antes: comparaba nodo vs submap ACTUAL (local SLAM, en tiempo real)
    - Ahora: compara nodo vs submap ANTIGUO CERRADO (loop closure, global)

  La diferencia clave:
    - Local SLAM:    ventana pequeña (±10cm, ±10°) → corrección fina
    - Loop Closure:  búsqueda exhaustiva en área grande → detectar que
                     "este lugar ya lo vi antes"

  Panel 1: Submap cerrado (zona A, mapeada al inicio)
  Panel 2: Nodo actual con drift (robot cree estar en posición errónea)
  Panel 3: Búsqueda exhaustiva — heatmap de scores en área grande
  Panel 4: Resultado — scan proyectado en pose corregida vs pose con drift

Ejecutar:
  python3 lc_02_node_vs_submap.py
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

np.random.seed(7)

# ─────────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────────
RESOLUTION = 0.05
MAP_W, MAP_H = 6.0, 5.0
NX = int(MAP_W / RESOLUTION)
NY = int(MAP_H / RESOLUTION)

HIT_PROBABILITY  = 0.55
MISS_PROBABILITY = 0.49
LOG_HIT  = np.log(HIT_PROBABILITY  / (1 - HIT_PROBABILITY))
LOG_MISS = np.log(MISS_PROBABILITY / (1 - MISS_PROBABILITY))

MIN_SCORE = 0.65

# ─────────────────────────────────────────
# MUNDO
# ─────────────────────────────────────────
def create_world():
    grid = np.zeros((NY, NX))
    def wall(x0, y0, x1, y1):
        steps = int(np.hypot(x1-x0, y1-y0) / (RESOLUTION/2))
        for i in range(steps+1):
            t = i / max(steps, 1)
            gx = int((x0+t*(x1-x0))/RESOLUTION)
            gy = int((y0+t*(y1-y0))/RESOLUTION)
            for dx in [-1,0,1]:
                for dy in [-1,0,1]:
                    nx_, ny_ = gx+dx, gy+dy
                    if 0<=nx_<NX and 0<=ny_<NY:
                        grid[ny_, nx_] = 1.0
    wall(0.2, 0.2, 5.8, 0.2)
    wall(0.2, 4.8, 5.8, 4.8)
    wall(0.2, 0.2, 0.2, 4.8)
    wall(5.8, 0.2, 5.8, 4.8)
    wall(2.0, 0.2, 2.0, 2.5)
    wall(2.0, 2.5, 4.0, 2.5)
    wall(4.0, 2.5, 4.0, 4.8)
    return grid

# ─────────────────────────────────────────
# LIDAR
# ─────────────────────────────────────────
def simulate_lidar(world, rx, ry, ryaw, n_rays=72, max_range=4.0):
    angles = np.linspace(0, 2*np.pi, n_rays, endpoint=False)
    rays, pts = [], []
    for a in angles:
        wa = ryaw + a
        dx, dy = np.cos(wa), np.sin(wa)
        ex, ey, hit = rx+max_range*dx, ry+max_range*dy, False
        for dist in np.arange(0.1, max_range, RESOLUTION/2):
            wx, wy = rx+dist*dx, ry+dist*dy
            gx, gy = int(wx/RESOLUTION), int(wy/RESOLUTION)
            if not (0<=gx<NX and 0<=gy<NY): ex,ey=wx,wy; break
            if world[gy,gx] > 0.5: ex,ey,hit=wx,wy,True; break
        rays.append((ex, ey, hit))
        if hit:
            pts.append((ex, ey))
    return rays, np.array(pts) if pts else np.zeros((0,2))

# ─────────────────────────────────────────
# CONSTRUIR SUBMAP
# ─────────────────────────────────────────
def build_submap(world, poses):
    log_odds = np.zeros((NY, NX))
    for rx, ry, ryaw in poses:
        rays, _ = simulate_lidar(world, rx, ry, ryaw)
        for ex, ey, hit in rays:
            dist = np.hypot(ex-rx, ey-ry)
            if dist < 0.01: continue
            ddx = (ex-rx)/dist; ddy = (ey-ry)/dist
            for d in np.arange(0.1, dist-RESOLUTION, RESOLUTION):
                gx = int((rx+d*ddx)/RESOLUTION)
                gy = int((ry+d*ddy)/RESOLUTION)
                if 0<=gx<NX and 0<=gy<NY:
                    log_odds[gy,gx] += LOG_MISS
            if hit:
                gx = int(ex/RESOLUTION); gy = int(ey/RESOLUTION)
                if 0<=gx<NX and 0<=gy<NY:
                    log_odds[gy,gx] += LOG_HIT
    np.clip(log_odds, -10, 10, out=log_odds)
    return log_odds

def submap_to_img(log_odds):
    img = np.full((NY, NX, 3), 0.5)
    prob = 1.0 / (1.0 + np.exp(-log_odds))
    mask_free = (prob < 0.4) & (np.abs(log_odds) > 0.01)
    mask_occ  = (prob > 0.6) & (np.abs(log_odds) > 0.01)
    img[mask_free] = [0.95, 0.95, 0.95]
    img[mask_occ]  = [0.15, 0.15, 0.15]
    return img

# ─────────────────────────────────────────
# SCORE
# ─────────────────────────────────────────
def compute_score(log_odds, scan_pts, cap_x, cap_y, cap_yaw,
                  test_x, test_y, test_yaw):
    if len(scan_pts) == 0: return 0.0
    prob = 1.0 / (1.0 + np.exp(-log_odds))
    cos_c, sin_c = np.cos(-cap_yaw), np.sin(-cap_yaw)
    rel = scan_pts - np.array([cap_x, cap_y])
    lx = cos_c*rel[:,0] - sin_c*rel[:,1]
    ly = sin_c*rel[:,0] + cos_c*rel[:,1]
    cos_p, sin_p = np.cos(test_yaw), np.sin(test_yaw)
    px = test_x + cos_p*lx - sin_p*ly
    py = test_y + sin_p*lx + cos_p*ly
    hits = sum(1 for x,y in zip(px,py)
               if 0<=int(x/RESOLUTION)<NX and 0<=int(y/RESOLUTION)<NY
               and prob[int(y/RESOLUTION), int(x/RESOLUTION)] > 0.6)
    return hits / len(scan_pts)

def project_scan(scan_pts, cap_x, cap_y, cap_yaw, test_x, test_y, test_yaw):
    if len(scan_pts) == 0: return np.zeros((0,2))
    cos_c, sin_c = np.cos(-cap_yaw), np.sin(-cap_yaw)
    rel = scan_pts - np.array([cap_x, cap_y])
    lx = cos_c*rel[:,0] - sin_c*rel[:,1]
    ly = sin_c*rel[:,0] + cos_c*rel[:,1]
    cos_p, sin_p = np.cos(test_yaw), np.sin(test_yaw)
    px = test_x + cos_p*lx - sin_p*ly
    py = test_y + sin_p*lx + cos_p*ly
    return np.column_stack([px, py])

# ─────────────────────────────────────────
# ROBOT
# ─────────────────────────────────────────
def draw_robot(ax, x, y, yaw, color, size=0.18, alpha=1.0, zorder=10):
    vl = np.array([[size,0],[-size*.6,size*.5],[-size*.6,-size*.5]])
    R  = np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
    v  = (R @ vl.T).T + [x, y]
    ax.add_patch(plt.Polygon(v, facecolor=color, edgecolor='black',
                              lw=1.2, alpha=alpha, zorder=zorder))
    ax.plot([x, x+size*1.4*np.cos(yaw)],[y, y+size*1.4*np.sin(yaw)],
            'k-', lw=1.5, alpha=alpha, zorder=zorder+1)

# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
def main():
    world = create_world()
    extent = [0, MAP_W, 0, MAP_H]

    # ── Zona A: donde se construyó el submap ──────────────
    # Robot mapea la zona inferior izquierda al inicio
    submap_poses = [(x, 0.8, 0.0) for x in np.arange(0.5, 1.9, 0.12)]
    submap_poses += [(1.8, y, np.pi/2) for y in np.arange(0.8, 2.4, 0.12)]
    submap_poses += [(x, 2.3, np.pi) for x in np.arange(1.8, 0.4, -0.12)]
    log_odds = build_submap(world, submap_poses)

    # ── Nodo de loop closure ──────────────────────────────
    # Pose REAL: el robot volvió a (0.9, 1.5) mirando a 0°
    true_x, true_y, true_yaw = 0.9, 1.5, np.deg2rad(5)

    # Pose con DRIFT: la odometría acumuló error
    drift_x   =  0.28   # +28cm en X
    drift_y   = -0.18   # -18cm en Y
    drift_yaw =  np.deg2rad(12)  # +12° en yaw
    odom_x    = true_x + drift_x
    odom_y    = true_y + drift_y
    odom_yaw  = true_yaw + drift_yaw

    # Scan capturado desde la pose REAL
    _, scan_pts = simulate_lidar(world, true_x, true_y, true_yaw, n_rays=72)

    # ── Búsqueda exhaustiva (loop closure) ───────────────
    # Ventana grande — no sabemos exactamente dónde está el robot
    search_x    = np.arange(odom_x - 0.5, odom_x + 0.5, RESOLUTION*2)
    search_yaw  = np.arange(odom_yaw - np.deg2rad(20),
                             odom_yaw + np.deg2rad(20),
                             np.deg2rad(2))

    print(f"\nBúsqueda loop closure:")
    print(f"  Ventana X:   ±50cm  → {len(search_x)} valores")
    print(f"  Ventana yaw: ±20°   → {len(search_yaw)} valores")
    print(f"  Total candidatos: {len(search_x)*len(search_yaw)}")
    print(f"  Calculando scores...")

    heatmap = np.zeros((len(search_yaw), len(search_x)))
    for iy, yaw in enumerate(search_yaw):
        for ix, x in enumerate(search_x):
            heatmap[iy, ix] = compute_score(
                log_odds, scan_pts,
                true_x, true_y, true_yaw,
                x, odom_y, yaw)

    best_flat = np.argmax(heatmap)
    best_iy, best_ix = np.unravel_index(best_flat, heatmap.shape)
    best_x   = search_x[best_ix]
    best_yaw = search_yaw[best_iy]
    best_score = heatmap[best_iy, best_ix]
    odom_score = compute_score(log_odds, scan_pts,
                               true_x, true_y, true_yaw,
                               odom_x, odom_y, odom_yaw)

    print(f"\n{'='*55}")
    print("RESULTADO LOOP CLOSURE")
    print(f"{'='*55}")
    print(f"  Pose real:      x={true_x:.2f}  y={true_y:.2f}  yaw={np.rad2deg(true_yaw):.1f}°")
    print(f"  Pose con drift: x={odom_x:.2f}  y={odom_y:.2f}  yaw={np.rad2deg(odom_yaw):.1f}°  score={odom_score*100:.1f}%")
    print(f"  Pose corregida: x={best_x:.2f}  y={odom_y:.2f}  yaw={np.rad2deg(best_yaw):.1f}°  score={best_score*100:.1f}%")
    print(f"  Constraint {'ACEPTADA ✓' if best_score >= MIN_SCORE else 'RECHAZADA ✗'}")
    print(f"{'='*55}")

    # ── FIGURA ───────────────────────────
    fig = plt.figure(figsize=(20, 13))
    fig.suptitle(
        "Loop Closure — Paso 2: Comparación Nodo vs Submap Cerrado\n"
        "Diferencia con local SLAM: ventana de búsqueda GRANDE — "
        "el robot no sabe exactamente dónde está",
        fontsize=13, fontweight='bold', y=0.99
    )
    gs = GridSpec(2, 2, figure=fig,
                  top=0.91, bottom=0.06,
                  hspace=0.48, wspace=0.28)

    # ── Panel 1: Submap cerrado ──────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(submap_to_img(log_odds), origin='lower',
               extent=extent, aspect='auto')
    # Trayectoria de construcción del submap
    spx = [p[0] for p in submap_poses]
    spy = [p[1] for p in submap_poses]
    ax1.plot(spx, spy, '-', color='#9b59b6', lw=1.5, alpha=0.7,
             label='Trayectoria de construcción')
    ax1.scatter(spx, spy, s=12, color='#9b59b6', alpha=0.6, zorder=4)
    ax1.set_title("1. Submap cerrado\n"
                  "(construido al inicio del recorrido — ahora congelado)",
                  fontsize=10)
    ax1.set_xlim(0, MAP_W); ax1.set_ylim(0, MAP_H)
    ax1.set_xlabel("X (m)", fontsize=9); ax1.set_ylabel("Y (m)", fontsize=9)
    ax1.legend(fontsize=8); ax1.grid(True, alpha=0.2)

    # ── Panel 2: Nodo con drift ──────────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(submap_to_img(log_odds), origin='lower',
               extent=extent, aspect='auto')

    # Scan proyectado desde pose real (lo que captó el sensor)
    ax2.scatter(scan_pts[:,0], scan_pts[:,1], s=10, color='#27ae60',
                alpha=0.7, zorder=5, label='Scan real (lo que captó el LiDAR)')

    # Scan proyectado desde pose con drift (lo que cree la odometría)
    proj_odom = project_scan(scan_pts, true_x, true_y, true_yaw,
                              odom_x, odom_y, odom_yaw)
    if len(proj_odom):
        ax2.scatter(proj_odom[:,0], proj_odom[:,1], s=10, color='#e74c3c',
                    alpha=0.7, zorder=5, label=f'Scan con drift (score={odom_score*100:.1f}%)')

    draw_robot(ax2, true_x, true_y, true_yaw, '#27ae60', zorder=8)
    draw_robot(ax2, odom_x, odom_y, odom_yaw, '#e74c3c',
               size=0.14, alpha=0.8, zorder=7)

    # Flecha de drift
    ax2.annotate("",
        xy=(odom_x, odom_y), xytext=(true_x, true_y),
        arrowprops=dict(arrowstyle="-|>", color='#e67e22',
                        lw=2, mutation_scale=16), zorder=9)
    ax2.text((true_x+odom_x)/2 + 0.05, (true_y+odom_y)/2 + 0.08,
             f"Drift: Δx={drift_x*100:.0f}cm\nΔy={drift_y*100:.0f}cm\nΔyaw={np.rad2deg(drift_yaw):.0f}°",
             fontsize=8, color='#e67e22', fontweight='bold',
             bbox=dict(facecolor='white', alpha=0.8, boxstyle='round,pad=0.2'))

    ax2.set_title("2. Nodo de loop closure\n"
                  "Verde=pose real  Rojo=pose con drift  Naranja=error acumulado",
                  fontsize=10)
    ax2.set_xlim(0, MAP_W); ax2.set_ylim(0, MAP_H)
    ax2.set_xlabel("X (m)", fontsize=9); ax2.set_ylabel("Y (m)", fontsize=9)
    ax2.legend(fontsize=8, loc='upper right'); ax2.grid(True, alpha=0.2)

    # ── Panel 3: Heatmap búsqueda ────────
    ax3 = fig.add_subplot(gs[1, 0])
    im = ax3.imshow(
        heatmap * 100, origin='lower',
        extent=[search_x[0], search_x[-1],
                np.rad2deg(search_yaw[0]), np.rad2deg(search_yaw[-1])],
        cmap='RdYlGn', vmin=0, vmax=100, aspect='auto'
    )
    plt.colorbar(im, ax=ax3, label='Score (%)')

    ax3.axhline(np.rad2deg(odom_yaw),  color='#e74c3c', lw=1.5, ls='--', alpha=0.7)
    ax3.axvline(odom_x,                color='#e74c3c', lw=1.5, ls='--', alpha=0.7)
    ax3.axhline(np.rad2deg(true_yaw),  color='#27ae60', lw=1.5, ls='--', alpha=0.7)
    ax3.axvline(true_x,                color='#27ae60', lw=1.5, ls='--', alpha=0.7)

    ax3.plot(odom_x,  np.rad2deg(odom_yaw),  'rv', markersize=12,
             label=f'Odometría (score={odom_score*100:.1f}%)', zorder=6)
    ax3.plot(true_x,  np.rad2deg(true_yaw),  'g*', markersize=14,
             label='Pose real', zorder=7)
    ax3.plot(best_x,  np.rad2deg(best_yaw),  'b^', markersize=12,
             label=f'Mejor match (score={best_score*100:.1f}%)', zorder=8)

    # Línea del umbral min_score
    ax3.text(search_x[-1]-0.02, np.rad2deg(search_yaw[-1])-1,
             f'min_score={MIN_SCORE*100:.0f}%',
             ha='right', va='top', fontsize=8,
             color='#27ae60' if best_score >= MIN_SCORE else '#e74c3c',
             bbox=dict(facecolor='white', alpha=0.8, boxstyle='round,pad=0.2'))

    ax3.set_title(f"3. Heatmap de búsqueda (X vs yaw)\n"
                  f"Ventana grande: ±50cm, ±20° — "
                  f"{'constraint ACEPTADA ✓' if best_score >= MIN_SCORE else 'constraint RECHAZADA ✗'}",
                  fontsize=10,
                  color='#27ae60' if best_score >= MIN_SCORE else '#e74c3c')
    ax3.set_xlabel("X candidato (m)", fontsize=9)
    ax3.set_ylabel("yaw candidato (°)", fontsize=9)
    ax3.legend(fontsize=8); ax3.grid(True, alpha=0.2)

    # ── Panel 4: Scan corregido vs drift ─
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.imshow(submap_to_img(log_odds), origin='lower',
               extent=extent, aspect='auto')

    # Scan con drift
    if len(proj_odom):
        for pt in proj_odom:
            ax4.plot([odom_x, pt[0]], [odom_y, pt[1]],
                     color='#e74c3c', lw=0.5, alpha=0.25)
        ax4.scatter(proj_odom[:,0], proj_odom[:,1], s=12,
                    color='#e74c3c', alpha=0.6, zorder=5,
                    label=f'Scan con drift  score={odom_score*100:.1f}%')

    # Scan corregido
    proj_best = project_scan(scan_pts, true_x, true_y, true_yaw,
                              best_x, odom_y, best_yaw)
    if len(proj_best):
        for pt in proj_best:
            ax4.plot([best_x, pt[0]], [odom_y, pt[1]],
                     color='#3498db', lw=0.5, alpha=0.25)
        ax4.scatter(proj_best[:,0], proj_best[:,1], s=12,
                    color='#3498db', alpha=0.8, zorder=6,
                    label=f'Scan corregido  score={best_score*100:.1f}%')

    draw_robot(ax4, odom_x, odom_y, odom_yaw, '#e74c3c',
               size=0.14, alpha=0.7, zorder=7)
    draw_robot(ax4, best_x, odom_y, best_yaw, '#3498db', zorder=9)
    draw_robot(ax4, true_x, true_y, true_yaw, '#27ae60',
               size=0.10, alpha=0.5, zorder=8)

    ax4.set_title("4. Resultado: scan proyectado en pose corregida\n"
                  "Rojo=drift  Azul=corregida  Verde=real (referencia)",
                  fontsize=10)
    ax4.set_xlim(0, MAP_W); ax4.set_ylim(0, MAP_H)
    ax4.set_xlabel("X (m)", fontsize=9); ax4.set_ylabel("Y (m)", fontsize=9)
    ax4.legend(fontsize=8, loc='upper right'); ax4.grid(True, alpha=0.2)

    plt.savefig("/tmp/lc_02_node_vs_submap.png", dpi=120, bbox_inches='tight')
    print("\nImagen guardada en: /tmp/lc_02_node_vs_submap.png")
    plt.show()


if __name__ == "__main__":
    main()
