#!/usr/bin/env python3
"""
Loop Closure — Demostración

¿Qué muestra este script?
  El robot recorre un circuito completo. La odometría acumula drift
  (error creciente). Al final del circuito el robot vuelve a zona ya
  mapeada → loop closure detectado → toda la trayectoria se corrige.

  Panel 1: Trayectoria con drift acumulado (antes del loop closure)
  Panel 2: Submaps cerrados + nodo candidato al loop closure
  Panel 3: Score del nodo vs cada submap (constraint detectada)
  Panel 4: Trayectoria corregida después del pose graph optimization

Parámetros clave:
  min_score = 0.65  → umbral para aceptar una constraint
  optimize_every_n_nodes = 90

Ejecutar:
  python3 loop_closure_demo.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

# ─────────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────────
RESOLUTION       = 0.05
MAP_W, MAP_H     = 7.0, 6.0
NX = int(MAP_W / RESOLUTION)
NY = int(MAP_H / RESOLUTION)

HIT_PROBABILITY  = 0.55
MISS_PROBABILITY = 0.49
LOG_HIT  = np.log(HIT_PROBABILITY  / (1 - HIT_PROBABILITY))
LOG_MISS = np.log(MISS_PROBABILITY / (1 - MISS_PROBABILITY))

MIN_SCORE        = 0.65   # POSE_GRAPH.constraint_builder.min_score
NODES_PER_SUBMAP = 40     # submaps más pequeños para la demo

# ─────────────────────────────────────────
# MUNDO REAL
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
                    if 0 <= nx_ < NX and 0 <= ny_ < NY:
                        grid[ny_, nx_] = 1.0
    # Paredes exteriores
    wall(0.2, 0.2, 6.8, 0.2)
    wall(0.2, 5.8, 6.8, 5.8)
    wall(0.2, 0.2, 0.2, 5.8)
    wall(6.8, 0.2, 6.8, 5.8)
    # Obstáculos interiores
    wall(2.0, 0.2, 2.0, 3.5)
    wall(4.0, 2.5, 4.0, 5.8)
    wall(2.0, 3.5, 4.0, 3.5)
    return grid

# ─────────────────────────────────────────
# LIDAR
# ─────────────────────────────────────────
def simulate_lidar(world, rx, ry, ryaw, n_rays=72, max_range=4.0):
    angles = np.linspace(0, 2*np.pi, n_rays, endpoint=False)
    rays = []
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
    return rays

# ─────────────────────────────────────────
# SUBMAP
# ─────────────────────────────────────────
def create_submap():
    return np.zeros((NY, NX))

def update_submap(log_odds, rx, ry, rays):
    for ex, ey, hit in rays:
        dist = np.hypot(ex-rx, ey-ry)
        if dist < 0.01: continue
        dx = (ex-rx)/dist; dy = (ey-ry)/dist
        for d in np.arange(0.1, dist-RESOLUTION, RESOLUTION):
            gx,gy = int((rx+d*dx)/RESOLUTION), int((ry+d*dy)/RESOLUTION)
            if 0<=gx<NX and 0<=gy<NY:
                log_odds[gy,gx] += LOG_MISS
        if hit:
            gx,gy = int(ex/RESOLUTION), int(ey/RESOLUTION)
            if 0<=gx<NX and 0<=gy<NY:
                log_odds[gy,gx] += LOG_HIT
    np.clip(log_odds, -10, 10, out=log_odds)

def submap_to_img(log_odds):
    img = np.full((NY, NX, 3), 0.5)
    prob = 1.0 / (1.0 + np.exp(-log_odds))
    mask_free = (prob < 0.4) & (np.abs(log_odds) > 0.01)
    mask_occ  = (prob > 0.6) & (np.abs(log_odds) > 0.01)
    img[mask_free] = [0.95, 0.95, 0.95]
    img[mask_occ]  = [0.15, 0.15, 0.15]
    return img

# ─────────────────────────────────────────
# SCORE: nodo vs submap
# ─────────────────────────────────────────
def score_node_vs_submap(log_odds, scan_pts_world, node_x, node_y, node_yaw,
                          test_x, test_y, test_yaw):
    """Proyecta el scan del nodo en test_pose y mide hits en el submap."""
    if len(scan_pts_world) == 0: return 0.0
    prob = 1.0 / (1.0 + np.exp(-log_odds))
    cos_c, sin_c = np.cos(-node_yaw), np.sin(-node_yaw)
    rel = scan_pts_world - np.array([node_x, node_y])
    lx = cos_c*rel[:,0] - sin_c*rel[:,1]
    ly = sin_c*rel[:,0] + cos_c*rel[:,1]
    cos_p, sin_p = np.cos(test_yaw), np.sin(test_yaw)
    px = test_x + cos_p*lx - sin_p*ly
    py = test_y + sin_p*lx + cos_p*ly
    hits = 0
    for x,y in zip(px,py):
        gx,gy = int(x/RESOLUTION), int(y/RESOLUTION)
        if 0<=gx<NX and 0<=gy<NY and prob[gy,gx]>0.6:
            hits += 1
    return hits / len(scan_pts_world)

# ─────────────────────────────────────────
# TRAYECTORIA CON DRIFT
# ─────────────────────────────────────────
def generate_circuit(n_nodes, drift_per_node=0.003):
    """
    Circuito rectangular. Añade drift acumulativo a la odometría.
    Retorna: true_poses, odom_poses
    """
    # Waypoints del circuito real
    wpts = [
        (0.5, 0.5), (1.8, 0.5), (1.8, 1.5), (1.8, 3.0),
        (1.8, 4.5), (3.0, 4.5), (5.5, 4.5), (5.5, 3.0),
        (5.5, 1.5), (5.5, 0.5), (3.0, 0.5), (0.5, 0.5),
    ]
    # Interpolar n_nodes sobre el circuito
    true_poses, odom_poses = [], []
    drift_x, drift_y, drift_yaw = 0.0, 0.0, 0.0
    seg_total = sum(np.hypot(wpts[i+1][0]-wpts[i][0],
                             wpts[i+1][1]-wpts[i][1])
                    for i in range(len(wpts)-1))
    step = seg_total / n_nodes

    dist_acc = 0.0
    seg_i = 0
    d_in_seg = 0.0

    for _ in range(n_nodes):
        # Pose real
        x0,y0 = wpts[seg_i]
        x1,y1 = wpts[seg_i+1]
        seg_len = np.hypot(x1-x0, y1-y0)
        t = d_in_seg / seg_len if seg_len > 0 else 0
        rx = x0 + t*(x1-x0)
        ry = y0 + t*(y1-y0)
        ryaw = np.arctan2(y1-y0, x1-x0)
        true_poses.append((rx, ry, ryaw))

        # Pose odometría = pose real + drift acumulado
        drift_x   += np.random.normal(0, drift_per_node * 0.3)
        drift_y   += np.random.normal(0, drift_per_node * 0.3)
        drift_yaw += np.random.normal(0, drift_per_node * 0.05)
        odom_poses.append((rx + drift_x, ry + drift_y, ryaw + drift_yaw))

        # Avanzar
        d_in_seg += step
        while seg_i < len(wpts)-2 and d_in_seg >= seg_len:
            d_in_seg -= seg_len
            seg_i += 1
            x0,y0 = wpts[seg_i]
            x1,y1 = wpts[seg_i+1]
            seg_len = np.hypot(x1-x0, y1-y0)

    return true_poses, odom_poses

# ─────────────────────────────────────────
# DIBUJAR ROBOT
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
    np.random.seed(42)
    world = create_world()

    N_NODES = 120
    true_poses, odom_poses = generate_circuit(N_NODES)

    # ── Construir submaps ────────────────
    submaps = []       # lista de (log_odds, center_x, center_y, node_indices)
    current_log = create_submap()
    current_nodes = []
    scan_pts_list = []   # scan world-pts por cada nodo (pose real)

    for i, (rx, ry, ryaw) in enumerate(true_poses):
        rays = simulate_lidar(world, rx, ry, ryaw)
        update_submap(current_log, rx, ry, rays)
        pts = np.array([(ex,ey) for ex,ey,hit in rays if hit])
        scan_pts_list.append(pts)
        current_nodes.append(i)

        if len(current_nodes) >= NODES_PER_SUBMAP:
            cx = np.mean([true_poses[j][0] for j in current_nodes])
            cy = np.mean([true_poses[j][1] for j in current_nodes])
            submaps.append({
                'log_odds': current_log.copy(),
                'center':   (cx, cy),
                'nodes':    current_nodes.copy(),
                'id':       len(submaps),
            })
            current_log = create_submap()
            current_nodes = []

    # ── Calcular scores del último nodo vs todos los submaps ──
    lc_node_idx = N_NODES - 1
    lc_rx, lc_ry, lc_ryaw = true_poses[lc_node_idx]
    lc_pts = scan_pts_list[lc_node_idx]

    scores = []
    for sm in submaps:
        s = score_node_vs_submap(
            sm['log_odds'], lc_pts,
            lc_rx, lc_ry, lc_ryaw,
            lc_rx, lc_ry, lc_ryaw
        )
        scores.append(s)

    # ── Simular corrección del pose graph ────────────────────
    # El error de drift se corrige linealmente desde el nodo de loop closure
    corrected_poses = []
    lc_drift_x = odom_poses[lc_node_idx][0] - true_poses[lc_node_idx][0]
    lc_drift_y = odom_poses[lc_node_idx][1] - true_poses[lc_node_idx][1]
    for i, (ox, oy, oyaw) in enumerate(odom_poses):
        alpha_c = i / N_NODES
        cx = ox - alpha_c * lc_drift_x
        cy = oy - alpha_c * lc_drift_y
        corrected_poses.append((cx, cy, oyaw))

    # ────────────────────────────────────
    # FIGURA
    # ────────────────────────────────────
    fig = plt.figure(figsize=(20, 13))
    fig.suptitle(
        "Loop Closure — Detección y Corrección de la Trayectoria\n"
        f"min_score={MIN_SCORE}  |  {len(submaps)} submaps cerrados  |  "
        f"{N_NODES} nodos totales",
        fontsize=13, fontweight='bold', y=0.98
    )
    gs = GridSpec(2, 2, figure=fig,
                  top=0.92, bottom=0.06,
                  hspace=0.38, wspace=0.28)

    extent = [0, MAP_W, 0, MAP_H]

    # ── Panel 1: Trayectoria con drift ───
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(submap_to_img(submaps[-1]['log_odds']),
               origin='lower', extent=extent, aspect='auto')
    # Trayectoria real
    tx = [p[0] for p in true_poses]
    ty = [p[1] for p in true_poses]
    ax1.plot(tx, ty, '-', color='#27ae60', lw=2, label='Trayectoria real', zorder=4)
    # Trayectoria con drift (odometría)
    ox = [p[0] for p in odom_poses]
    oy = [p[1] for p in odom_poses]
    ax1.plot(ox, oy, '--', color='#e74c3c', lw=2,
             label='Odometría (con drift)', zorder=4)
    # Flechas de drift en algunos puntos
    for i in range(0, N_NODES, 20):
        ax1.annotate("", xy=(ox[i], oy[i]), xytext=(tx[i], ty[i]),
                     arrowprops=dict(arrowstyle="-|>", color='#e67e22',
                                     lw=1, mutation_scale=10))
    draw_robot(ax1, tx[-1], ty[-1], true_poses[-1][2], '#27ae60', zorder=8)
    draw_robot(ax1, ox[-1], oy[-1], odom_poses[-1][2], '#e74c3c',
               size=0.14, alpha=0.7, zorder=7)
    ax1.set_title("1. Drift acumulado de odometría\nVerde=real  Rojo=odometría  Naranja=error",
                  fontsize=10)
    ax1.set_xlim(0, MAP_W); ax1.set_ylim(0, MAP_H)
    ax1.set_xlabel("X (m)", fontsize=9); ax1.set_ylabel("Y (m)", fontsize=9)
    ax1.legend(fontsize=8, loc='upper right'); ax1.grid(True, alpha=0.2)

    # ── Panel 2: Submaps + nodo LC ───────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor('#f0f0f0')
    colors_sm = ['#3498db', '#9b59b6', '#e67e22', '#1abc9c', '#e74c3c']
    for sm in submaps:
        cx, cy = sm['center']
        c = colors_sm[sm['id'] % len(colors_sm)]
        # Borde del submap
        sm_nodes_x = [true_poses[j][0] for j in sm['nodes']]
        sm_nodes_y = [true_poses[j][1] for j in sm['nodes']]
        ax2.scatter(sm_nodes_x, sm_nodes_y, s=8, color=c, alpha=0.5, zorder=3)
        ax2.plot(sm_nodes_x, sm_nodes_y, '-', color=c, lw=1, alpha=0.4)
        # Etiqueta del submap
        ax2.text(cx, cy, f"SM{sm['id']}", ha='center', va='center',
                 fontsize=9, fontweight='bold', color=c,
                 bbox=dict(facecolor='white', edgecolor=c, boxstyle='round,pad=0.2',
                           alpha=0.85), zorder=6)

    # Nodo de loop closure
    ax2.scatter([lc_rx], [lc_ry], s=120, color='#e74c3c',
                edgecolors='black', lw=1.5, zorder=8,
                label=f'Nodo LC (nodo {lc_node_idx})')
    # Líneas de comparación hacia cada submap
    for sm, score in zip(submaps, scores):
        cx, cy = sm['center']
        color_line = '#27ae60' if score >= MIN_SCORE else '#bdc3c7'
        lw = 2.5 if score >= MIN_SCORE else 0.8
        ls = '-' if score >= MIN_SCORE else '--'
        ax2.plot([lc_rx, cx], [lc_ry, cy],
                 color=color_line, lw=lw, ls=ls, zorder=4,
                 label=f'SM{sm["id"]} score={score*100:.1f}%' if score >= MIN_SCORE else None)
        ax2.text((lc_rx+cx)/2, (lc_ry+cy)/2 + 0.1,
                 f"{score*100:.1f}%",
                 fontsize=8, ha='center',
                 color='#27ae60' if score >= MIN_SCORE else '#95a5a6',
                 fontweight='bold' if score >= MIN_SCORE else 'normal')

    ax2.set_title("2. Submaps cerrados vs nodo de loop closure\nVerde=constraint aceptada  Gris=rechazada",
                  fontsize=10)
    ax2.set_xlim(0, MAP_W); ax2.set_ylim(0, MAP_H)
    ax2.set_xlabel("X (m)", fontsize=9); ax2.set_ylabel("Y (m)", fontsize=9)
    ax2.legend(fontsize=7, loc='upper right'); ax2.grid(True, alpha=0.2)

    # ── Panel 3: Barras de score ─────────
    ax3 = fig.add_subplot(gs[1, 0])
    sm_labels = [f"Submap {sm['id']}" for sm in submaps]
    bar_colors = ['#27ae60' if s >= MIN_SCORE else '#e74c3c' for s in scores]
    bars = ax3.bar(sm_labels, [s*100 for s in scores],
                   color=bar_colors, edgecolor='black', linewidth=0.8)
    ax3.axhline(MIN_SCORE*100, color='#e67e22', lw=2, ls='--',
                label=f'min_score = {MIN_SCORE*100:.0f}%')
    # Etiquetas sobre barras
    for bar, score in zip(bars, scores):
        ax3.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 1,
                 f"{score*100:.1f}%",
                 ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax3.set_ylim(0, 105)
    ax3.set_title("3. Score del nodo LC contra cada submap\nVerde=constraint aceptada  Rojo=rechazada",
                  fontsize=10)
    ax3.set_xlabel("Submap", fontsize=9)
    ax3.set_ylabel("Score (%)", fontsize=9)
    ax3.legend(fontsize=9); ax3.grid(True, alpha=0.3, axis='y')

    # Texto explicativo en el panel de barras
    n_accepted = sum(1 for s in scores if s >= MIN_SCORE)
    ax3.text(0.98, 0.98,
             f"Constraints aceptadas: {n_accepted}/{len(scores)}\n"
             f"→ Pose graph optimization\n"
             f"→ Corrección de toda la trayectoria",
             transform=ax3.transAxes, fontsize=8,
             va='top', ha='right',
             bbox=dict(facecolor='#eafaf1', edgecolor='#27ae60',
                       boxstyle='round,pad=0.4', alpha=0.9))

    # ── Panel 4: Trayectoria corregida ───
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.imshow(submap_to_img(submaps[-1]['log_odds']),
               origin='lower', extent=extent, aspect='auto')
    # Trayectoria real
    ax4.plot(tx, ty, '-', color='#27ae60', lw=2.5,
             label='Trayectoria real', zorder=5, alpha=0.6)
    # Trayectoria con drift
    ax4.plot(ox, oy, '--', color='#e74c3c', lw=1.5,
             label='Antes (con drift)', alpha=0.5, zorder=4)
    # Trayectoria corregida
    cx_list = [p[0] for p in corrected_poses]
    cy_list = [p[1] for p in corrected_poses]
    ax4.plot(cx_list, cy_list, '-', color='#3498db', lw=2.5,
             label='Después del loop closure', zorder=6)

    draw_robot(ax4, cx_list[-1], cy_list[-1],
               corrected_poses[-1][2], '#3498db', zorder=8)

    # Error antes y después
    err_before = np.mean([np.hypot(ox[i]-tx[i], oy[i]-ty[i])
                          for i in range(N_NODES)])
    err_after  = np.mean([np.hypot(cx_list[i]-tx[i], cy_list[i]-ty[i])
                          for i in range(N_NODES)])

    ax4.set_title("4. Trayectoria corregida por el pose graph\n"
                  f"Error medio antes: {err_before*100:.1f}cm  →  "
                  f"después: {err_after*100:.1f}cm",
                  fontsize=10)
    ax4.set_xlim(0, MAP_W); ax4.set_ylim(0, MAP_H)
    ax4.set_xlabel("X (m)", fontsize=9); ax4.set_ylabel("Y (m)", fontsize=9)
    ax4.legend(fontsize=8, loc='upper right'); ax4.grid(True, alpha=0.2)

    plt.savefig("/tmp/loop_closure_demo.png", dpi=120, bbox_inches='tight')
    print("\nImagen guardada en: /tmp/loop_closure_demo.png")
    print(f"\nSubmaps cerrados: {len(submaps)}")
    print(f"Scores vs cada submap:")
    for sm, s in zip(submaps, scores):
        status = "ACEPTADA ✓" if s >= MIN_SCORE else "rechazada ✗"
        print(f"  Submap {sm['id']}: {s*100:.1f}%  → {status}")
    print(f"\nError medio antes: {err_before*100:.1f}cm")
    print(f"Error medio después: {err_after*100:.1f}cm")
    plt.show()

if __name__ == "__main__":
    main()
