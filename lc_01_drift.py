#!/usr/bin/env python3
"""
Loop Closure — Script 1: Drift acumulado de odometría

¿Qué muestra?
  La odometría integra velocidades de las ruedas para estimar la pose.
  Cada pequeño error se SUMA al anterior → el error crece con la distancia.

  Panel 1: Trayectoria real vs odometría en el mapa
  Panel 2: Error en X, Y y distancia vs número de nodo
  Panel 3: Error en yaw vs número de nodo
  Panel 4: Por qué crece — modelo del error acumulado

  Se simulan 3 niveles de error para comparar:
    - Buena odometría   (0.1% error)
    - Normal            (0.5% error)  ← típico ros2_control
    - Mala odometría    (2.0% error)

Ejecutar:
  python3 lc_01_drift.py
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

np.random.seed(42)

# ─────────────────────────────────────────
# CIRCUITO DE PRUEBA
# ─────────────────────────────────────────
# Waypoints del circuito real (el robot los recorre en orden)
WAYPOINTS = [
    (0.5, 0.5),
    (5.0, 0.5),
    (5.0, 4.0),
    (0.5, 4.0),
    (0.5, 0.5),   # cierra el circuito
]
N_NODES = 200

def generate_true_trajectory():
    """Interpola N_NODES poses sobre el circuito."""
    poses = []
    total_len = sum(
        np.hypot(WAYPOINTS[i+1][0]-WAYPOINTS[i][0],
                 WAYPOINTS[i+1][1]-WAYPOINTS[i][1])
        for i in range(len(WAYPOINTS)-1)
    )
    step = total_len / N_NODES
    seg_i = 0
    d_in_seg = 0.0
    dist_since_node = 0.0

    for _ in range(N_NODES):
        x0, y0 = WAYPOINTS[seg_i]
        x1, y1 = WAYPOINTS[seg_i+1]
        seg_len = np.hypot(x1-x0, y1-y0)
        t = d_in_seg / seg_len if seg_len > 0 else 0.0
        rx = x0 + t*(x1-x0)
        ry = y0 + t*(y1-y0)
        ryaw = np.arctan2(y1-y0, x1-x0)
        poses.append((rx, ry, ryaw))

        d_in_seg += step
        while seg_i < len(WAYPOINTS)-2 and d_in_seg >= seg_len:
            d_in_seg -= seg_len
            seg_i += 1
            x0, y0 = WAYPOINTS[seg_i]
            x1, y1 = WAYPOINTS[seg_i+1]
            seg_len = np.hypot(x1-x0, y1-y0)

    return poses


def simulate_odometry(true_poses, error_pct):
    """
    Simula odometría con error acumulativo.
    Combina componente sistemática (drift constante) + ruido aleatorio.
    error_pct: factor de error por unidad de distancia recorrida
    """
    odom_poses = []
    drift_x   = 0.0
    drift_y   = 0.0
    drift_yaw = 0.0

    for i, (rx, ry, ryaw) in enumerate(true_poses):
        if i == 0:
            odom_poses.append((rx, ry, ryaw))
            continue

        prx, pry, pryaw = true_poses[i-1]
        dist         = np.hypot(rx-prx, ry-pry)
        angle_change = abs(ryaw - pryaw)

        # Componente sistemática: error proporcional a distancia (simula
        # wheel_radius incorrecto o slip constante)
        drift_x   += error_pct * dist * np.cos(ryaw) * 0.4
        drift_y   += error_pct * dist * np.sin(ryaw) * 0.4

        # Componente aleatoria: ruido de encoders
        drift_x   += np.random.normal(0, error_pct * dist * 0.3)
        drift_y   += np.random.normal(0, error_pct * dist * 0.3)

        # Error angular: se dispara en los giros (wheel_separation incorrecto)
        drift_yaw += error_pct * angle_change * 0.5
        drift_yaw += np.random.normal(0, error_pct * 0.01)

        odom_poses.append((rx + drift_x, ry + drift_y, ryaw + drift_yaw))

    return odom_poses


# ─────────────────────────────────────────
# CALCULAR ERRORES
# ─────────────────────────────────────────
def compute_errors(true_poses, odom_poses):
    err_x    = [abs(o[0]-t[0]) for t,o in zip(true_poses, odom_poses)]
    err_y    = [abs(o[1]-t[1]) for t,o in zip(true_poses, odom_poses)]
    err_dist = [np.hypot(o[0]-t[0], o[1]-t[1])
                for t,o in zip(true_poses, odom_poses)]
    err_yaw  = [abs(np.rad2deg(o[2]-t[2]))
                for t,o in zip(true_poses, odom_poses)]
    return err_x, err_y, err_dist, err_yaw


# ─────────────────────────────────────────
# DISTANCIA ACUMULADA
# ─────────────────────────────────────────
def cumulative_distance(true_poses):
    dists = [0.0]
    for i in range(1, len(true_poses)):
        d = np.hypot(true_poses[i][0]-true_poses[i-1][0],
                     true_poses[i][1]-true_poses[i-1][1])
        dists.append(dists[-1] + d)
    return dists


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
def main():
    true_poses = generate_true_trajectory()
    cum_dist   = cumulative_distance(true_poses)
    nodes      = list(range(N_NODES))

    # 3 niveles de error — valores más grandes para que sean visibles
    levels = [
        ('Buena  (0.5%)',  0.005, '#27ae60', '-'),
        ('Normal (1.5%)',  0.015, '#f39c12', '-'),
        ('Mala   (4.0%)',  0.040, '#e74c3c', '-'),
    ]

    odom_all   = [(label, c, ls, simulate_odometry(true_poses, ep))
                  for label, ep, c, ls in levels]
    errors_all = [(label, c, ls, compute_errors(true_poses, odom))
                  for label, c, ls, odom in odom_all]

    # ── Figura ──────────────────────────
    fig = plt.figure(figsize=(20, 13))
    fig.suptitle(
        "Loop Closure — Paso 1: Drift acumulado de odometría\n"
        "El error crece con la distancia recorrida → necesitamos loop closure para corregirlo",
        fontsize=13, fontweight='bold', y=0.98
    )
    gs = GridSpec(2, 2, figure=fig,
                  top=0.92, bottom=0.07,
                  hspace=0.42, wspace=0.30)

    # ── Panel 1: Trayectoria en mapa ────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor('#f8f9fa')

    # Paredes del circuito
    wx = [w[0] for w in WAYPOINTS]
    wy = [w[1] for w in WAYPOINTS]
    ax1.plot(wx, wy, 'k-', lw=2.5, label='Circuito real', zorder=5)

    # Trayectoria real
    tx = [p[0] for p in true_poses]
    ty = [p[1] for p in true_poses]
    ax1.plot(tx, ty, '-', color='#2c3e50', lw=3,
             label='Pose real', zorder=6)

    # Trayectorias con drift
    for label, c, ls, odom in odom_all:
        ox = [p[0] for p in odom]
        oy = [p[1] for p in odom]
        ax1.plot(ox, oy, ls=ls, color=c, lw=2,
                 label=f'Odom {label}', alpha=0.9, zorder=3+odom_all.index((label,c,ls,odom)))

    # Flechas de error en puntos clave (cada 40 nodos) para odometría mala
    _, c_bad, _, odom_bad = odom_all[2]
    for i in range(20, N_NODES, 40):
        ax1.annotate("",
            xy=(odom_bad[i][0], odom_bad[i][1]),
            xytext=(true_poses[i][0], true_poses[i][1]),
            arrowprops=dict(arrowstyle="-|>", color='#c0392b',
                            lw=1.8, mutation_scale=14),
            zorder=7)
        # Etiqueta con el error en ese punto
        err = np.hypot(odom_bad[i][0]-true_poses[i][0],
                       odom_bad[i][1]-true_poses[i][1])
        mx = (odom_bad[i][0]+true_poses[i][0])/2
        my = (odom_bad[i][1]+true_poses[i][1])/2
        ax1.text(mx+0.05, my+0.05, f"{err*100:.1f}cm",
                 fontsize=7, color='#c0392b', fontweight='bold', zorder=8)

    # Punto de inicio/cierre
    ax1.scatter([WAYPOINTS[0][0]], [WAYPOINTS[0][1]],
                s=150, color='#27ae60', zorder=9,
                edgecolors='black', lw=1.5, marker='*',
                label='Inicio')
    ax1.scatter([WAYPOINTS[-1][0]], [WAYPOINTS[-1][1]],
                s=150, color='#8e44ad', zorder=9,
                edgecolors='black', lw=1.5,
                label='Cierre (loop closure aquí)')

    ax1.set_title("Trayectorias con distintos niveles de drift\n"
                  "Flechas rojas = error acumulado en odometría mala",
                  fontsize=10)
    ax1.set_xlim(-0.2, 6.0); ax1.set_ylim(-0.2, 5.0)
    ax1.set_xlabel("X (m)", fontsize=9); ax1.set_ylabel("Y (m)", fontsize=9)
    ax1.legend(fontsize=8, loc='upper right')
    ax1.grid(True, alpha=0.3)

    # ── Panel 2: Error distancia vs nodo ─
    ax2 = fig.add_subplot(gs[0, 1])
    for label, c, ls, (ex, ey, ed, eyaw) in errors_all:
        ax2.plot(nodes, [d*100 for d in ed],
                 color=c, lw=2, label=label)

    # Marcar fin del circuito
    ax2.axvline(N_NODES-1, color='#8e44ad', lw=1.5, ls='--',
                label='Fin del circuito')
    ax2.fill_betweenx([0, max(d*100 for _,_,_,(_,_,ed,_) in errors_all
                              for d in ed) * 1.05],
                      N_NODES-15, N_NODES,
                      alpha=0.1, color='#8e44ad',
                      label='Zona de loop closure')

    ax2.set_title("Error de posición (distancia) vs nodo\n"
                  "El error crece monotónicamente sin corrección",
                  fontsize=10)
    ax2.set_xlabel("Número de nodo", fontsize=9)
    ax2.set_ylabel("Error (cm)", fontsize=9)
    ax2.legend(fontsize=8); ax2.grid(True, alpha=0.3)

    # ── Panel 3: Error X e Y por separado ─
    ax3 = fig.add_subplot(gs[1, 0])
    # Solo mostramos "Normal" para no saturar
    _, c_n, _, (ex_n, ey_n, ed_n, _) = errors_all[1]
    ax3.plot(nodes, [e*100 for e in ex_n],
             color='#3498db', lw=2, label='Error en X')
    ax3.plot(nodes, [e*100 for e in ey_n],
             color='#e67e22', lw=2, label='Error en Y')
    ax3.plot(nodes, [e*100 for e in ed_n],
             color='#8e44ad', lw=2, ls='--', label='Error distancia total')

    # Colorear segmentos del circuito
    seg_nodes = [0, 50, 100, 150, 200]
    seg_labels = ['→ recto', '↑ giro+recto', '← giro+recto', '↓ giro+recto']
    seg_colors = ['#eaf2ff', '#fff9e6', '#f0fff0', '#fff0f0']
    for i in range(len(seg_labels)):
        n0 = seg_nodes[i]
        n1 = min(seg_nodes[i+1], N_NODES-1)
        ax3.axvspan(n0, n1, alpha=0.25, color=seg_colors[i],
                    label=seg_labels[i])

    ax3.axvline(N_NODES-1, color='#8e44ad', lw=1.5, ls='--')
    ax3.set_title("Odometría normal (0.5%) — Error X vs Y\n"
                  "Los giros amplifican el error (X e Y se mezclan al girar)",
                  fontsize=10)
    ax3.set_xlabel("Número de nodo", fontsize=9)
    ax3.set_ylabel("Error (cm)", fontsize=9)
    ax3.legend(fontsize=7, ncol=2); ax3.grid(True, alpha=0.3)

    # ── Panel 4: Error yaw + modelo teórico ─
    ax4 = fig.add_subplot(gs[1, 1])

    for label, c, ls, (ex, ey, ed, eyaw) in errors_all:
        ax4.plot(nodes, eyaw, color=c, lw=2, label=f'Yaw {label}')

    # Modelo teórico: error crece como raíz cuadrada de la distancia
    cum_arr = np.array(cum_dist)
    for label, ep, c, ls in levels:
        theoretical = np.rad2deg(ep) * np.sqrt(cum_arr) * 0.8
        ax4.plot(nodes, theoretical, color=c, lw=1, ls='--', alpha=0.5)

    ax4.set_title("Error angular (yaw) vs nodo\n"
                  "Discontinuo = modelo teórico √distancia\n"
                  "El error angular convierte error lineal en diagonal al girar",
                  fontsize=10)
    ax4.set_xlabel("Número de nodo", fontsize=9)
    ax4.set_ylabel("Error yaw (°)", fontsize=9)
    ax4.legend(fontsize=8); ax4.grid(True, alpha=0.3)

    # Anotación clave
    ax4.text(0.02, 0.97,
        "⚠ Error angular es el más dañino:\n"
        "  Un yaw incorrecto hace que los\n"
        "  avances futuros apunten en la\n"
        "  dirección equivocada",
        transform=ax4.transAxes, fontsize=8,
        va='top', ha='left',
        bbox=dict(facecolor='#fef9e7', edgecolor='#f39c12',
                  boxstyle='round,pad=0.4', alpha=0.95))

    plt.savefig("/tmp/lc_01_drift.png", dpi=120, bbox_inches='tight')
    print("\nImagen guardada en: /tmp/lc_01_drift.png")

    # Resumen consola
    print("\n" + "="*55)
    print("RESUMEN DE DRIFT AL FINAL DEL CIRCUITO")
    print("="*55)
    for label, c, ls, (ex, ey, ed, eyaw) in errors_all:
        print(f"  {label}:  "
              f"pos={ed[-1]*100:.1f}cm  "
              f"yaw={eyaw[-1]:.2f}°")
    print("="*55)
    plt.show()


if __name__ == "__main__":
    main()
