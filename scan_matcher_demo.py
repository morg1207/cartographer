#!/usr/bin/env python3
"""
Demostración del Correlative Scan Matcher de Cartographer.

¿Qué hace este programa?
  1. Crea un mapa 2D simple con paredes (grilla de probabilidades)
  2. Coloca un robot en una pose conocida y genera un scan simulado del LiDAR
  3. Simula un error de odometría (el robot cree estar en otra pose)
  4. Ejecuta el correlative scan matcher: prueba todos los candidatos en la ventana
  5. Muestra el score de cada candidato como heatmap
  6. Muestra cómo la pose corregida es mejor que la odometría sola

Ejecutar:
  python3 scan_matcher_demo.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

# ─────────────────────────────────────────────
# PARÁMETROS (modifica estos para experimentar)
# ─────────────────────────────────────────────
RESOLUTION = 0.05          # metros por celda
MAP_SIZE   = 6.0           # metros (mapa cuadrado)

# Pose REAL del robot (metros, radianes)
TRUE_X   = 2.0
TRUE_Y   = 2.0
TRUE_YAW = np.deg2rad(30)  # 30 grados

# Error de odometría simulado (lo que el robot CREE que es su pose)
ODOM_ERROR_X   =  0.08   # 8cm de error en X
ODOM_ERROR_Y   = -0.05   # 5cm de error en Y
ODOM_ERROR_YAW = np.deg2rad(5)  # 5° de error angular

# Ventana de búsqueda del scan matcher
LINEAR_SEARCH_WINDOW  = 0.15   # metros
ANGULAR_SEARCH_WINDOW = np.deg2rad(15)  # radianes

# LiDAR simulado
NUM_RAYS     = 90    # rayos (cada 4° para simplificar)
LIDAR_RANGE  = 3.0   # metros máximo

# ─────────────────────────────────────────────
# 1. CREAR EL MAPA
# ─────────────────────────────────────────────
def create_map():
    """
    Mapa de probabilidades: 0.0=libre, 1.0=obstáculo
    Grilla de N×N celdas.
    """
    N = int(MAP_SIZE / RESOLUTION)
    grid = np.zeros((N, N), dtype=np.float32)

    def world_to_grid(x, y):
        gx = int(x / RESOLUTION)
        gy = int(y / RESOLUTION)
        return gx, gy

    def draw_wall(x0, y0, x1, y1, thickness=1):
        """Dibuja una línea de celdas ocupadas entre dos puntos."""
        steps = int(np.hypot(x1 - x0, y1 - y0) / RESOLUTION) * 2
        for i in range(steps + 1):
            t = i / max(steps, 1)
            wx = x0 + t * (x1 - x0)
            wy = y0 + t * (y1 - y0)
            gx, gy = world_to_grid(wx, wy)
            for dx in range(-thickness + 1, thickness):
                for dy in range(-thickness + 1, thickness):
                    nx_, ny_ = gx + dx, gy + dy
                    if 0 <= nx_ < N and 0 <= ny_ < N:
                        grid[ny_, nx_] = 1.0

    # Paredes exteriores
    draw_wall(0.1, 0.1, 5.9, 0.1)   # sur
    draw_wall(0.1, 5.9, 5.9, 5.9)   # norte
    draw_wall(0.1, 0.1, 0.1, 5.9)   # oeste
    draw_wall(5.9, 0.1, 5.9, 5.9)   # este

    # Obstáculos interiores (dan features al scan matcher)
    draw_wall(1.0, 1.0, 1.0, 3.5)
    draw_wall(3.0, 2.5, 5.5, 2.5)
    draw_wall(4.0, 3.5, 4.0, 5.5)
    draw_wall(1.5, 4.0, 3.5, 4.0)

    return grid, N


# ─────────────────────────────────────────────
# 2. SIMULAR EL SCAN DEL LIDAR
# ─────────────────────────────────────────────
def simulate_lidar(grid, N, robot_x, robot_y, robot_yaw):
    """
    Lanza NUM_RAYS rayos desde la pose del robot.
    Retorna lista de puntos (x, y) en frame mundial.
    """
    angles = np.linspace(0, 2 * np.pi, NUM_RAYS, endpoint=False)
    points = []

    for angle in angles:
        world_angle = robot_yaw + angle
        dx = np.cos(world_angle)
        dy = np.sin(world_angle)

        # Ray casting
        for dist in np.arange(0.1, LIDAR_RANGE, RESOLUTION / 2):
            wx = robot_x + dist * dx
            wy = robot_y + dist * dy
            gx = int(wx / RESOLUTION)
            gy = int(wy / RESOLUTION)

            if gx < 0 or gx >= N or gy < 0 or gy >= N:
                break
            if grid[gy, gx] > 0.5:
                points.append((wx, wy))
                break

    return np.array(points)  # shape (M, 2)


# ─────────────────────────────────────────────
# 3. SCORE: cuántos puntos del scan coinciden
#    con celdas ocupadas del mapa
# ─────────────────────────────────────────────
def compute_score(grid, N, scan_world, candidate_x, candidate_y, candidate_yaw,
                  true_x, true_y, true_yaw):
    """
    Transforma el scan (capturado en true_pose) a la candidate_pose
    y mide cuántos puntos caen sobre celdas ocupadas.
    """
    if len(scan_world) == 0:
        return 0.0

    # Pasar scan a frame del robot (frame de captura)
    cos_t = np.cos(-true_yaw)
    sin_t = np.sin(-true_yaw)
    rel_x = (scan_world[:, 0] - true_x)
    rel_y = (scan_world[:, 1] - true_y)
    scan_robot_x = cos_t * rel_x - sin_t * rel_y
    scan_robot_y = sin_t * rel_x + cos_t * rel_y

    # Proyectar desde candidate_pose al mundo
    cos_c = np.cos(candidate_yaw)
    sin_c = np.sin(candidate_yaw)
    proj_x = candidate_x + cos_c * scan_robot_x - sin_c * scan_robot_y
    proj_y = candidate_y + sin_c * scan_robot_x + cos_c * scan_robot_y

    # Contar coincidencias con celdas ocupadas
    hits = 0
    for px, py in zip(proj_x, proj_y):
        gx = int(px / RESOLUTION)
        gy = int(py / RESOLUTION)
        if 0 <= gx < N and 0 <= gy < N:
            if grid[gy, gx] > 0.5:
                hits += 1

    return hits / len(scan_world)


# ─────────────────────────────────────────────
# 4. CORRELATIVE SCAN MATCHER
# ─────────────────────────────────────────────
def correlative_scan_matcher(grid, N, scan_world,
                              odom_x, odom_y, odom_yaw,
                              true_x, true_y, true_yaw):
    """
    Busca la mejor pose dentro de la ventana de búsqueda.
    Retorna: best_pose, scores_grid, x_values, y_values, yaw_values
    """
    # Grilla de candidatos
    step_lin = RESOLUTION
    step_ang = np.deg2rad(1.0)

    x_vals   = np.arange(odom_x   - LINEAR_SEARCH_WINDOW,
                         odom_x   + LINEAR_SEARCH_WINDOW + step_lin, step_lin)
    y_vals   = np.arange(odom_y   - LINEAR_SEARCH_WINDOW,
                         odom_y   + LINEAR_SEARCH_WINDOW + step_lin, step_lin)
    yaw_vals = np.arange(odom_yaw - ANGULAR_SEARCH_WINDOW,
                         odom_yaw + ANGULAR_SEARCH_WINDOW + step_ang, step_ang)

    total_candidates = len(x_vals) * len(y_vals) * len(yaw_vals)
    print(f"\n{'='*50}")
    print(f"Ventana de búsqueda:")
    print(f"  linear  = ±{LINEAR_SEARCH_WINDOW*100:.0f}cm → {len(x_vals)}×{len(y_vals)} posiciones XY")
    print(f"  angular = ±{np.rad2deg(ANGULAR_SEARCH_WINDOW):.0f}° → {len(yaw_vals)} ángulos")
    print(f"  TOTAL candidatos evaluados: {total_candidates}")
    print(f"{'='*50}\n")

    best_score = -1
    best_pose  = (odom_x, odom_y, odom_yaw)

    # Para visualización: scores colapsados sobre yaw (máximo)
    scores_2d = np.zeros((len(y_vals), len(x_vals)))

    for iy, cy in enumerate(y_vals):
        for ix, cx in enumerate(x_vals):
            best_yaw_score = 0
            for yaw in yaw_vals:
                s = compute_score(grid, N, scan_world,
                                  cx, cy, yaw,
                                  true_x, true_y, true_yaw)
                if s > best_yaw_score:
                    best_yaw_score = s
                if s > best_score:
                    best_score = s
                    best_pose  = (cx, cy, yaw)
            scores_2d[iy, ix] = best_yaw_score

    print(f"Pose odometría:  x={odom_x:.3f} y={odom_y:.3f} yaw={np.rad2deg(odom_yaw):.1f}°")
    print(f"Pose REAL:       x={true_x:.3f} y={true_y:.3f} yaw={np.rad2deg(true_yaw):.1f}°")
    print(f"Pose corregida:  x={best_pose[0]:.3f} y={best_pose[1]:.3f} yaw={np.rad2deg(best_pose[2]):.1f}°")
    print(f"Score ganador:   {best_score*100:.1f}%")
    print(f"Error residual:  Δx={abs(best_pose[0]-true_x)*100:.1f}cm  "
          f"Δy={abs(best_pose[1]-true_y)*100:.1f}cm  "
          f"Δyaw={abs(np.rad2deg(best_pose[2]-true_yaw)):.2f}°")

    return best_pose, scores_2d, x_vals, y_vals


# ─────────────────────────────────────────────
# 5. VISUALIZACIÓN
# ─────────────────────────────────────────────
def draw_robot(ax, x, y, yaw, color, label, size=0.18, alpha=1.0):
    """
    Dibuja el robot como triángulo apuntando en la dirección yaw
    + línea de orientación destacada.
    """
    # Triángulo: punta al frente, base atrás
    # Vértices en frame robot: frente, atrás-izquierda, atrás-derecha
    verts_local = np.array([
        [ size,       0.0   ],   # punta (frente)
        [-size * 0.6,  size * 0.5],   # atrás izquierda
        [-size * 0.6, -size * 0.5],   # atrás derecha
    ])

    cos_y, sin_y = np.cos(yaw), np.sin(yaw)
    R = np.array([[cos_y, -sin_y],
                  [sin_y,  cos_y]])
    verts_world = (R @ verts_local.T).T + np.array([x, y])

    triangle = plt.Polygon(verts_world, closed=True,
                           facecolor=color, edgecolor='black',
                           linewidth=1.2, alpha=alpha, zorder=6, label=label)
    ax.add_patch(triangle)

    # Línea de orientación desde el centro hasta la punta (más visible)
    tip_x = x + size * 1.4 * cos_y
    tip_y = y + size * 1.4 * sin_y
    ax.plot([x, tip_x], [y, tip_y], color='black', lw=1.5, alpha=alpha, zorder=7)

    # Punto central
    ax.plot(x, y, 'o', color='black', markersize=3, alpha=alpha, zorder=8)


def draw_scan(ax, scan_pts, robot_x, robot_y, color, alpha=0.5):
    """Dibuja los rayos del scan."""
    for px, py in scan_pts:
        ax.plot([robot_x, px], [robot_y, py],
                color=color, lw=0.5, alpha=alpha * 0.4)
    if len(scan_pts):
        ax.scatter(scan_pts[:, 0], scan_pts[:, 1],
                   s=8, color=color, alpha=alpha, zorder=5)


def visualize(grid, scan_world, odom_pose, true_pose, best_pose,
              scores_2d, x_vals, y_vals):

    fig, axes = plt.subplots(1, 3, figsize=(18, 7))
    fig.suptitle("Correlative Scan Matcher — Demostración", fontsize=14, fontweight='bold')

    extent = [0, MAP_SIZE, 0, MAP_SIZE]

    # ── Panel 1: Mapa + poses ──────────────────
    ax1 = axes[0]
    ax1.set_title("1. Mapa y poses\n(verde=real, rojo=odometría, azul=corregida)")
    ax1.imshow(grid, origin='lower', extent=extent,
               cmap='Greys', vmin=0, vmax=1, alpha=0.8)
    ax1.set_xlim(0, MAP_SIZE)
    ax1.set_ylim(0, MAP_SIZE)

    # Scan desde pose real
    draw_scan(ax1, scan_world, true_pose[0], true_pose[1], 'green', alpha=0.6)

    # Poses
    draw_robot(ax1, *true_pose,  color='green', label='Pose real')
    draw_robot(ax1, *odom_pose,  color='red',   label='Odometría (con error)')
    draw_robot(ax1, *best_pose,  color='blue',  label='Pose corregida')

    # Ventana de búsqueda
    rect = mpatches.Rectangle(
        (odom_pose[0] - LINEAR_SEARCH_WINDOW, odom_pose[1] - LINEAR_SEARCH_WINDOW),
        2 * LINEAR_SEARCH_WINDOW, 2 * LINEAR_SEARCH_WINDOW,
        linewidth=1.5, edgecolor='orange', facecolor='orange', alpha=0.15,
        label=f'Ventana ±{LINEAR_SEARCH_WINDOW*100:.0f}cm'
    )
    ax1.add_patch(rect)
    ax1.legend(loc='upper right', fontsize=8)
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.grid(True, alpha=0.3)

    # ── Panel 2: Heatmap de scores ─────────────
    ax2 = axes[1]
    ax2.set_title(f"2. Score de cada candidato XY\n"
                  f"(máximo sobre todos los ángulos ±{np.rad2deg(ANGULAR_SEARCH_WINDOW):.0f}°)")

    heatmap = ax2.imshow(
        scores_2d * 100,
        origin='lower',
        extent=[x_vals[0], x_vals[-1], y_vals[0], y_vals[-1]],
        cmap='RdYlGn',
        vmin=0, vmax=100,
        aspect='auto'
    )
    plt.colorbar(heatmap, ax=ax2, label='Score (%)')

    ax2.plot(odom_pose[0], odom_pose[1], 'r*', markersize=14, label='Odometría')
    ax2.plot(true_pose[0], true_pose[1],  'g*', markersize=14, label='Pose real')
    ax2.plot(best_pose[0], best_pose[1],  'b*', markersize=14, label='Mejor candidato')
    ax2.legend(fontsize=8)
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Y (m)")

    # ── Panel 3: Comparación de scans ──────────
    ax3 = axes[2]
    ax3.set_title("3. Scan proyectado en cada pose\n"
                  "(rojo=odometría errónea, azul=corregida)")
    ax3.imshow(grid, origin='lower', extent=extent,
               cmap='Greys', vmin=0, vmax=1, alpha=0.8)
    ax3.set_xlim(odom_pose[0] - 2, odom_pose[0] + 2)
    ax3.set_ylim(odom_pose[1] - 2, odom_pose[1] + 2)

    # Scan proyectado desde odometría (incorrecto)
    draw_scan(ax3, scan_world, odom_pose[0], odom_pose[1], 'red',   alpha=0.7)
    # Scan proyectado desde pose corregida (correcto)
    draw_scan(ax3, scan_world, best_pose[0], best_pose[1], 'blue',  alpha=0.7)

    draw_robot(ax3, *odom_pose, color='red',   label=f'Odometría  (score={compute_score(grid, len(grid), scan_world, odom_pose[0], odom_pose[1], odom_pose[2], true_pose[0], true_pose[1], true_pose[2])*100:.1f}%)')
    draw_robot(ax3, *best_pose, color='blue',  label=f'Corregida')
    draw_robot(ax3, *true_pose, color='green', label='Real')
    ax3.legend(fontsize=8)
    ax3.set_xlabel("X (m)")
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("/tmp/scan_matcher_demo.png", dpi=120, bbox_inches='tight')
    print("\nImagen guardada en: /tmp/scan_matcher_demo.png")
    plt.show()


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("Creando mapa...")
    grid, N = create_map()

    print("Simulando LiDAR...")
    true_pose = (TRUE_X, TRUE_Y, TRUE_YAW)
    scan_world = simulate_lidar(grid, N, TRUE_X, TRUE_Y, TRUE_YAW)
    print(f"  {len(scan_world)} rayos impactaron obstáculos")

    odom_x   = TRUE_X   + ODOM_ERROR_X
    odom_y   = TRUE_Y   + ODOM_ERROR_Y
    odom_yaw = TRUE_YAW + ODOM_ERROR_YAW
    odom_pose = (odom_x, odom_y, odom_yaw)

    print("\nEjecutando correlative scan matcher...")
    best_pose, scores_2d, x_vals, y_vals = correlative_scan_matcher(
        grid, N, scan_world,
        odom_x, odom_y, odom_yaw,
        TRUE_X, TRUE_Y, TRUE_YAW
    )

    visualize(grid, scan_world, odom_pose, true_pose, best_pose,
              scores_2d, x_vals, y_vals)
