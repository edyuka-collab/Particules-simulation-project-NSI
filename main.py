"""Particle Life — High Performance Edition
Cell-list spatial hashing + numba JIT for near-C speed.
Pygame used ONLY for visualization and UI."""
import sys
import math
import colorsys
import numpy as np

try:
    import numba
except ImportError:
    print("numba required: conda install numba  OR  pip install numba")
    sys.exit(1)

import pygame

# ====================== CONFIG ======================
PANEL_W = 280
MAX_R = 120.0
MIN_R = 15.0
MID_R = 60.0
MAX_SPD = 5.0
FRICTION = 0.82
F_MUL = 1.8
INIT_N = 1000
MAX_P = 10000
MAX_TYPES_N = 8

# Screen-adaptive window size
pygame.init()
disp = pygame.display.Info()
WIN_W = min(1280, disp.current_w - 100)
WIN_H = min(750, disp.current_h - 100)
SIM_W = WIN_W - PANEL_W
SIM_H = WIN_H

# Cell-list sizing (recomputed on resize)
def compute_cells(sw, sh):
    cs = MAX_R
    ncx = max(1, int(np.ceil(sw / cs)))
    ncy = max(1, int(np.ceil(sh / cs)))
    return cs, ncx, ncy

CS, NCX, NCY = compute_cells(SIM_W, SIM_H)
MPC = 600  # max particles per cell

# ====================== THEME ======================
BG = (10, 10, 18)
PNL_BG = (20, 22, 32)
PNL_LINE = (50, 55, 75)
BTN_BG = (40, 44, 62)
BTN_HV = (58, 62, 85)
BTN_TX = (195, 200, 215)
TIT_C = (220, 225, 245)
LBL_C = (140, 145, 165)
SEL_C = (255, 220, 60)
DEL_BG = (110, 35, 35)
HINT_C = (80, 85, 105)
SEP_C = (45, 48, 65)

# ====================== STATE ======================
colors = [(255, 60, 60), (60, 255, 80), (60, 120, 255), (255, 255, 60)]
near_mat = np.random.uniform(-1, 1, (4, 4)).astype(np.float32)
far_mat = np.random.uniform(-1, 1, (4, 4)).astype(np.float32)
sel_type = 0

# SoA particle storage (pre-allocated)
px = np.zeros(MAX_P, dtype=np.float32)
py = np.zeros(MAX_P, dtype=np.float32)
vx = np.zeros(MAX_P, dtype=np.float32)
vy = np.zeros(MAX_P, dtype=np.float32)
pt = np.zeros(MAX_P, dtype=np.int32)
n_p = 0

# Cell list + force buffers
cell_counts = np.zeros(NCX * NCY, dtype=np.int32)
cell_parts = np.zeros((NCX * NCY, MPC), dtype=np.int32)
fx = np.zeros(MAX_P, dtype=np.float32)
fy = np.zeros(MAX_P, dtype=np.float32)

def init_particles(count):
    global n_p
    n_p = min(count, MAX_P)
    px[:n_p] = (np.random.rand(n_p) * SIM_W).astype(np.float32)
    py[:n_p] = (np.random.rand(n_p) * SIM_H).astype(np.float32)
    vx[:n_p] = 0; vy[:n_p] = 0
    pt[:n_p] = np.random.randint(0, len(colors), n_p).astype(np.int32)

init_particles(INIT_N)

# ====================== NUMBA JIT KERNELS ======================
# Physics is 100% numba — no pygame dependency

@numba.njit
def build_cells(px, py, n, ncx, ncy, cs, counts, parts):
    for i in range(ncx * ncy):
        counts[i] = 0
    mpc = parts.shape[1]
    for i in range(n):
        cx = min(max(int(px[i] / cs), 0), ncx - 1)
        cy = min(max(int(py[i] / cs), 0), ncy - 1)
        ci = cx * ncy + cy
        k = counts[ci]
        if k < mpc:
            parts[ci, k] = i
            counts[ci] = k + 1

@numba.njit(parallel=True)
def compute_forces(px, py, types, n, n_mat, f_mat,
                   counts, parts, ncx, ncy, cs,
                   sw, sh, min_r, mid_r, max_r, f_mul, fx, fy):
    rn = min_r / max_r
    rm = mid_r / max_r
    hw = sw * 0.5
    hh = sh * 0.5
    pi = math.pi
    max_r2 = max_r * max_r
    for i in numba.prange(n):
        ffx = 0.0
        ffy = 0.0
        ci = min(max(int(px[i] / cs), 0), ncx - 1)
        cj = min(max(int(py[i] / cs), 0), ncy - 1)
        ti = types[i]
        for di in range(-1, 2):
            for dj in range(-1, 2):
                ni = (ci + di) % ncx
                nj = (cj + dj) % ncy
                cell = ni * ncy + nj
                for k in range(counts[cell]):
                    j = parts[cell, k]
                    if j == i:
                        continue
                    dx = px[j] - px[i]
                    dy = py[j] - py[i]
                    if dx > hw: dx -= sw
                    elif dx < -hw: dx += sw
                    if dy > hh: dy -= sh
                    elif dy < -hh: dy += sh
                    d2 = dx * dx + dy * dy
                    if d2 >= max_r2 or d2 < 1e-8:
                        continue
                    dist = math.sqrt(d2)
                    r = dist / max_r
                    inv = 1.0 / dist
                    tj = types[j]
                    f = 0.0
                    if r < rn:
                        f = (r / rn) - 1.0
                    elif r < rm:
                        t = (r - rn) / (rm - rn)
                        f = n_mat[ti, tj] * math.sin(t * pi)
                    else:
                        t = (r - rm) / (1.0 - rm)
                        f = f_mat[ti, tj] * (1.0 - t)
                    ffx += dx * inv * f * f_mul
                    ffy += dy * inv * f * f_mul
        fx[i] = ffx
        fy[i] = ffy

@numba.njit(parallel=True)
def integrate(px, py, vx, vy, fx, fy, n, fric, mspd, sw, sh):
    for i in numba.prange(n):
        vx[i] = (vx[i] + fx[i]) * fric
        vy[i] = (vy[i] + fy[i]) * fric
        s = math.sqrt(vx[i] * vx[i] + vy[i] * vy[i])
        if s > mspd:
            r = mspd / s
            vx[i] *= r
            vy[i] *= r
        px[i] += vx[i]
        if px[i] < 0: px[i] += sw
        elif px[i] >= sw: px[i] -= sw
        py[i] += vy[i]
        if py[i] < 0: py[i] += sh
        elif py[i] >= sh: py[i] -= sh

# Warm up JIT
print("Compiling JIT kernels...")
_w = np.zeros(4, np.float32); _wi = np.zeros(4, np.int32)
_wm = np.zeros((2, 2), np.float32)
_wc = np.zeros(NCX * NCY, np.int32); _wcp = np.zeros((NCX * NCY, 4), np.int32)
_wf = np.zeros(4, np.float32)
build_cells(_w, _w, 0, NCX, NCY, CS, _wc, _wcp)
compute_forces(_w, _w, _wi, 0, _wm, _wm, _wc, _wcp,
               NCX, NCY, CS, float(SIM_W), float(SIM_H),
               MIN_R, MID_R, MAX_R, F_MUL, _wf, _wf)
integrate(_w, _w, _w, _w, _wf, _wf, 0, FRICTION, MAX_SPD, float(SIM_W), float(SIM_H))
print("JIT ready!")

# ====================== TYPE MANAGEMENT ======================
def add_type():
    global near_mat, far_mat
    if len(colors) >= MAX_TYPES_N: return
    h = np.random.random()
    r, g, b = colorsys.hsv_to_rgb(h, .65 + np.random.random() * .35, .65 + np.random.random() * .35)
    colors.append((int(r * 255), int(g * 255), int(b * 255)))
    n = len(colors)
    nm = np.random.uniform(-1, 1, (n, n)).astype(np.float32)
    nm[:n-1, :n-1] = near_mat; near_mat = nm
    fm = np.random.uniform(-1, 1, (n, n)).astype(np.float32)
    fm[:n-1, :n-1] = far_mat; far_mat = fm

def del_type(idx):
    global near_mat, far_mat, n_p, sel_type
    if len(colors) <= 1: return
    colors.pop(idx)
    near_mat = np.delete(np.delete(near_mat, idx, 0), idx, 1).astype(np.float32)
    far_mat = np.delete(np.delete(far_mat, idx, 0), idx, 1).astype(np.float32)
    mask = pt[:n_p] != idx; nn = int(np.sum(mask))
    for arr in [px, py, vx, vy]:
        tmp = arr[:n_p][mask].copy(); arr[:nn] = tmp
    tp = pt[:n_p][mask].copy(); tp[tp > idx] -= 1; pt[:nn] = tp
    n_p = nn
    if sel_type >= len(colors): sel_type = len(colors) - 1

def rand_near():
    global near_mat; near_mat = np.random.uniform(-1, 1, (len(colors), len(colors))).astype(np.float32)
def rand_far():
    global far_mat; far_mat = np.random.uniform(-1, 1, (len(colors), len(colors))).astype(np.float32)
def rand_all(): rand_near(); rand_far()
def clear_p():
    global n_p; n_p = 0
def spawn(count=500):
    global n_p
    add = min(count, MAX_P - n_p)
    if add <= 0: return
    px[n_p:n_p+add] = (np.random.rand(add) * SIM_W).astype(np.float32)
    py[n_p:n_p+add] = (np.random.rand(add) * SIM_H).astype(np.float32)
    vx[n_p:n_p+add] = 0; vy[n_p:n_p+add] = 0
    pt[n_p:n_p+add] = np.random.randint(0, len(colors), add).astype(np.int32)
    n_p += add

# ====================== PHYSICS STEP ======================
def physics_step():
    global cell_counts, cell_parts
    if n_p == 0: return
    np.clip(pt[:n_p], 0, len(colors) - 1, out=pt[:n_p])
    # Rebuild cell list + force computation + integration (all numba)
    nc = NCX * NCY
    if cell_counts.shape[0] != nc:
        cell_counts = np.zeros(nc, np.int32)
        cell_parts = np.zeros((nc, MPC), np.int32)
    build_cells(px, py, n_p, NCX, NCY, CS, cell_counts, cell_parts)
    compute_forces(px, py, pt, n_p, near_mat, far_mat,
                   cell_counts, cell_parts, NCX, NCY, CS,
                   float(SIM_W), float(SIM_H),
                   MIN_R, MID_R, MAX_R, F_MUL, fx, fy)
    integrate(px, py, vx, vy, fx, fy, n_p,
              FRICTION, MAX_SPD, float(SIM_W), float(SIM_H))

# ====================== PYGAME VISUALIZATION ======================
screen = pygame.display.set_mode((WIN_W, WIN_H), pygame.RESIZABLE)
pygame.display.set_caption("Particle Life — High Performance")
sim_surf = pygame.Surface((SIM_W, SIM_H))
panel_surf = pygame.Surface((PANEL_W, 2000))
ft = pygame.font.SysFont("Arial", 18, bold=True)
fm = pygame.font.SysFont("Arial", 13)
fs = pygame.font.SysFont("Arial", 11)
clock = pygame.time.Clock()

PXP = 12; BW = PANEL_W - 24; BH = 26
CELL_UI = 22; CSTEP = CELL_UI + 2

def val_color(v):
    if v > 0: return (30, int(80 + 175 * v), 30)
    elif v < 0: return (int(80 + 175 * abs(v)), 30, 30)
    return (55, 55, 55)

def draw_matrix_on(surf, mat, x0, gy, n):
    for j in range(n):
        pygame.draw.rect(surf, colors[j], (x0 + 14 + j * CSTEP, gy, CELL_UI, 6), border_radius=2)
    gy += 10
    for i in range(n):
        pygame.draw.rect(surf, colors[i], (x0, gy + i * CSTEP, 6, CELL_UI), border_radius=2)
        for j in range(n):
            pygame.draw.rect(surf, val_color(mat[i, j]),
                             (x0 + 14 + j * CSTEP, gy + i * CSTEP, CELL_UI, CELL_UI), border_radius=3)

def check_matrix_click(mx, my, x0, gy, n):
    gy += 10
    for i in range(n):
        for j in range(n):
            cx, cy = x0 + 14 + j * CSTEP, gy + i * CSTEP
            if cx <= mx < cx + CELL_UI and cy <= my < cy + CELL_UI:
                return (i, j)
    return None

def check_matrix_hover(mx, my, x0, gy, n, mat, label):
    gy += 10
    for i in range(n):
        for j in range(n):
            cx, cy = x0 + 14 + j * CSTEP, gy + i * CSTEP
            if cx <= mx < cx + CELL_UI and cy <= my < cy + CELL_UI:
                return f"{label} [{i+1}->{j+1}]: {mat[i,j]:+.2f}"
    return None

def handle_resize(w, h):
    global WIN_W, WIN_H, SIM_W, SIM_H, CS, NCX, NCY, sim_surf
    global cell_counts, cell_parts
    WIN_W = max(PANEL_W + 200, w)
    WIN_H = max(300, h)
    SIM_W = WIN_W - PANEL_W
    SIM_H = WIN_H
    CS, NCX, NCY = compute_cells(SIM_W, SIM_H)
    nc = NCX * NCY
    cell_counts = np.zeros(nc, np.int32)
    cell_parts = np.zeros((nc, MPC), np.int32)
    sim_surf = pygame.Surface((SIM_W, SIM_H))
    # Clamp particles to new bounds
    np.clip(px[:n_p], 0, SIM_W - 1, out=px[:n_p])
    np.clip(py[:n_p], 0, SIM_H - 1, out=py[:n_p])

# ====================== MAIN LOOP ======================
scroll_y = 0
SCROLL_SPEED = 25
bg_arr = np.array(BG, dtype=np.uint8)
running = True

while running:
    mpos = pygame.mouse.get_pos()

    for ev in pygame.event.get():
        if ev.type == pygame.QUIT:
            running = False
        if ev.type == pygame.VIDEORESIZE:
            handle_resize(ev.w, ev.h)
            screen = pygame.display.set_mode((WIN_W, WIN_H), pygame.RESIZABLE)
        if ev.type == pygame.MOUSEWHEEL and mpos[0] >= SIM_W:
            scroll_y += ev.y * SCROLL_SPEED
        if ev.type == pygame.MOUSEBUTTONDOWN:
            ex, ey = ev.pos; handled = False
            delta = 0.2 if ev.button == 1 else (-0.2 if ev.button == 3 else 0)
            if ex >= SIM_W and ev.button in (1, 3):
                ppx, ppy = ex - SIM_W, ey - scroll_y
                n = len(colors)
                TY = 42; sep1 = TY + n * 30 + 4
                nly = sep1 + 8; ngy = nly + 16; nb = ngy + 10 + n * CSTEP + 4
                fly = nb + 2; fgy = fly + 16; fb = fgy + 10 + n * CSTEP + 4
                by0 = fb + 8
                for i in range(n):
                    sy = TY + i * 30
                    if pygame.Rect(PXP, sy, 22, 22).collidepoint(ppx, ppy):
                        sel_type = i; handled = True; break
                    if pygame.Rect(PXP + BW - 22, sy, 22, 22).collidepoint(ppx, ppy):
                        del_type(i); handled = True; break
                if not handled:
                    rc = check_matrix_click(ppx, ppy, PXP, ngy, n)
                    if rc and delta:
                        near_mat[rc] = np.clip(near_mat[rc] + delta, -1, 1); handled = True
                if not handled:
                    rc = check_matrix_click(ppx, ppy, PXP, fgy, n)
                    if rc and delta:
                        far_mat[rc] = np.clip(far_mat[rc] + delta, -1, 1); handled = True
                if not handled:
                    for k, cb in enumerate([add_type, rand_near, rand_far, rand_all, clear_p, spawn]):
                        if pygame.Rect(PXP, by0 + k * 30, BW, BH).collidepoint(ppx, ppy):
                            cb(); handled = True; break
            if not handled and ex < SIM_W and ev.button == 1 and n_p < MAX_P:
                px[n_p] = ex; py[n_p] = ey
                vx[n_p] = 0; vy[n_p] = 0
                pt[n_p] = sel_type; n_p += 1

    n = len(colors)
    physics_step()

    # --- DRAW: Particles via surfarray ---
    pixels = pygame.surfarray.pixels3d(sim_surf)
    pixels[:] = bg_arr
    if n_p > 0:
        ix = np.clip(px[:n_p].astype(np.int32), 0, SIM_W - 1)
        iy = np.clip(py[:n_p].astype(np.int32), 0, SIM_H - 1)
        tp = np.clip(pt[:n_p], 0, n - 1)
        color_arr = np.array(colors, dtype=np.uint8)
        pixels[ix, iy] = color_arr[tp]
    del pixels
    screen.blit(sim_surf, (0, 0))

    # --- DRAW: Panel ---
    panel_surf.fill(PNL_BG)
    panel_surf.blit(ft.render("Workshop", True, TIT_C), (PXP, 12))
    TY = 42; sep1 = TY + n * 30 + 4
    nly = sep1 + 8; ngy = nly + 16; nb = ngy + 10 + n * CSTEP + 4
    fly = nb + 2; fgy = fly + 16; fb = fgy + 10 + n * CSTEP + 4
    by0 = fb + 8

    total_h = by0 + 6 * 30 + 60
    min_sc = min(0, WIN_H - total_h - 10)
    scroll_y = max(min_sc, min(0, scroll_y))
    pmx, pmy = mpos[0] - SIM_W, mpos[1] - scroll_y

    for i in range(n):
        sy = TY + i * 30
        sr = pygame.Rect(PXP, sy, 22, 22)
        pygame.draw.rect(panel_surf, colors[i], sr, border_radius=3)
        if i == sel_type:
            pygame.draw.rect(panel_surf, SEL_C, sr, 2, border_radius=3)
        panel_surf.blit(fm.render(f"Type {i+1}", True, LBL_C), (PXP + 28, sy + 3))
        cnt = int(np.sum(pt[:n_p] == i)) if n_p > 0 else 0
        panel_surf.blit(fs.render(f"({cnt})", True, HINT_C), (PXP + 85, sy + 5))
        dr = pygame.Rect(PXP + BW - 22, sy, 22, 22)
        pygame.draw.rect(panel_surf, (150, 50, 50) if dr.collidepoint(pmx, pmy) else DEL_BG,
                         dr, border_radius=3)
        panel_surf.blit(fm.render("x", True, (255, 180, 180)), (dr.x + 6, dr.y + 2))

    pygame.draw.line(panel_surf, SEP_C, (PXP, sep1), (PXP + BW, sep1))
    panel_surf.blit(fs.render("Near Forces", True, LBL_C), (PXP, nly))
    draw_matrix_on(panel_surf, near_mat, PXP, ngy, n)
    panel_surf.blit(fs.render("Far Forces", True, LBL_C), (PXP, fly))
    draw_matrix_on(panel_surf, far_mat, PXP, fgy, n)

    hi = check_matrix_hover(pmx, pmy, PXP, ngy, n, near_mat, "Near")
    if not hi: hi = check_matrix_hover(pmx, pmy, PXP, fgy, n, far_mat, "Far")
    if hi: panel_surf.blit(fs.render(hi, True, SEL_C), (PXP, fb - 2))

    pygame.draw.line(panel_surf, SEP_C, (PXP, by0 - 5), (PXP + BW, by0 - 5))
    for k, label in enumerate(["+ Add Type", "Rand Near", "Rand Far", "Rand All", "Clear", "Spawn 500"]):
        r = pygame.Rect(PXP, by0 + k * 30, BW, BH)
        hov = r.collidepoint(pmx, pmy)
        pygame.draw.rect(panel_surf, BTN_HV if hov else BTN_BG, r, border_radius=5)
        pygame.draw.rect(panel_surf, PNL_LINE, r, 1, border_radius=5)
        t = fm.render(label, True, BTN_TX)
        panel_surf.blit(t, (r.x + (r.w - t.get_width()) // 2, r.y + (r.h - t.get_height()) // 2))

    sy = by0 + 6 * 30 + 6
    pygame.draw.line(panel_surf, SEP_C, (PXP, sy - 4), (PXP + BW, sy - 4))
    panel_surf.blit(fs.render(f"FPS: {int(clock.get_fps())}   N: {n_p}   Types: {n}", True, LBL_C), (PXP, sy))
    panel_surf.blit(fs.render("L-click: +0.2  R-click: -0.2", True, HINT_C), (PXP, sy + 16))
    panel_surf.blit(fs.render(f"Sim: {SIM_W}x{SIM_H}  Max: {MAX_P}", True, HINT_C), (PXP, sy + 30))

    screen.blit(panel_surf, (SIM_W, 0), area=pygame.Rect(0, -scroll_y, PANEL_W, WIN_H))
    pygame.draw.line(screen, PNL_LINE, (SIM_W, 0), (SIM_W, WIN_H), 2)

    pygame.display.flip()
    clock.tick(60)

pygame.quit()
