"""UA_Airfields_Library: An-2 ground equipment.
  an2_service_stairs  - wheeled engine/upper-wing service platform (top 2.4 m), grey-green with yellow/black edges
  an2_towbar          - tubular tow bar (водило) lying on the ground
  fire_ext_cart       - wheeled foam extinguisher (ОВП-100 style), red
  engine_heater_cart  - engine pre-heater cart (МП-85 style) with flexible duct
usage: python3 make_an2_equipment.py [тека виводу]  -> objects/ground_equipment/an2_*.obj, engine_heater_cart.obj + textures/an2_equipment*.png"""
import os, sys, math
import numpy as np
from PIL import Image, ImageFilter
sys.path.insert(0, os.path.dirname(__file__))
from library_paths import object_path, texture_path
from xpobj import Mesh, write_obj8

T = 1024
rng = np.random.default_rng(23)
# paint regions 256 x 256, v = 0 at ground .. 1 at 3 m (weathering depends on height)
PAINT = {'grey': (0, 0, (104, 116, 104)), 'yellow': (256, 0, (214, 172, 40)), 'red': (512, 0, (176, 36, 30)),
         'white': (768, 0, (220, 220, 214)), 'galv': (0, 256, (150, 154, 156)), 'black': (256, 256, (30, 30, 30)),
         'stripe': (512, 256, None), 'blue': (768, 256, (40, 70, 140))}
TYRE = (256, 512, 512, 768)      # tread: u = one block across a wheel segment, v = across the tyre width
TREAD = (0, 512, 256, 768)       # chequer plate (step / platform top), 1 m
def uvp(x, y): return (x / T, 1 - y / T)
def P(name, fu=0.5, z=1.0):
    x, y, _ = PAINT[name]; fz = min(max(z / 3.0, 0.004), 0.996)
    return uvp(x + 2 + min(max(fu, 0), 1) * 252, y + 254 - fz * 252)
def PF(name):          # function uv for bars/cylinders: (z, side) -> uv
    return lambda z, side=0.5: P(name, side, z)
def tread(fu, fv): return uvp(TREAD[0] + (fu % 1) * 255, TREAD[3] - (fv % 1) * 255)

def textures():
    img = np.zeros((T, T, 3)); nml = np.zeros((T, T, 4)); nml[..., :2] = 128; nml[..., 2] = 10; nml[..., 3] = 90
    def noise(h, w, sc):
        n = rng.normal(0, 1, (h // sc + 2, w // sc + 2)).astype(np.float32)
        n = np.array(Image.fromarray(n, 'F').resize((w, h), Image.BICUBIC)); return (n - n.min()) / (np.ptp(n) + 1e-9)
    RUST = np.array([120, 66, 36.])
    zz = np.linspace(3, 0, 256)[:, None]
    for name, (x, y, col) in PAINT.items():
        if col is None:
            yy, xx = np.mgrid[0:256, 0:256]; band = ((xx + yy) // 32) % 2
            c = np.where(band[..., None] == 0, np.array([214, 172, 40.]), np.array([28, 28, 28.]))
        else:
            c = np.broadcast_to(np.array(col, float), (256, 256, 3)).copy()
        c *= (0.85 + 0.2 * noise(256, 256, 20))[..., None] * (0.95 + 0.07 * noise(256, 256, 3))[..., None]
        if name not in ('black',):
            chip = (noise(256, 256, 5) > 0.78) & (noise(256, 256, 2) > 0.4)
            under = np.array([150, 150, 150.]) if name == 'galv' else RUST
            c[chip] = under * (0.7 + 0.5 * noise(256, 256, 2)[chip])[:, None]
            st = np.zeros((256, 256))
            for i in range(25):
                xi = rng.integers(0, 254); y0 = rng.integers(0, 150); L = rng.integers(20, 120)
                seg = st[y0:y0 + L, xi:xi + 2]; seg += np.linspace(0.6, 0, seg.shape[0])[:, None]
            st = np.array(Image.fromarray((st * 255).clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1))) / 255.
            c = c * (1 - 0.5 * st[..., None]) + RUST * 0.5 * st[..., None]
        g = np.clip((0.5 - zz) / 0.5, 0, 1) * (0.5 + 0.5 * noise(256, 256, 6))
        c = c * (1 - 0.5 * g[..., None]) + np.array([86, 78, 60]) * 0.5 * g[..., None]
        img[y:y + 256, x:x + 256] = c
        if name in ('galv',): nml[y:y + 256, x:x + 256, 2] = 170; nml[y:y + 256, x:x + 256, 3] = 120
    # chequer plate
    x0, y0, x1, y1 = TREAD; h = y1 - y0
    yy, xx = np.mgrid[0:h, 0:h]
    a = ((xx // 12 + yy // 12) % 2 == 0); bump = a & ((np.abs((xx % 12) - (yy % 12)) < 2))
    c = np.broadcast_to(np.array([120, 124, 120.]), (h, h, 3)).copy() * (0.8 + 0.3 * noise(h, h, 8))[..., None]
    c[bump] *= 1.25; img[y0:y1, x0:x1] = c
    gy, gx = np.gradient(bump.astype(float)); nml[y0:y1, x0:x1, 0] = 128 - gx * 120; nml[y0:y1, x0:x1, 1] = 128 + gy * 120
    nml[y0:y1, x0:x1, 2] = 150
    # tyre tread: dark rubber, chevron lugs, worn grey edges, dust
    x0, y0, x1, y1 = TYRE; h = y1 - y0
    yy, xx = np.mgrid[0:h, 0:h] / h
    lug = (np.abs(((xx + np.abs(yy - 0.5) * 0.8) % 0.5) - 0.25) < 0.12) & (np.abs(yy - 0.5) < 0.42)
    c = np.full((h, h, 3), 34.0) * (0.85 + 0.3 * noise(h, h, 6))[..., None]
    c[lug] = c[lug] * 1.5 + 6
    side = np.abs(yy - 0.5) > 0.44; c[side] = c[side] * 0.9 + np.array([70, 66, 58]) * 0.1
    img[y0:y1, x0:x1] = c
    gy, gx = np.gradient(lug.astype(float)); nml[y0:y1, x0:x1, 0] = 128 - gx * 150; nml[y0:y1, x0:x1, 1] = 128 + gy * 150; nml[y0:y1, x0:x1, 3] = 40
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(texture_path('an2_equipment.png'))
    Image.fromarray(np.clip(nml, 0, 255).astype(np.uint8), 'RGBA').save(texture_path('an2_equipment_NML.png'))

def revolve(m, prof, c, axis, N, uvf):
    """surface of revolution. prof: list of (r, a) with a along the axle; c centre; axis 'x' or 'y'.
    uvf(seg_frac 0..1 within one segment, prof_index, k) -> uv. Smooth normals, winding fixed to face outward."""
    cx, cy, cz = c
    def P(r, a, t):
        ct, st = math.cos(t), math.sin(t)
        return np.array((cx + a, cy + r * ct, cz + r * st)) if axis == 'x' else np.array((cx + r * ct, cy + a, cz + r * st))
    def N_(nr, na, t):
        ct, st = math.cos(t), math.sin(t)
        return np.array((na, nr * ct, nr * st)) if axis == 'x' else np.array((nr * ct, na, nr * st))
    pn = []
    for i in range(len(prof)):
        r0, a0 = prof[max(i - 1, 0)]; r1, a1 = prof[min(i + 1, len(prof) - 1)]
        dr, da = r1 - r0, a1 - a0; nr, na = da, -dr; l = math.hypot(nr, na) or 1.0
        pn.append((nr / l, na / l))
    for k in range(N):
        t0, t1 = 2 * math.pi * k / N, 2 * math.pi * (k + 1) / N
        for i in range(len(prof) - 1):
            (ra, aa), (rb, ab) = prof[i], prof[i + 1]
            q = [(P(ra, aa, t0), N_(*pn[i], t0), uvf(0, i, k)), (P(ra, aa, t1), N_(*pn[i], t1), uvf(1, i, k)),
                 (P(rb, ab, t1), N_(*pn[i + 1], t1), uvf(1, i + 1, k)), (P(rb, ab, t0), N_(*pn[i + 1], t0), uvf(0, i + 1, k))]
            for tri in ((q[0], q[1], q[2]), (q[0], q[2], q[3])):
                g = np.cross(tri[1][0] - tri[0][0], tri[2][0] - tri[0][0])
                if np.dot(g, tri[0][1] + tri[1][1] + tri[2][1]) < 0:
                    tri = (tri[0], tri[2], tri[1])
                if np.linalg.norm(g) > 1e-10:
                    m.tris.append(tri)

def wheel(m, x, y, z, r, w, axis='x', N=20, rim='yellow', hub='black'):
    """pneumatic wheel: rounded tyre with tread, sidewalls, dished painted rim, hub with nuts"""
    rr = r * 0.62                       # rim radius
    tyre = [(rr, -w * 0.42), (r * 0.80, -w * 0.50), (r * 0.94, -w * 0.47), (r * 0.99, -w * 0.38), (r, -w * 0.2),
            (r, w * 0.2), (r * 0.99, w * 0.38), (r * 0.94, w * 0.47), (r * 0.80, w * 0.50), (rr, w * 0.42)]
    def tuv(f, i, k):
        if 3 <= i <= 6:                 # tread band
            v = (tyre[i][1] / w + 0.5); return uvp(TYRE[0] + 4 + f * 247, TYRE[3] - 4 - v * 247)
        return P('black', 0.3 + 0.4 * f, 0.25)
    revolve(m, tyre, (x, y, z), axis, N, tuv)
    # rim: rim edge -> dish -> hub, on both sides
    for sgn in (1, -1):
        disc = [(rr, sgn * w * 0.42), (rr * 0.96, sgn * w * 0.30), (rr * 0.55, sgn * w * 0.18), (rr * 0.30, sgn * w * 0.22), (0.0, sgn * w * 0.22)]
        if sgn < 0: disc = disc[::-1]
        revolve(m, disc, (x, y, z), axis, N, lambda f, i, k: P(rim, 0.2 + 0.6 * f, 0.4 + 0.1 * (i % 2)))
        hp = [(rr * 0.22, sgn * w * 0.22), (rr * 0.22, sgn * w * 0.34), (rr * 0.12, sgn * w * 0.40), (0.0, sgn * w * 0.40)]
        if sgn < 0: hp = hp[::-1]
        revolve(m, hp, (x, y, z), axis, 10, lambda f, i, k: P(hub, 0.5, 0.4))
        for k in range(5):                                   # wheel nuts
            t = 2 * math.pi * k / 5; a = sgn * w * 0.24; rn = rr * 0.38
            c0 = (x + a, y + rn * math.cos(t), z + rn * math.sin(t)) if axis == 'x' else (x + rn * math.cos(t), y + a, z + rn * math.sin(t))
            c1 = (c0[0] + sgn * 0.02, c0[1], c0[2]) if axis == 'x' else (c0[0], c0[1] + sgn * 0.02, c0[2])
            m.bar(c0, c1, 0.018 * (r / 0.3), P('galv', 0.5, 0.4))

def castor(m, x, y, z_top, r, w, rim='black'):
    """swivel castor: fork + small wheel (axle along x)"""
    zc = r
    m.bar((x, y, z_top), (x, y, zc + r + 0.03), 0.035, P('black', 0.5, 0.4))
    for sx in (-1, 1):
        m.bar((x + sx * (w / 2 + 0.015), y, zc + r + 0.03), (x + sx * (w / 2 + 0.015), y - 0.03, zc), 0.02, P('black', 0.5, 0.3))
    m.bar((x - w / 2 - 0.02, y, zc + r + 0.03), (x + w / 2 + 0.02, y, zc + r + 0.03), 0.025, P('black', 0.5, 0.4))
    wheel(m, x, y - 0.03, zc, r, w, 'x', N=16, rim=rim, hub='galv')

def an2_service_ladder():
    """platform top 2.4 m (reaches the upper cowling/engine of the An-2), 1.2 x 0.9 m platform with rails on three sides,
    9 chequer-plate steps, 4 castors, stabiliser jacks. Platform faces +y."""
    m = Mesh(); g, y_, st = PF('grey'), PF('yellow'), PF('stripe')
    H, PW, PD, L = 2.4, 1.2, 0.9, 2.6           # height, platform width/depth, base length
    py0, py1 = 0.0, PD                           # platform spans y 0..0.9, stairs go back to -1.7
    # main frame posts under the platform
    for x in (-PW / 2, PW / 2):
        for y in (py0, py1):
            m.bar((x, y, 0.25), (x, y, H), 0.06, g)
        # stair stringers
        m.bar((x, -1.7, 0.25), (x, py0, H), 0.07, g, h=0.16)
        m.bar((x, -1.7, 0.25), (x, py1, 0.25), 0.07, g, h=0.10)          # base rail
        m.bar((x, -1.0, 0.25), (x, -1.0, 1.15), 0.05, g)
        m.bar((x, py0, 0.25), (x, py1, H - 0.05), 0.04, g)                  # diagonal
    for y in (py1, -1.7):
        m.bar((-PW / 2, y, 0.25), (PW / 2, y, 0.25), 0.07, g, h=0.10)
    m.bar((-PW / 2, py1, 1.3), (PW / 2, py1, 1.3), 0.05, g)
    # platform deck with yellow-black kick edge
    m.box(-PW / 2 - 0.03, PW / 2 + 0.03, py0 - 0.03, py1 + 0.03, H - 0.05, H,
          lambda f, p: tread(p[0] + 0.6, p[1]) if f == 't' else st(H, (p[0] + p[1]) * 0.5 % 1))
    # steps
    n = 9
    for k in range(n):
        t = (k + 1) / (n + 1); z = 0.25 + (H - 0.25) * t; y = -1.7 + 1.7 * t
        m.box(-PW / 2 + 0.04, PW / 2 - 0.04, y - 0.13, y + 0.09, z - 0.035, z,
              lambda f, p: tread(p[0], p[1]) if f == 't' else y_(z, 0.5))
    # handrails (yellow): both sides of stairs + platform sides and front (front at 1.0 m, open to the engine side? no: front rail low)
    RH = 1.0
    for x in (-PW / 2, PW / 2):
        m.bar((x, -1.7, 0.25 + RH), (x, py0, H + RH), 0.045, y_)
        m.bar((x, -1.7, 0.25), (x, -1.7, 0.25 + RH), 0.045, y_)
        m.bar((x, py0, H), (x, py0, H + RH), 0.045, y_)
        m.bar((x, py1, H), (x, py1, H + RH), 0.045, y_)
        m.bar((x, py0, H + RH), (x, py1, H + RH), 0.045, y_)
        m.bar((x, py0, H + RH / 2), (x, py1, H + RH / 2), 0.035, y_)
        m.bar((x, -1.7, 0.25 + RH / 2), (x, py0, H + RH / 2), 0.035, y_)
    m.bar((-PW / 2, py1, H + 0.5), (PW / 2, py1, H + 0.5), 0.035, y_)        # low front rail (lean over the cowling)
    # castors + stabiliser jacks
    for x in (-PW / 2, PW / 2):
        for y in (-1.6, py1 - 0.1):
            castor(m, x, y, 0.25, 0.08, 0.045, rim='galv')
        jy = py1 + 0.25
        m.bar((x, py1, 0.3), (x, jy, 0.3), 0.04, g)
        m.bar((x, jy, 0.3), (x, jy, 0.02), 0.03, PF('galv'))
        m.box(x - 0.07, x + 0.07, jy - 0.07, jy + 0.07, 0.0, 0.02, lambda f, p: P('galv', 0.5, 0.1))
    # tow handle at the stair end
    m.bar((-0.3, -1.7, 0.3), (0, -2.4, 0.45), 0.035, g); m.bar((0.3, -1.7, 0.3), (0, -2.4, 0.45), 0.035, g)
    m.bar((-0.15, -2.4, 0.45), (0.15, -2.4, 0.45), 0.035, y_)
    return m

def an2_towbar():
    """An-2 tow bar: ~3.2 m tube, fork for the tail/main gear, towing eye, two small wheels; lies on the ground along +y"""
    m = Mesh(); y_ = PF('yellow')
    m.bar((0, -1.6, 0.18), (0, 1.3, 0.18), 0.07, y_)
    m.bar((0, 1.3, 0.18), (-0.25, 1.65, 0.16), 0.05, y_); m.bar((0, 1.3, 0.18), (0.25, 1.65, 0.16), 0.05, y_)   # fork
    for x in (-0.25, 0.25):
        m.bar((x, 1.65, 0.16), (x, 1.78, 0.16), 0.04, PF('galv'))
    m.bar((-0.18, -1.6, 0.18), (0.18, -1.6, 0.18), 0.05, y_)          # towing eye (square ring)
    m.bar((-0.18, -1.85, 0.18), (0.18, -1.85, 0.18), 0.05, y_)
    m.bar((-0.18, -1.6, 0.18), (-0.18, -1.85, 0.18), 0.05, y_); m.bar((0.18, -1.6, 0.18), (0.18, -1.85, 0.18), 0.05, y_)
    m.bar((-0.3, 0.6, 0.12), (0.3, 0.6, 0.12), 0.04, PF('galv'))
    for x in (-0.32, 0.32):
        wheel(m, x, 0.6, 0.12, 0.12, 0.06, 'x', N=16, rim='yellow')
    return m

def fire_ext_cart():
    """wheeled foam extinguisher (~100 l): red cylinder in a tubular frame, two wheels, hose reel, handle"""
    m = Mesh(); r = PF('red'); bk = PF('black')
    m.cyl(0, 0, 0.32, 1.15, 0.24, lambda u, v: P('red', u, 0.32 + 0.83 * v), lambda u, v: P('red', 0.5, 1.2), N=16)
    m.cyl(0, 0, 1.15, 1.22, 0.24, lambda u, v: P('red', u, 1.2), lambda u, v: P('red', 0.5, 1.2), N=16, r1=0.12)
    m.cyl(0, 0, 1.22, 1.32, 0.06, lambda u, v: P('galv', u, 1.3), lambda u, v: P('galv', 0.5, 1.3), N=8)
    for x in (-0.3, 0.3):
        m.bar((x, 0, 0.3), (x, -0.25, 1.3), 0.035, PF('red'))
        m.bar((x, 0, 0.3), (x, 0.15, 0.05), 0.035, PF('red'))
    m.bar((-0.3, -0.25, 1.3), (0.3, -0.25, 1.3), 0.035, PF('black'))
    m.bar((-0.36, 0, 0.3), (0.36, 0, 0.3), 0.04, PF('galv'))
    for x in (-0.38, 0.38):
        wheel(m, x, 0, 0.3, 0.3, 0.08, 'x', N=16)
    # hose coiled on the side + nozzle
    for k in range(3):
        m.cyl(0.0, 0.0, 0.62 + k * 0.05, 0.66 + k * 0.05, 0.27, lambda u, v: P('black', u, 0.6), None, N=16, caps=False)
    m.bar((0.2, 0.18, 0.7), (0.32, 0.35, 0.5), 0.04, bk)
    return m

def engine_heater_cart():
    """МП-85 engine pre-heater, after photos (nazemka.ru): horizontal yellow heater drum (d 0.70, L 1.23 m) with two black
    straps and a silver fan cap at the front, rectangular fuel tank with two fillers over the rear, blue motor + flywheel and
    coiled black leads at the rear, exhaust stub on top, electrical box on the side, tubular frame, two big wheels at the rear,
    swivel castor at the front with the tow handle folded up. Front = +y."""
    m = Mesh(); yl, bk, gv = PF('yellow'), PF('black'), PF('galv')
    zc, R, y0, y1 = 0.83, 0.35, -0.45, 0.78            # drum axis height, radius, rear/front end
    # drum (axis along y)
    drum = [(0.0, y0), (R * 0.9, y0), (R, y0 + 0.03), (R, y1 - 0.03), (R * 0.97, y1)]
    revolve(m, drum, (0, 0, zc), 'y', 24, lambda f, i, k: P('yellow', (k + f) / 24, zc - R + 2 * R * (0.5 + 0.5 * math.sin(2 * math.pi * (k + f) / 24))))
    cap = [(R * 0.97, y1), (R * 0.95, y1 + 0.06), (R * 0.75, y1 + 0.11), (R * 0.3, y1 + 0.14), (0.0, y1 + 0.145)]
    revolve(m, cap, (0, 0, zc), 'y', 24, lambda f, i, k: P('galv', f, 1.0))
    for ys in (0.12, 0.62):                              # straps
        revolve(m, [(R + 0.012, ys - 0.03), (R + 0.012, ys + 0.03)], (0, 0, zc), 'y', 24, lambda f, i, k: P('black', f, 0.8))
    # frame: two longitudinal rails + cross members at 0.6 m
    for x in (-0.3, 0.3):
        m.bar((x, -0.95, 0.6), (x, 1.0, 0.6), 0.04, bk)
        m.bar((x, -0.2, 0.6), (x * 0.6, -0.2, zc - R + 0.02), 0.035, bk)
        m.bar((x, 0.55, 0.6), (x * 0.6, 0.55, zc - R + 0.02), 0.035, bk)
    for y in (-0.95, -0.2, 0.55, 1.0):
        m.bar((-0.3, y, 0.6), (0.3, y, 0.6), 0.04, bk)
    # rear axle + big wheels (d 0.70)
    m.bar((-0.52, -0.62, 0.35), (0.52, -0.62, 0.35), 0.05, bk)
    for x in (-0.3, 0.3):
        m.bar((x, -0.62, 0.35), (x, -0.62, 0.6), 0.04, bk)
    for x in (-0.6, 0.6):
        wheel(m, x, -0.62, 0.35, 0.35, 0.15, 'x', N=24, rim='yellow')
    # front swivel castor + tow handle folded up
    castor(m, 0.0, 0.95, 0.6, 0.12, 0.07)
    m.bar((0.0, 1.0, 0.6), (0.05, 1.05, 1.2), 0.03, bk); m.bar((0.05, 1.05, 1.2), (0.0, 0.98, 1.62), 0.03, bk)
    m.bar((-0.1, 0.96, 1.62), (0.1, 0.96, 1.62), 0.03, bk); m.bar((-0.1, 0.96, 1.62), (-0.08, 0.98, 1.52), 0.03, bk)
    m.bar((0.1, 0.96, 1.62), (0.08, 0.98, 1.52), 0.03, bk)
    # fuel tank on supports over the rear + two fillers
    m.box(-0.26, 0.26, -0.82, -0.26, 1.06, 1.35, lambda f, p: P('yellow', (p[0] + p[1]) * 0.6 % 1, p[2]))
    for x in (-0.2, 0.2):
        m.bar((x, -0.75, 0.6), (x, -0.75, 1.06), 0.03, bk); m.bar((x, -0.33, zc + R - 0.02), (x, -0.33, 1.06), 0.03, bk)
    for yf in (-0.75, -0.33):
        m.cyl(0.0, yf, 1.35, 1.41, 0.05, lambda u, v: P('yellow', u, 1.4), lambda u, v: P('yellow', 0.5, 1.4), N=10)
    # blower motor (blue) + flywheel + coiled leads at the rear
    m.cyl(0.0, -0.55, 0.6, 0.6, 0.0, lambda u, v: P('blue', u, 0.7), None, N=4, caps=False)
    revolve(m, [(0.0, -0.75), (0.13, -0.75), (0.15, -0.72), (0.15, -0.52), (0.13, -0.49), (0.0, -0.49)], (0, 0, 0.78), 'y', 16,
            lambda f, i, k: P('blue', f, 0.75))
    revolve(m, [(0.0, -0.86), (0.17, -0.86), (0.17, -0.80), (0.0, -0.80)], (0, 0, 0.78), 'y', 16, lambda f, i, k: P('black', f, 0.8))
    for k in range(4):
        revolve(m, [(0.16, -0.95 + 0.0), (0.16, -0.95 + 0.001)], (0.0, 0.0, 0.0), 'y', 3, lambda f, i, k: P('black', 0.5, 0.5)) if False else None
        m.cyl(-0.22, -0.93, 0.48 + k * 0.04, 0.51 + k * 0.04, 0.14, lambda u, v: P('black', u, 0.5), None, N=12, caps=False)
    # exhaust stub with plate on top, electrical box on the side
    m.box(-0.1, 0.1, 0.18, 0.36, zc + R - 0.01, zc + R + 0.02, lambda f, p: P('white', 0.5, 1.2))
    m.cyl(0.0, 0.27, zc + R, zc + R + 0.22, 0.055, lambda u, v: P('galv', u, 1.3), lambda u, v: P('black', 0.5, 1.4), N=12)
    m.box(0.30, 0.42, -0.15, 0.30, 0.48, 0.86, lambda f, p: P('yellow', (p[1] + 0.2) * 1.5 % 1, p[2]))
    m.box(0.42, 0.425, 0.0, 0.12, 0.66, 0.76, lambda f, p: P('black', 0.5, 0.7))       # warning plate
    return m

if __name__ == '__main__':
    textures()
    for name, fn, lod in (('an2_service_stairs', an2_service_ladder, 800), ('an2_towbar', an2_towbar, 400),
                          ('engine_heater_cart', engine_heater_cart, 600)):
        nv, nt = write_obj8(object_path('ground_equipment/' + name + '.obj'), [(fn(), 0, lod)], '../../textures/an2_equipment.png', '../../textures/an2_equipment_NML.png',
                            extra_header=['GLOBAL_specular\t1'])
        print(name, nv, 'verts', nt, 'tris')
