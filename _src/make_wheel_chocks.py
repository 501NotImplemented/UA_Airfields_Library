"""Колодка під колесо — зварна сталева, як на кадрах MSFS 2024 (docs/reference/msfs2024/main_gear_chocks.jpg,
ext_4O-AN28_10.jpg, _11.jpg — лише для порівняння; геометрія й текстура власні):
- увігнута пластина під шину (дуга під радіус шини), контактна грань — потертий метал;
- дві бічні рами з круглої труби: нижня рейка, задня стійка, верхня рейка від верху пластини, стійки й розкіс;
- поперечні труби внизу спереду, внизу ззаду, вгорі ззаду і ребро за пластиною;
- задня петля-ручка з прутка навколо колодки;
- бокові вушка з пальцями (кріплення ланцюга);
- зношена червона фарба зі сколами (варіант «stripe» — з білими смугами на бічних рамах і пластині).

Один файл для двох місць (тестувальник 2026-11-28: «використовувати саме цю версію»):
- літак: tools/ground_equip/make_ground_equip.py бере chock_parts() і ставить по дві колодки на основне колесо;
- бібліотека UA_Airfields_Library: копія цього файла в _src/make_wheel_chocks.py, запуск
      python make_wheel_chocks.py [тека виводу]
  пише objects/ground_equipment/wheel_chock_striped.obj, wheel_chock_red.obj, wheel_chocks_pair_striped.obj, wheel_chocks_pair_red.obj і textures/wheel_chocks.png — ті самі
  імена й орієнтація, що в старих (Blender) об'єктів: червоні — колесо з боку −z, контакт на z ≈ 0; пари червоних —
  колеса в центрі, колодки на ±0,30 м, повернуті в різні боки (17° і −12°), зсунуті й відступлені від шини (PAIR); смугасті — колесо з боку +x, контакт на x ≈ +0,21, пара — на ±0,34 м.
Залежності — лише numpy і Pillow. Трикутники — за годинниковою стрілкою (лицьова грань X-Plane).

Локальна система колодки: x — поперек (ширина), y — угору від землі, z — від колеса (контакт пластини з землею
на z = 0). Колесо радіуса TYRE_R стоїть центром у (z = −TYRE_C, y = TYRE_R).
"""
import math
import os
import sys

import numpy as np
from library_paths import object_path, texture_path
from PIL import Image, ImageFilter

TYRE_R = 0.365                     # шина 720×310 (основні Ан-28); для бібліотеки підходить і під Ан-2
GAP = 0.010                        # пластина на 1 см від шини
R_PLATE = TYRE_R + GAP
Y0, Y1 = 0.030, 0.240              # пластина від/до висоти
TYRE_C = math.sqrt(R_PLATE ** 2 - (TYRE_R - Y0) ** 2)
HALF_W = 0.200                     # пів ширини між осями бічних рам
TUBE = 0.011
ROD = 0.008
Z_BACK = 0.40
TEX = 512
# атлас: червона фарба, метал (контакт), біла фарба, темна сталь — по 256×256
REG = {"red": (0, 0), "metal": (256, 0), "white": (0, 256), "steel": (256, 256)}


# ------------------------------------------------------------------ текстура
def _noise(rng, size, scale, octaves=3):
    out = np.zeros((size, size), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        s = max(2, size // max(1, scale >> o))
        n = rng.random((s, s)).astype(np.float32)
        n = np.array(Image.fromarray(n, "F").resize((size, size), Image.BICUBIC))
        out += amp * n; tot += amp; amp *= 0.5
    out /= tot
    return (out - out.min()) / (np.ptp(out) + 1e-9)


def texture(path):
    rng = np.random.default_rng(1128)
    img = np.zeros((TEX, TEX, 3), np.float32)
    base = {"red": (172, 34, 28), "metal": (128, 124, 118), "white": (222, 220, 212), "steel": (58, 58, 60)}
    rust = np.array([112, 60, 34], np.float32)
    for name, (x, y) in REG.items():
        c = np.broadcast_to(np.array(base[name], np.float32), (256, 256, 3)).copy()
        c *= (0.86 + 0.22 * _noise(rng, 256, 64))[..., None]
        if name in ("red", "white"):
            chip = (_noise(rng, 256, 24) > 0.74) & (_noise(rng, 256, 6) > 0.45)
            c[chip] = np.array([70, 66, 62], np.float32) * (0.8 + 0.4 * _noise(rng, 256, 4)[chip])[:, None]
            edge = (_noise(rng, 256, 12) > 0.80)
            c[edge] = c[edge] * 0.55 + rust * 0.45
            dirt = _noise(rng, 256, 40)
            c = c * (1 - 0.25 * dirt[..., None]) + np.array([80, 72, 58]) * 0.25 * dirt[..., None]
        if name == "metal":                                   # подряпини від шин уздовж
            sc = np.zeros((256, 256), np.float32)
            for _ in range(160):
                xi = rng.integers(0, 256); L = rng.integers(30, 256); y0 = rng.integers(0, 256 - L // 2)
                sc[y0:y0 + L, xi] += rng.random() * 0.8
            sc = np.array(Image.fromarray(np.clip(sc * 255, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.7)), np.float32) / 255
            c += 60 * sc[..., None]
            c = c * (1 - 0.35 * _noise(rng, 256, 30)[..., None]) + rust * 0.2 * _noise(rng, 256, 16)[..., None]
        img[y:y + 256, x:x + 256] = c
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(path)


# ------------------------------------------------------------------ геометрія
class Mesh:
    def __init__(self):
        self.v, self.i = [], []

    def uv(self, p, n, mat):
        """Проєкція на площину, найближчу до грані, у квадрат матеріалу (256 px ≈ 0,6 м)."""
        ax = int(np.argmax(np.abs(n)))
        a, b = [k for k in range(3) if k != ax]
        u = min(max(p[a] / 0.6 + 0.5, 0.01), 0.99)
        v = min(max(p[b] / 0.6 + 0.5, 0.01), 0.99)
        x0, y0 = REG[mat]
        return ((x0 + 2 + u * 252) / TEX, 1 - (y0 + 2 + v * 252) / TEX)

    def add(self, p, n, mat):
        p = np.asarray(p, float); n = np.asarray(n, float); n = n / (np.linalg.norm(n) + 1e-12)
        self.v.append((p, n, self.uv(p, n, mat)))
        return len(self.v) - 1

    def tri(self, a, b, c):
        self.i += [a, b, c]

    def tube(self, pts, r, mat, k=10, caps=True):
        pts = [np.asarray(p, float) for p in pts]
        rings = []
        for j, p in enumerate(pts):
            d = pts[min(j + 1, len(pts) - 1)] - pts[max(j - 1, 0)]
            d /= np.linalg.norm(d)
            e1 = np.cross(d, [0, 1.0, 0]) if abs(d[1]) < 0.9 else np.cross(d, [1.0, 0, 0])
            e1 /= np.linalg.norm(e1); e2 = np.cross(d, e1)
            ring = []
            for i in range(k):
                t = 2 * math.pi * i / k
                e = e1 * math.cos(t) + e2 * math.sin(t)
                ring.append(self.add(p + e * r, e, mat))
            rings.append(ring)
        for r0, r1 in zip(rings, rings[1:]):
            for i in range(k):
                a, b, c, d = r0[i], r0[(i + 1) % k], r1[(i + 1) % k], r1[i]
                self.tri(a, b, c); self.tri(a, c, d)
        if caps:
            for ring, p, s in ((rings[0], pts[0], -1), (rings[-1], pts[-1], 1)):
                d = (pts[1] - pts[0]) if s < 0 else (pts[-1] - pts[-2])
                d = d / np.linalg.norm(d) * s
                c = self.add(p, d, mat)
                cr = [self.add(self.v[q][0], d, mat) for q in ring]
                for i in range(k):
                    self.tri(c, cr[i], cr[(i + 1) % k])

    def cyl_x(self, c, r, x0, x1, mat, k=14):
        self.tube([np.array([x0, c[1], c[2]]), np.array([x1, c[1], c[2]])], r, mat, k)

    def quad(self, a, b, c, d, mat):
        n = np.cross(np.asarray(b) - a, np.asarray(c) - a)
        ids = [self.add(p, n, mat) for p in (a, b, c, d)]
        self.tri(ids[0], ids[1], ids[2]); self.tri(ids[0], ids[2], ids[3])

    def finish(self):
        """Обхід за годинниковою відносно нормалей (лицьова грань X-Plane)."""
        for t in range(0, len(self.i), 3):
            a, b, c = self.i[t:t + 3]
            pa, pb, pc = (self.v[q][0] for q in (a, b, c))
            n = self.v[a][1] + self.v[b][1] + self.v[c][1]
            if np.cross(pb - pa, pc - pa) @ n > 0:
                self.i[t + 1], self.i[t + 2] = c, b


def plate_y_at(z):
    """Висота точки дуги пластини над землею на відстані z від контакту."""
    dz = z + TYRE_C
    return TYRE_R - math.sqrt(max(R_PLATE ** 2 - dz ** 2, 0))


def plate_z_at(y):
    return -TYRE_C + math.sqrt(R_PLATE ** 2 - (TYRE_R - y) ** 2)


def chock_parts(stripe=False):
    """Повертає Mesh однієї колодки в локальній системі."""
    m = Mesh()
    paint = "red"
    # пластина: дуга по колу шини, товщина 4 мм; лице до колеса — метал, зворот — фарба
    N = 12
    hw = HALF_W + 0.012
    th = 0.004
    ys = np.linspace(Y0, Y1, N + 1)
    rows_f, rows_b = [], []
    for y in ys:
        z = plate_z_at(y)
        cz, cy = -TYRE_C, TYRE_R
        nrm = np.array([0.0, cy - y, cz - z]); nrm /= np.linalg.norm(nrm)       # до центру колеса
        rows_f.append((np.array([0, y, z]), nrm))
        rows_b.append((np.array([0, y, z]) - nrm * th, -nrm))
    for rows, mat in ((rows_f, "metal"), (rows_b, paint)):
        ids = []
        for p, n in rows:
            ids.append((m.add(p + [-hw, 0, 0], n, mat), m.add(p + [hw, 0, 0], n, mat)))
        for (a0, a1), (b0, b1) in zip(ids, ids[1:]):
            m.tri(a0, a1, b1); m.tri(a0, b1, b0)
    # торці пластини
    for side in (-1, 1):
        for (pf, _), (pb, _), (qf, _), (qb, _) in zip(rows_f, rows_b, rows_f[1:], rows_b[1:]):
            x = np.array([side * hw, 0, 0])
            m.quad(pf + x, pb + x, qb + x, qf + x, paint)
    for (pf, _), (pb, _) in ((rows_f[0], rows_b[0]), (rows_f[-1], rows_b[-1])):
        m.quad(pf + [-hw, 0, 0], pf + [hw, 0, 0], pb + [hw, 0, 0], pb + [-hw, 0, 0], paint)
    side_mat = "white" if stripe else paint
    # бічні рами
    zt, yt = plate_z_at(Y1), Y1
    for sx in (-1, 1):
        x = sx * HALF_W
        P = lambda z, y: np.array([x, y, z])
        yb = TUBE
        m.tube([P(0.004, yb), P(Z_BACK, yb)], TUBE, side_mat)                       # нижня рейка
        m.tube([P(Z_BACK, yb), P(Z_BACK - 0.02, 0.135)], TUBE, paint)               # задня стійка
        m.tube([P(zt + 0.004, yt - 0.004), P(Z_BACK - 0.02, 0.135)], TUBE, side_mat)  # верхня рейка
        for zs in (0.13, 0.25):                                                     # стійки
            ytop = plate_y_at(zs) if zs < zt else yt + (0.135 - yt) * (zs - zt) / (Z_BACK - 0.02 - zt)
            m.tube([P(zs, yb), P(zs, ytop - 0.003)], TUBE * 0.85, paint, k=8)
        m.tube([P(0.05, yb), P(0.25, yt + (0.135 - yt) * (0.25 - zt) / (Z_BACK - 0.02 - zt) - 0.004)], TUBE * 0.8, paint, k=8)
        # вушко з пальцем біля низу пластини, ззовні рами
        m.cyl_x(np.array([0, 0.075, 0.055]), 0.018, x + sx * 0.004, x + sx * 0.026, paint)
        m.cyl_x(np.array([0, 0.075, 0.055]), 0.006, x + sx * 0.026, x + sx * 0.046, "steel", k=8)
        m.cyl_x(np.array([0, 0.075, 0.055]), 0.010, x + sx * 0.040, x + sx * 0.046, "steel", k=8)
    # поперечні труби
    for z, y in ((0.012, TUBE), (Z_BACK, TUBE), (Z_BACK - 0.02, 0.135)):
        m.tube([np.array([-HALF_W, y, z]), np.array([HALF_W, y, z])], TUBE, paint)
    zr = plate_z_at(0.15) + 0.012                                                   # ребро за пластиною
    m.tube([np.array([-HALF_W, 0.15, zr]), np.array([HALF_W, 0.15, zr])], TUBE * 0.8, paint, k=8)
    # задня петля-ручка з прутка
    pts = []
    for i in range(13):
        a = math.pi * i / 12
        pts.append(np.array([-HALF_W * math.cos(a), 0.06 + 0.02 * math.sin(a), Z_BACK + 0.075 * math.sin(a)]))
    pts = [np.array([-HALF_W, 0.06, Z_BACK - 0.03])] + pts + [np.array([HALF_W, 0.06, Z_BACK - 0.03])]
    m.tube(pts, ROD, paint, k=8)
    m.finish()
    return m


# ------------------------------------------------------------------ бібліотека
def placed(parts):
    """[(Mesh, R 3×3, зсув)] → одна вершина/індекси в спільній системі."""
    V, I = [], []
    for mesh, R, t in parts:
        b = len(V)
        V += [(R @ p + t, R @ n, uv) for p, n, uv in mesh.v]
        I += [b + q for q in mesh.i]
    return V, I


def write_obj(path, V, I, tex, extra_header=()):
    out = ["I", "800", "OBJ", "", "TEXTURE\t%s" % tex, *extra_header, "", "POINT_COUNTS\t%d 0 0 %d" % (len(V), len(I)), ""]
    out += ["VT\t%.4f %.4f %.4f\t%.4f %.4f %.4f\t%.5f %.5f" % (*p, *n, u, v) for p, n, (u, v) in V]
    full = len(I) - len(I) % 10
    out += ["IDX10\t" + " ".join(map(str, I[j:j + 10])) for j in range(0, full, 10)]
    out += ["IDX\t%d" % x for x in I[full:]]
    out += ["", "ATTR_LOD\t0 150", "ATTR_shiny_rat\t0.3", "TRIS\t0 %d" % len(I), ""]
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write("\n".join(out))


def rot_y(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


# розстановка пари біля колеса (як роблять на стоянці й як ставить свої колодки X-Plane): не строго одна навпроти
# одної — помітний поворот у різні боки, зсув уздовж осі колеса й відступ від шини, щоб повернутий кут не заходив у неї
PAIR = ((17.0, 0.07, 0.00), (-12.0, -0.05, 0.03))       # (поворот °, зсув уздовж осі колеса м, додатковий відступ м)
TYRE_HALF_W = 0.16


def pair_transforms(dist):
    """Дві колодки навколо колеса в початку координат (вісь колеса — x, колодки по ±z на відстані dist до контакту).
    Повертає [(R, t)] для локальної системи колодки."""
    out = []
    for side, (yaw, dx, extra) in zip((1, -1), PAIR):
        back = abs(math.sin(math.radians(yaw))) * TYRE_HALF_W + extra
        R = rot_y(yaw) if side > 0 else rot_y(180 + yaw)
        out.append((R, np.array([dx, 0.0, side * (dist + back)])))
    return out


def library():
    texture(texture_path("wheel_chocks.png"))
    red, striped = chock_parts(False), chock_parts(True)
    I3 = np.eye(3)
    # червоні: колесо з боку −z, контакт z = 0; пара — колесо в центрі, колодки на ±0,30 м (як старі)
    write_obj(object_path("ground_equipment/wheel_chock_red.obj"), *placed([(red, I3, np.zeros(3))]), "../../textures/wheel_chocks.png")
    # пари стоять не строго одна навпроти одної (тестувальник: «під кутами, як дефолтні chocks X-Plane»):
    # невеликий поворот навколо точки контакту і зсув уздовж осі колеса
    write_obj(object_path("ground_equipment/wheel_chocks_pair_red.obj"), *placed([(red, R, t) for R, t in pair_transforms(0.30)]), "../../textures/wheel_chocks.png")
    # смугасті: колесо з боку +x, контакт на x = +0,213 (локальна +z → світова −x); пара — колесо в центрі, ±0,336 м
    Rx = rot_y(-90)                      # локальна z → −x
    write_obj(object_path("ground_equipment/wheel_chock_striped.obj"), *placed([(striped, Rx, np.array([0.213, 0, 0]))]), "../../textures/wheel_chocks.png")
    Q = rot_y(90)                        # пара смугастих: колесо в центрі, вісь колеса — z, колодки по ±x
    write_obj(object_path("ground_equipment/wheel_chocks_pair_striped.obj"), *placed([(striped, Q @ R, Q @ t) for R, t in pair_transforms(0.336)]),
              "../../textures/wheel_chocks.png")
    print("ok wheel_chock_red, wheel_chock_striped, wheel_chocks_pair_red, wheel_chocks_pair_striped, wheel_chocks.png")


if __name__ == "__main__":
    library()
