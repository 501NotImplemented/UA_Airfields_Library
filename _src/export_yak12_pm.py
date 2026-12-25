"""Як-12А і PZL-101 Gawron для Plane Maker: окремі OBJ8 з анімацією, фотореалістична панель із рухомими стрілками, .blend з точками повороту.
Запуск: python export_yak12_pm.py <тека текстур make_yak12> <тека рендерів панелі> <тека виводу> [варіанти]
Рендери панелі (board, g_*, n_*, card_*, over_*) робить panel_render.py серед інструментів бібліотеки. У пакет бібліотеки результат не входить."""
import math
import os
import pickle
import shutil
import sys

SRC, REN, OUT = (os.path.abspath(a) for a in sys.argv[1:4]); VAR = sys.argv[4:] or ['yak12a', 'pzl101_gawron']; sys.argv = ['x', SRC]
import numpy as np
from PIL import Image

import make_skp11 as Z
import make_yak12 as M
import yak12_cabin as Q
import yak12_parts as Y
from asset_kit import Mesh
from xpobj import write_obj8
from yak12_parts import SC, Hk, V3, Yk

LB, FT = 2.2046226, .3048; IN = 'sim/cockpit2/gauges/indicators/'; EN = 'sim/cockpit2/engine/indicators/'; WG = 'sim/flightmodel2/wing/'
FLAP, AIL, HST, VST = {'l': 0, 'r': 1}, {'yak12a': {'l': 2, 'r': 3}, 'pzl101_gawron': {'l': 0, 'r': 1}}, {'l': 9, 'r': 8}, 10; TAILW, MAINW = 2, {'l': 1, 'r': 0}
# таблиці шкал: значення на циферблаті -> кут; тут множник до одиниць X-Plane
EXPR = {'speed0': (IN + 'airspeed_kts_pilot', 1 / 1.852), 'vario0': (IN + 'vvi_fpm_pilot', 60 / FT), 'turn0': (IN + 'turn_rate_roll_deg_pilot', 1), 'three0': (EN + 'oil_temperature_deg_C[0]', 1), 'three1': (EN + 'fuel_pressure_psi[0]', 14.2233), 'three2': (EN + 'oil_pressure_psi[0]', 14.2233), 'tacho0': (EN + 'engine_speed_rpm[0]', 1), 'cht0': (EN + 'CHT_deg_cel[0]', 1), 'carb0': (EN + 'carburetor_temperature_C[0]', 1), 'fuel0': ('sim/cockpit2/fuel/fuel_quantity[0]', .72),
        'alt0': (IN + 'altitude_ft_pilot', 1 / FT), 'alt1': (IN + 'altitude_ft_pilot', 1 / FT), 'va0': ('sim/cockpit2/electrical/battery_amps[0]', 1), 'manif0': (EN + 'MPR_in_hg[0]', 1 / 25.4), 'clock0': ('sim/time/local_time_sec', 3600), 'clock1': ('sim/time/local_time_sec', 60), 'clock2': ('sim/time/local_time_sec', 1), 'air0': (None, 1)}
WRAP = {'alt0': 12, 'clock0': 2, 'clock1': 24, 'clock2': 1440}                                # скільки обертів покрити
NM = 'normal', 'metal'
o3 = lambda p: (float(p[0]), float(p[2]), float(-p[1])); fm = lambda a: ' '.join('%.5f' % v for v in a); USED = set()


def dr(n): USED.add(n.split('[')[0]); return n


def rot(ax, a0, a1, v0, v1, d): return f'ANIM_rotate {fm(o3(ax))} {a0:.3f} {a1:.3f} {v0:g} {v1:g} {dr(d)}'


def shift(p): q = fm(o3(p)); return f'ANIM_trans {q} {q} 0 0 none'


def motion(name, i, v):
    """рядки анімації частини: рух навколо осі в точці повороту"""
    mv = i['move']; ax = np.array(i['axis'], float); ax = ax * np.sign(ax[np.abs(ax).argmax()]); q = name[-1]; pv = i['pivot']; T = lambda a, b, v0, v1, d: f'ANIM_trans {fm(o3(a))} {fm(o3(b))} {v0:g} {v1:g} {dr(d)}'; z = (0, 0, 0)
    R = {'flap': lambda: [rot(ax, -60, 60, -60, 60, f'{WG}flap1_deg[{FLAP[q]}]')], 'aileron': lambda: [rot(ax, -60, 60, -60, 60, f'{WG}aileron1_deg[{AIL[v][q]}]')], 'elevator': lambda: [rot(ax, -60, 60, -60, 60, f'{WG}elevator1_deg[{HST[q]}]')], 'rudder': lambda: [rot(ax, -60, 60, -60, 60, f'{WG}rudder1_deg[{VST}]')], 'tab': lambda: [rot(ax, -15, 15, -1, 1, 'sim/cockpit2/controls/elevator_trim')],
         'slat': lambda: [T(z, (0, .075, -.045), 0, 1, 'sim/flightmodel2/controls/slat1_deploy_ratio')], 'prop': lambda: [rot(ax, 0, 360, 0, 360, 'sim/flightmodel2/engines/prop_rotation_angle_deg[0]')], 'wheel': lambda: [rot(ax, 0, -360, 0, 360, f'sim/flightmodel2/gear/tire_rotation_angle_deg[{MAINW[q]}]')], 'tailwheel': lambda: [rot(ax, 0, -360, 0, 360, f'sim/flightmodel2/gear/tire_rotation_angle_deg[{TAILW}]')], 'tailsteer': lambda: [rot(ax, 60, -60, -60, 60, f'sim/flightmodel2/gear/tire_steer_actual_deg[{TAILW}]')],
         'door': lambda: [rot(ax, 0, 75 * i['side'], 0, 1, f'sim/flightmodel2/misc/door_open_ratio[{0 if q == "l" else 1}]')], 'baggage': lambda: [rot(ax, 0, 100, 0, 1, 'sim/flightmodel2/misc/door_open_ratio[2]')], 'yoke': lambda: [T(z, -.13 * ax, 0, 1, 'sim/cockpit2/controls/yoke_pitch_ratio'), T(z, .07 * ax, 0, -1, 'sim/cockpit2/controls/yoke_pitch_ratio'), rot(ax, -90, 90, -1, 1, 'sim/cockpit2/controls/yoke_roll_ratio')], 'pedal': lambda: [rot(ax, 15 * i['side'], -15 * i['side'], -1, 1, 'sim/cockpit2/controls/yoke_heading_ratio')],
         'trimwheel': lambda: [rot(ax, -540, 540, -1, 1, 'sim/cockpit2/controls/elevator_trim')], 'flaplever': lambda: [rot(ax, 0, 45, 0, 1, 'sim/cockpit2/controls/flap_handle_deploy_ratio')], 'slide': lambda: [T(z, (0, .07, 0), 0, 1, f'sim/cockpit2/engine/actuators/{name}_ratio[0]')]}
    if mv == 'slat' and v != 'yak12a': return []                                             # у Gawron передкрилок нерухомий, зі сталою щілиною
    if mv == 'yoke': i['note'] = 'хід на себе 0,13 м, від себе 0,07 м'
    return [shift(pv), *R[mv](), shift(-pv)]


def write(path, segs, tex, nml=None, lit=None, header=(), attrs=()):
    """segs: [(сітка, рядки анімації, рядки атрибутів)]; закриває ANIM_end перед наступною частиною"""
    L, opened = [], 0
    for m, an, at in segs:
        if not m.tris: continue
        L.append((m, ['ANIM_end'] * opened + list(at) + (['ANIM_begin'] + an if an else []))); opened = 1 if an else 0
    n = write_obj8(path, [(0, 0, L)], tex, nml, lit, header, attrs)
    if opened: open(path, 'a').write('ANIM_end\n')
    return n


def quad(c, r, box, n=0):
    """квадрат (n=0) або диск на n кутів площиною до пілота; box - ділянка текстури u0, v0, u1, v1; r - півсторона"""
    m = Mesh(); u0, v0, u1, v1 = box; N = (0, -1, 0); A = [(-1, -1), (1, -1), (1, 1), (-1, 1)] if not n else [(math.cos(2 * math.pi * i / n), math.sin(2 * math.pi * i / n)) for i in range(n)]; V = [(np.array([c[0] + r * a, c[1], c[2] + r * b]), N, (u0 + (u1 - u0) * (a + 1) / 2, v0 + (v1 - v0) * (b + 1) / 2)) for a, b in A]; m.tris += [(V[0], V[i], V[i + 1]) for i in range(1, len(V) - 1)]; return m


def sheets(d):
    """аркуші панелі: плита, циферблати 4 x 4, стрілки й картушки; повертає ділянки"""
    lum = lambda a: np.clip((a.min(-1) - 105) / 70, 0, 1)[..., None] * np.array((255, 214, 150)); B = Image.new('RGB', (4096, 2048), (30, 30, 31)); b = Image.open(f'{REN}/board.png').convert('RGB'); B.paste(b, (0, 0)); B.save(f'{d}/yak12_panel.png', optimize=True); a = np.zeros((2048, 4096, 3)); k = 4096 / 1650
    A = np.asarray(B, float)
    for x0, y0, x1, y1 in ((1306, 494, 1452, 534), (1306, 612, 1452, 650)): q = tuple(slice(int((y0 - 205) * k), int((y1 - 205) * k)) if j == 0 else slice(int(x0 * k), int(x1 * k)) for j in (0, 1)); a[q] = A[q] * np.clip((A[q].max(-1, keepdims=True) - 60) / 60, 0, 1)
    Image.fromarray(a.clip(0, 255).astype(np.uint8)).resize((2048, 1024), 1).save(f'{d}/yak12_panel_LIT.png', optimize=True)
    G = Image.new('RGB', (4096, 4096)); C = {}
    for i, g in enumerate(q[3] for q in Q.GAUGES): x, y = i % 4 * 1024, i // 4 * 1024; G.paste(Image.open(f'{REN}/g_{g}.png').convert('RGB'), (x, y)); C[g] = (x / 4096, 1 - (y + 1024) / 4096, (x + 1024) / 4096, 1 - y / 4096)
    G.save(f'{d}/yak12_gauges.png', optimize=True); Image.fromarray(lum(np.asarray(G, float)).astype(np.uint8)).resize((2048, 2048), 1).save(f'{d}/yak12_gauges_LIT.png', optimize=True)
    N = np.zeros((4096, 4096, 4)); N[..., :3] = 60; H = {}; names = [l.split() for l in open(f'{REN}/needles.txt')]

    def put(name, im, x, y, s): a = np.asarray(im.convert('RGBA').resize((s, s), 1), float); a[a[..., 3] < 2, :3] = (np.array((230, 226, 205)) if s == 512 else 60); N[y:y + s, x:x + s] = a; H[name] = ((x + 1) / 4096, 1 - (y + s - 1) / 4096, (x + s - 1) / 4096, 1 - (y + 1) / 4096)
    for i, (n, *_) in enumerate(names): put(n, Image.open(f'{REN}/n_{n}.png'), i % 8 * 512, i // 8 * 512, 512)
    for i, n in enumerate(('card_gyro', 'over_gyro', 'card_horizon', 'over_horizon')):
        im = Image.open(f'{REN}/{n}.png').convert('RGBA')
        if n.startswith('over'): a = np.asarray(im).copy(); y, x = np.mgrid[0:a.shape[0], 0:a.shape[1]]; a[np.hypot(x - a.shape[1] / 2 + .5, y - a.shape[0] / 2 + .5) > a.shape[1] / 2 / 1.01 * 1.0, 3] = 0; im = Image.fromarray(a)
        put(n, im, i * 1024, 2048, 1024)
    y, x = np.mgrid[0:512, 0:512] / 511.; g = np.zeros((512, 512, 4)); g[..., :3] = (214, 224, 232); g[..., 3] = 6 + 26 * np.clip(1 - np.abs(x * .8 + y - .45) * 5, 0, 1) ** 2 + 14 * np.clip(1 - np.abs(x * .8 + y - .80) * 9, 0, 1) ** 2; put('glass', Image.fromarray(g.astype(np.uint8)), 3584, 1536, 512); N[1536:2048, 3584:4096] = g
    Image.fromarray(N.clip(0, 255).astype(np.uint8), 'RGBA').save(f'{d}/yak12_needles.png', optimize=True); q = lum(N[..., :3]) * (N[..., 3:] > 128); q[1536:2048, 3584:] = 0; Image.fromarray(q.astype(np.uint8)).resize((2048, 2048), 1).save(f'{d}/yak12_needles_LIT.png', optimize=True)
    Image.fromarray(np.full((64, 64, 4), (128, 128, 0, 96), np.uint8), 'RGBA').save(f'{d}/yak12_panel_NML.png'); return C, H, {n: tuple(map(float, r)) for n, *r in names}


def instruments(C, H, NP, SCALE):
    """циферблати (диски з рендера) і рухомі шари"""
    dial, mov = Mesh(), []; base = lambda x, y, d: Q.pp(x, y, d) if y < 690 else np.array([Q.pp(x, y)[0], Yk(195.6) - d, Q.pp(x, y)[2]]); HUB = {'cht': [((0, 0), .40)], 'three': [((0, -.10), .20), ((-.5, .36), .20), ((.5, .36), .20)]}
    for x, y, r, g in Q.GAUGES:
        R = r * .000706; u0, v0, u1, v1 = C[g]; cu, cv = (u0 + u1) / 2, (v0 + v1) / 2; s = (u1 - u0) / 2.6; dial.tris += quad(base(x, y, .0006), R, (cu - s, cv - s, cu + s, cv + s), 64).tris; c = base(x, y, 0.); up = lambda d: c - (0, d, 0)
        if g == 'gyro': mov += [('gyro_card', quad(up(.0012), R, H['card_gyro'], 64), [shift(up(.0012)), 'ANIM_rotate_begin 0 0 -1 ' + dr(IN + 'heading_vacuum_deg_mag_pilot'), 'ANIM_rotate_key 0 0', 'ANIM_rotate_key 360 -360', 'ANIM_rotate_end', shift(-up(.0012))]), ('gyro_mask', quad(up(.0048), R * 1.01, H['over_gyro']), [])]
        elif g == 'horizon':                                                                 # тло (небо й земля без шкали) лише кренить; смуга зі шкалою ще й рухається за тангажем і завжди краями під ободом
            l, b, w, t = H['card_horizon']; uo, vo, ur = (l + w) / 2, (b + t) / 2, (w - l) / 2 * .97; roll = lambda q: [shift(q), 'ANIM_rotate_begin 0 0 -1 ' + dr(IN + 'roll_vacuum_deg_pilot'), 'ANIM_rotate_key -180 180', 'ANIM_rotate_key 180 -180', 'ANIM_rotate_end']; lim, top_ = .28, .56
            tr = ['ANIM_trans_begin ' + dr(IN + 'pitch_vacuum_deg_pilot'), *[f'ANIM_trans_key {v} 0 {y * R:.5f} 0' for v, y in ((-90, lim), (-16.4, lim), (16.4, -lim), (90, -lim))], 'ANIM_trans_end']
            for nm, dd, uvf, wid, rows, an in (('horizon_back', .0010, lambda a, e: (.35 + .15 * (a + 1), (.25 + .3 * abs(e)) * (1 if e > 0 else -1)), lambda e: math.sqrt(max(.92 ** 2 - e * e, 0)), ((-.92, -.0001), (.0001, .92)), []), ('horizon_band', .0016, lambda a, e: (a, e), lambda e: min(.92, math.sqrt(1.15 ** 2 - (abs(e) + lim) ** 2)), ((-top_, 0), (0, top_)), tr)):
                m = Mesh(); q = up(dd); vt = lambda a, e: ((q[0] + a * R, q[1], q[2] + e * R), (0, -1, 0), (uo + uvf(a, e)[0] * ur, vo + uvf(a, e)[1] * ur))
                for e0, e1 in rows:
                    E = np.linspace(e0, e1, 17)
                    for a, c_ in zip(E[:-1], E[1:]): A, B_, C_, D_ = vt(-wid(a), a), vt(wid(a), a), vt(wid(c_), c_), vt(-wid(c_), c_); m.tris += [(A, B_, C_), (A, C_, D_)]
                Z.tidy(m); mov.append((nm, m, roll(q) + an + [shift(-q)]))
            mov.append(('horizon_mask', quad(up(.0048), R * 1.01, H['over_horizon']), []))
        if g == 'turn': cx, cy, rr = NP['ball']; q = np.array([cx, c[1] - .0032, Hk(176.2) + cy]); pv = q + (0, 0, 1.05 * R); mov.append(('slip_ball', quad(q, rr, H['ball']), [shift(pv), 'ANIM_rotate_begin 0 0 -1 ' + dr(IN + 'slip_deg'), 'ANIM_rotate_key -10 20', 'ANIM_rotate_key 10 -20', 'ANIM_rotate_end', shift(-pv)]))
        for i, e in enumerate(SCALE.get(g, [])):
            n = f'{g}{i}'; d, k = EXPR[n]; cx, cy, rr = NP[n]; q = np.array([cx, c[1] - .0020 - .0007 * i, Hk(176.2) + cy]); tb = e[5]; a0, v0 = tb[0][1], tb[0][0]; an = []
            if d is None: an = [shift(q), f'ANIM_rotate 0 0 -1 {np.interp(50, *zip(*tb)):.2f} {np.interp(50, *zip(*tb)):.2f} 0 0 none', shift(-q)]
            else:
                keys = [(v * k, a) for v, a in tb] if n not in WRAP else [(0, 0), (tb[-1][0] * k * WRAP[n], tb[-1][1] * WRAP[n])]
                if n not in WRAP: keys = [(keys[0][0] - abs(keys[-1][0] - keys[0][0]), keys[0][1]), *keys, (keys[-1][0] + abs(keys[-1][0] - keys[0][0]) * 9, keys[-1][1])]   # упори шкали
                an = [shift(q), 'ANIM_rotate_begin 0 0 -1 ' + dr(d), *[f'ANIM_rotate_key {v:.4f} {a:.3f}' for v, a in keys], 'ANIM_rotate_end', shift(-q)]
            mov.append((f'needle_{n}', quad(q, rr, H[n]), an))
        for (hx, hy), hr in HUB.get(g, [((0, 0), .083)] if g not in ('gyro', 'horizon', 'fuel') else [((0, .26), .083)] if g == 'fuel' else []):   # ковпачок над стрілкою - вирізка з того ж рендера
            if g in ('carb', 'va'): hy = {'carb': .12, 'va': .20}[g]
            if g == 'air': hy = .05
            dial.tris += quad(c + np.array([hx * R, -.0044, -hy * R]), hr * R, (cu + (hx - hr) * s, cv + (-hy - hr) * s, cu + (hx + hr) * s, cv + (-hy + hr) * s), 32).tris
    gl = Mesh(); [gl.tris.extend(quad(base(x, y, .0072), r * .000706 * 1.02, H['glass'], 48).tris) for x, y, r, g in Q.GAUGES]; return dial, mov, gl


def package(v, sh, SCALE):
    d = f'{OUT}/{v}/objects'; os.makedirs(d, exist_ok=True); C, H, NP = sh; gaw = v != 'yak12a'; Z.LOW = False; M.K.name = M.K.nml = v; M.K.bind(); P = M.parts(v, cabin=False); [Z.tidy(q) for a in P.d.values() for q in a]
    for f in (f'{v}.png', f'{v}_NML.png'): shutil.copy(f'{SRC}/textures/{f}', d)
    for f in os.listdir(OUT + '/_shared'): shutil.copy(f'{OUT}/_shared/{f}', d)
    M.KC.bind(); I = Y.Parts(); Q.interior(I, M.F[v], gaw); [Z.tidy(q) for a in I.d.values() for q in a]; M.K.bind(); rep = {}

    def anim(S, n):
        i = S.info.get(n)
        if not i: return []
        par = anim(S, i['parent']) if i.get('parent') else []; return par + motion(n, i, v)
    ext = [n for n in P.d if n != 'propeller']; sh_ = ['ATTR_shiny_rat 0.6']
    rep['exterior'] = write(f'{d}/{v}_exterior.obj', [(P.d[n][0], anim(P, n), ()) for n in ext], f'{v}.png', f'{v}_NML.png'); rep['prop'] = write(f'{d}/{v}_prop.obj', [(P.d['propeller'][0], anim(P, 'propeller'), ())], f'{v}.png', f'{v}_NML.png'); rep['glass'] = write(f'{d}/{v}_glass.obj', [(P.d[n][1], anim(P, n), ()) for n in P.d], f'{v}.png', f'{v}_NML.png', None, ('BLEND_GLASS',))
    rep['cabin'] = write(f'{d}/{v}_cabin.obj', [(I.d[n][0], anim(I, n), ()) for n in I.d if n != 'panel'], 'yak12_cabin.png', 'yak12_cabin_NML.png')
    pm = Mesh(); X, Zt, pk = lambda p: .5 + p[0] / 1.165, Hk(176.2), .000706                 # вся панель - проєкція рендера спереду
    for t in I.d['panel'][0].tris: pm.tris.append(tuple((p, n, (min(max(X(p), .001), .999), 1 - min(max(((Zt - p[2]) / pk + 210 - 205) / 1650 * 2, .001), .782))) for p, n, _ in t))
    I.d['panel'][0].tris[:] = pm.tris; lit = ['ATTR_light_level 0 1 ' + dr('sim/cockpit2/electrical/instrument_brightness_ratio[0]')]; dial, mov, gl = instruments(C, H, NP, SCALE)
    rep['panel'] = write(f'{d}/{v}_panel.obj', [(pm, [], lit)], 'yak12_panel.png', 'yak12_panel_NML.png', 'yak12_panel_LIT.png'); rep['gauges'] = write(f'{d}/{v}_gauges.obj', [(dial, [], lit)], 'yak12_gauges.png', None, 'yak12_gauges_LIT.png'); rep['needles'] = write(f'{d}/{v}_needles.obj', [(m, a, lit if k == 0 else ()) for k, (_, m, a) in enumerate(mov)] + [(gl, [], ())], 'yak12_needles.png', None, 'yak12_needles_LIT.png')
    # дані для .blend: кожна частина окремим об'єктом з початком у точці повороту
    B = []
    for S, t in ((P, v), (I, 'yak12_cabin')):
        for n, (a, g) in S.d.items():
            i = S.info.get(n, {})
            for m, sfx, tx in ((a, '', 'yak12_panel' if n == 'panel' else t), (g, '_glass', t)):
                if m.tris: B.append(dict(name=n + sfx, tris=np.array([[(*q[0], *q[1], *q[2]) for q in tr] for tr in m.tris], np.float32), tex=tx, pivot=tuple(map(float, i.get('pivot', (0, 0, 0)))), axis=tuple(map(float, i['axis'])) if i else None, move=i.get('move', ''), rng=str(i.get('rng', '')), parent=i.get('parent'), glass=bool(sfx)))
    for n, m, a in [('dials', dial, []), *mov, ('dial_glass', gl, [])]:
        pv = tuple(np.mean([q[0] for t in m.tris for q in t], 0)) if a else (0, 0, 0); B.append(dict(name=n, tris=np.array([[(*q[0], *q[1], *q[2]) for q in tr] for tr in m.tris], np.float32), tex='yak12_gauges' if n == 'dials' else 'yak12_needles', pivot=tuple(map(float, pv)), axis=(0., 1., 0.) if a else None, move='needle' if a else '', rng='', parent=None, glass=n != 'dials'))
    pickle.dump(B, open(f'{OUT}/_{v}.pkl', 'wb')); return P, I, rep


def geometry(v, P, I, rep):
    """таблиці для Plane Maker: перерізи фюзеляжу, крило, оперення, колеса, частини"""
    F, W, T, FN = M.F[v], M.W[v], M.T[v], M.FN[v]; L = []; w = L.append; f1 = lambda a: ('%.3f' % a).replace('.', ','); ft = lambda a: ('%.2f' % (a / FT)).replace('.', ',')
    w('### Файли\n\n| OBJ | вершин | трикутників |\n|---|---|---|'); [w(f'| `{v}_{k}.obj` | {a} | {b} |') for k, (a, b) in rep.items()]
    w('\n### Перерізи фюзеляжу\n\nВідстань від початку координат уздовж літака (назад - плюс, як у Plane Maker), низ, верх і півширина.\n\n| ст. | назад, м (фут) | низ z, м | верх z, м | півширина, м (фут) |\n|---|---|---|---|---|')
    for i, x in enumerate((131, 165, 190, 205, 222, 250, 300, 345, 390, 440, 500, 560, 620, 680, 740, 788)):
        S = F.A if x < 204 else F.B; q = S.pos(np.full(81, Yk(x)), np.linspace(0, 1, 81)); w(f'| {i + 1} | {f1(-Yk(x))} ({ft(-Yk(x))}) | {f1(q[:, 2].min())} | {f1(q[:, 2].max())} | {f1(q[:, 0].max())} ({ft(q[:, 0].max())}) |')
    w('\n### Крило, оперення, колеса\n\n| поверхня | хорда корінь → кінець, м | розмах половини, м | передня кромка, м назад | висота z, м |\n|---|---|---|---|---|')

    def row(nm, fo, a, b):
        a, b = np.array([float(a)]), np.array([float(b)]); c = lambda s: float((fo.trail(s) - fo.lead(s))[0]) / SC; e = lambda s: float(-Yk(fo.lead(s))[0]); z = lambda s: float(np.mean([fo.at(s, fo.lead(s) + 40, k, 1)[0][2] for k in (1, -1)])); w(f'| {nm} | {f1(c(a))} → {f1(c(b))} | {f1(a[0] / SC)} → {f1(b[0] / SC)} | {f1(e(a))} → {f1(e(b))} | {f1(z(a))} → {f1(z(b))} |')
    if v == 'yak12a': row('крило, центральна (прямокутна) частина', W, 75, 325); row('крило, трапецієвидна консоль', W, 325, 552)
    else: row('крило', W, 75, 580)
    row('стабілізатор', T, 40, 165); w('\nПрофіль крила - Clark Y (у коді `clark`), відносна товщина близько 12 %, установка 1,2° (уже врахована в сітці).')
    w('\n| точка | x, м | назад, м | z, м |\n|---|---|---|---|')
    for n, S, k in (('вісь гвинта', P, 'propeller'), ('праве колесо, вісь', P, 'wheel_r'), ('ліве колесо, вісь', P, 'wheel_l'), ('хвостове колесо, вісь', P, 'tailwheel'), ('вертлюг хвостового колеса', P, 'tailwheel_fork')): a = S.info[k]['pivot']; w(f'| {n} | {f1(a[0])} | {f1(-a[1])} | {f1(a[2])} |')
    e = V3(258, 158, -27); w(f'| око пілота (припущення) | {f1(e[0])} | {f1(-e[1])} | {f1(e[2])} |')
    w('\n### Рухомі частини\n\n| частина | точка повороту x; назад; z, м | вісь (x; уперед; угору) | рух | межі |\n|---|---|---|---|---|')
    for S in (P, I):
        for n, i in S.info.items(): a, x = i['pivot'], i['axis']; w(f'| `{n}` | {f1(a[0])}; {f1(-a[1])}; {f1(a[2])} | {f1(x[0])}; {f1(x[1])}; {f1(x[2])} | {i["move"]} | {" … ".join(map(str, i["rng"])) if "rng" in i else ""}{"; " + i["note"] if "note" in i else ""} |')
    return '\n'.join(L)


if __name__ == '__main__':
    DIALS = open(os.path.join(REN, '..', 'dials.py'), encoding='utf-8').read(); ns = {}; exec(DIALS[DIALS.index('SCALE = {'):DIALS.index('ang = ')], ns); sh = OUT + '/_shared'; os.makedirs(sh, exist_ok=True); C = sheets(sh)
    M.KC.bind(); Q.paint_cabin(M.KC); M.KC.save(1); [shutil.move(f'{SRC}/textures/{f}', f'{sh}/{f}') for f in ('yak12_cabin.png', 'yak12_cabin_NML.png')]; doc = {}
    for v in VAR: r = package(v, C, ns['SCALE']); doc[v] = geometry(v, *r); print(v, r[2])
    pickle.dump(doc, open(f'{OUT}/_doc.pkl', 'wb')); t = open('C:/Program Files (x86)/Steam/steamapps/common/X-Plane 12/Resources/plugins/DataRefs.txt', encoding='utf-8', errors='replace').read(); have = {l.split('\t')[0] for l in t.splitlines()}; print('datarefs', len(USED), 'немає в DataRefs.txt:', sorted(USED - have)); shutil.rmtree(sh)
