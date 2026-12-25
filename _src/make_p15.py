"""Радар П-15 «Тропа» на ЗІЛ-157: vehicles/p15_khaki (антену розгорнуто), p15_rot_khaki (антена обертається), p15_travel_khaki (похідне положення).

Основа: «ZIL157 P-15 Flat Face radar», Labus (JLabus), CC BY 4.0, https://sketchfab.com/3d-models/zil157-p-15-flat-face-radar-15-372a9b60ec134ed29b881ac6de57e7aa
Зміни: масштаб за базою 4,23 м і колесами, сітку спрощено, дріт антен замінено напівпрозорою текстурою, спільний атлас для трьох станів:
похідне положення - жорсткі перетворення частин антени, взяті з другої машини в джерелі. Осі: x праворуч, y перед, z вгору; колеса на z = 0.
Запуск: 1) blender -b --factory-startup --python make_p15.py -- mesh робоча_тека модель.glb   2) blender ... aircraft_bake.py -- робоча_тека/cfg.json
        3) python make_p15.py paint робоча_тека [тека виводу]"""
import json
import math
import os
import sys

import numpy as np

K, DX = 1.87, 2.98      # масштаб, відстань між двома машинами джерела
WIRE = ('072', '073', '081', '082', '088', '089', '093', '094'); WING = {'069': ('235', 0), '092': ('252', 2)}
TURN = ('067', 'Plane.073'); POLE = ('061', '062', '063', '064'); FEED = ('Cube.181', 'Cube.184', '065', '095'); STOW = ('Cube.882', '480')
BODY, TURNG, FRAME, WINGS, FEEDG, STOWG, NET = 0, 1, 2, 3, 8, 9, 10      # WINGS..WINGS+3: нижні ліве й праве, верхні ліве й праве


def rigid(a, b):
    """жорстке перетворення a -> b (4x4) і найбільша похибка"""
    ca, cb = a.mean(0), b.mean(0); U, _, V = np.linalg.svd((a - ca).T @ (b - cb)); R = V.T @ np.diag([1, 1, np.sign(np.linalg.det(V.T @ U.T))]) @ U.T; M = np.eye(4); M[:3, :3] = R; M[:3, 3] = cb - R @ ca; return M, np.abs(a @ R.T + M[:3, 3] - b).max()


def build(work, glb):
    import bpy
    from mathutils import Matrix
    bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=glb); R0 = Matrix.Scale(K, 4) @ Matrix.Rotation(math.pi, 4, 'Z'); V, keep = {}, []
    for o in [o for o in bpy.data.objects if o.type == 'MESH']:
        o.data = o.data.copy(); o.data.transform(R0 @ o.matrix_world); v = np.empty(len(o.data.vertices) * 3, np.float32); o.data.vertices.foreach_get('co', v); v = v.reshape(-1, 3).astype(float); n = o.name.split('_')[0]; V[n if 'R15' in o.name else o.name] = v; folded = v[:, 0].mean() > -1.45 * K
        if folded and n.replace('Cylinder.', '') not in STOW and n not in STOW or n.replace('Cylinder.', '') in WIRE or n == 'Cylinder.057': bpy.data.objects.remove(o); continue
        o.parent = None; o.matrix_world = Matrix()
        if n == 'Cylinder.068':      # секції щогли в джерелі не торкаються одна одної
            for w in o.data.vertices:
                if w.co.z > 2.63 * K: w.co.z += .05 * K
        if folded: o.data.transform(Matrix.Translation((-DX * K, 0, 0))); v = V[n] = v + (-DX * K, 0, 0)
        keep.append((o, n, v))
    for o in [o for o in bpy.data.objects if o.type != 'MESH']: bpy.data.objects.remove(o)
    m, _ = rigid(V['Cylinder.061'], V['Cylinder.494'] + (-DX * K, 0, 0))
    for i, (o, n, v) in enumerate(keep):      # скоба зі стінки кунга в джерелі поїхала за антеною й висіла в повітрі
        if n.replace('Cylinder.', '') in POLE: o.data.transform(Matrix(m)); keep[i] = (o, n, v @ m[:3, :3].T + m[:3, 3])
    P = np.concatenate([v for _, _, v in keep]); c = np.array([(P[:, 0].min() + P[:, 0].max()) / 2, (P[:, 1].min() + P[:, 1].max()) / 2, P[:, 2].min()]); D = lambda n: V[n if '.' in n else 'Cylinder.' + n] - c; F = lambda n: D(n) + (-DX * K, 0, 0)
    M = np.tile(np.eye(4), (10, 1, 1)); err = []
    for g, a, b in ((TURNG, '067', '233'), (FRAME, '068', '234')): M[g], e = rigid(D(a), F(b)); err.append(e)
    A = M[FRAME]; go = lambda m, p: p @ m[:3, :3].T + m[:3, 3]; mid = go(A, D('073'))[:, 0]; mid = (mid.min() + mid.max()) / 2
    for n, (m, g) in WING.items():
        side = go(A, D(n))[:, 0] > mid
        M[WINGS + g], e = rigid(D(n)[~side], F(m)[~side]); X = np.diag([-1., 1, 1, 1]); X[0, 3] = 2 * mid; M[WINGS + g + 1] = X @ M[WINGS + g] @ np.linalg.inv(A) @ X @ A      # праве крило дзеркальне до лівого: порядок вершин у ньому інший
        p = go(M[WINGS + g + 1], D(n)[side]); q = F(m); err += [e, max(np.linalg.norm(q - v, axis=1).min() for v in p[::7])]
    print('P15 похибка перетворень, м', np.round(err, 4)); rng = np.random.default_rng(1); pts, lab = [], []
    for o, n, v in keep:
        k = n.replace('Cylinder.', ''); g = TURNG if k in TURN else FEEDG if k in FEED else STOWG if k in STOW else WINGS if k in WING else FRAME if 'Green.001' in o.name and k != '066' else BODY; o.data.transform(Matrix.Translation(-c)); o.data.calc_loop_triangles(); v = v - c; q = v[np.array([t.vertices[:] for t in o.data.loop_triangles])]
        ar = np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1); num = int(np.clip(ar.sum() / 2 / 3e-4, 50, 40000)); t = q[rng.choice(len(q), num, p=ar / ar.sum())]; w = rng.dirichlet((1, 1, 1), num); s = np.concatenate([(t * w[..., None]).sum(1), v])
        pts.append(s); lab.append(np.full(len(s), g) if g != WINGS else WINGS + WING[k][1] + (go(A, s)[:, 0] > mid))
    w = go(A, D('088')); w, inv = w[w[:, 0] > mid], np.linalg.inv(A); net = bpy.data.materials.new('Net'); net.use_nodes = True
    for w_, nu, nv in ((w, 10, 8), (go(A, D('073')), 8, 8)):      # полотна рефлекторів: гладка поверхня, проведена крізь дроти
        lo, hi = w_[:, :2].min(0), w_[:, :2].max(0); u = lambda p: np.stack([((p[:, 0] - lo[0]) / (hi - lo)[0]) ** i * ((p[:, 1] - lo[1]) / (hi - lo)[1]) ** j for i in range(4) for j in range(4 - i)], 1); k = np.linalg.lstsq(u(w_), w_[:, 2], rcond=None)[0]; print('P15 полотно, похибка м', np.abs(u(w_) @ k - w_[:, 2]).max().round(3))
        U, W = np.meshgrid(np.linspace(lo[0], hi[0], nu), np.linspace(lo[1], hi[1], nv)); p = np.stack([U.ravel(), W.ravel()], 1); p = go(inv, np.column_stack([p, u(p) @ k])); me = bpy.data.meshes.new('net'); me.from_pydata(p.tolist(), [], [(j * nu + i, j * nu + i + 1, j * nu + nu + i + 1, j * nu + nu + i) for j in range(nv - 1) for i in range(nu - 1)]); me.materials.append(net); bpy.context.scene.collection.objects.link(bpy.data.objects.new('net', me))
        t = p.reshape(nv, nu, 3); t = np.concatenate([t[1:, 1:] * a * b + t[1:, :-1] * (1 - a) * b + t[:-1, 1:] * a * (1 - b) + t[:-1, :-1] * (1 - a) * (1 - b) for a in np.linspace(.05, .95, 12) for b in np.linspace(.05, .95, 12)]).reshape(-1, 3); pts.append(t); lab.append(np.full(len(t), NET))
    os.makedirs(os.path.join(work, 'bake'), exist_ok=True); t = D('067')
    np.savez_compressed(os.path.join(work, 'parts.npz'), pts=np.concatenate(pts).astype(np.float32), lab=np.concatenate(lab), M=M, mid=mid, wing=w, centre=go(A, D('073')), up=(D('082').mean(0) - D('073').mean(0))[2], axis=(t.min(0) + t.max(0)) / 2)
    for m in bpy.data.materials:      # прозорість у джерелі ввімкнено всюди, потрібна лише шибкам
        p = next((n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None) if m.node_tree else None
        if p and m.name != 'Glass':
            for l in list(p.inputs['Alpha'].links): m.node_tree.links.remove(l)
            p.inputs['Alpha'].default_value = 1
    out = os.path.abspath(os.path.join(work, 'clean.glb')); bpy.ops.export_scene.gltf(filepath=out, export_format='GLB')
    json.dump(dict(glb=out, out=os.path.abspath(os.path.join(work, 'bake')), size=4096, turn=0, scale=1., drop=[], clean={}, cage=.012, ray=.04, far=8000, keep=.02, glass=[['Glass', 400]], parts=[
        ['chassis', ['MetallBlack', 'BoltBlack', 'BoltGrey', 'BoltGreen', 'MetallGrey', 'PlasticBlack', 'MetallSilver', 'Glass2'], 9000, .8], ['wheels', ['RubberBlack'], 25000, .8], ['cab', ['MetallGreen', 'R15_WoodGreen'], 6500, 1],
        ['kung', ['R15_Mettal_Green', 'R15_MetallBlack', 'R15_Glass'], 12500, 1], ['antenna', ['R15_Mettal_Green.001'], 11000, .7], ['net', ['Net'], 900, 1.15]]), open(os.path.join(work, 'cfg.json'), 'w'))


def labels(t, tree, lab):
    """група кожного трикутника: більшість голосів по острову сітки"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    p = np.round(t[..., :3].reshape(-1, 3), 4); _, i = np.unique(p, axis=0, return_inverse=True); i = i.reshape(-1, 3); n = i.max() + 1; a = np.concatenate([i[:, 0], i[:, 1]]); b = np.concatenate([i[:, 1], i[:, 2]]); _, k = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (n, n)), False); k = k[i[:, 0]]
    g = lab[tree.query(t[..., :3].mean(1))[1]]; vote = np.zeros((k.max() + 1, 11)); np.add.at(vote, (k, g), np.linalg.norm(np.cross(t[:, 1, :3] - t[:, 0, :3], t[:, 2, :3] - t[:, 0, :3]), axis=1) + 1e-9); return vote.argmax(1)[k]


def paint(work):
    import cv2
    from PIL import Image
    from scipy.spatial import ConvexHull, cKDTree

    import sf_aircraft as A
    from library_paths import object_path, texture_path
    from xpobj import write_obj8
    B = A.Baked(work); z = dict(np.load(os.path.join(work, 'bake', 'mesh.npz'))); Q = np.load(os.path.join(work, 'parts.npz')); M, mid = Q['M'], float(Q['mid']); go = lambda m, p: p @ m[:3, :3].T + m[:3, 3]; inv = np.linalg.inv(M[FRAME]); print('зсув атласу', np.round(z['near'][..., :3].min((0, 1)), 3), Q['pts'].min(0).round(3))
    tree = cKDTree(Q['pts']); T = {'near': z['near'], 'far': A.tidy(z)}; lab = {k: labels(t, tree, Q['lab']) for k, t in T.items()}; print({k: np.bincount(v, minlength=11).tolist() for k, v in lab.items()})
    B.skin[:] = False; net, alpha, nets = [], np.full(B.cover.shape, 255, np.uint8), np.zeros(B.cover.shape, bool); sheet = T['near'][lab['near'] == NET]; left = go(M[FRAME], sheet[..., :3].mean(1).astype(float))[:, 0] > Q['centre'][:, 0].max()
    for key in ('wing', 'centre'):
        w = Q[key]; lo = w[:, :2].min(0); H = ConvexHull(w[:, :2]); t = sheet[left == (key == 'wing')]; m = np.zeros(B.cover.shape, np.uint8)
        for q in t: cv2.fillConvexPoly(m, np.round(np.stack([q[:, 6] * B.N, (1 - q[:, 7]) * B.N], 1)).astype(np.int32), 1)
        core = m > 0; m = (cv2.dilate(m, np.ones((5, 5))) > 0) & B.cover | core; p = go(M[FRAME], B.pos[m].astype(float)); inside = (p[:, :2] @ H.equations[:, :2].T + H.equations[:, 2] < .004).all(1); f = lambda a, s: np.abs((a / s + .5) % 1 - .5) * s
        near = np.minimum(f(p[:, 0] - lo[0], .0305), f(p[:, 1] - lo[1], .0305)); alpha[m] = (np.clip((.0052 - near) / .004 + .5, 0, 1) * inside * B.cover[m] * 255).astype(np.uint8); nets |= m
        for i in (0, 1) if key == 'wing' else (0,):
            s = t.copy()
            if key == 'wing' and not i: q = go(M[FRAME], s[..., :3].astype(float)); q[..., 0] = 2 * mid - q[..., 0]; s[..., :3] = go(inv, q); r = s[..., 3:6] @ M[FRAME][:3, :3].T; r[..., 0] *= -1; s[..., 3:6] = r @ inv[:3, :3].T; s = s[:, ::-1]      # віддзеркалення змінило напрям обходу
            for j in (0, 1): u = s.copy(); u[..., 2] += j * float(Q['up']); net.append((u, (WINGS + 2 * j + i) if key == 'wing' else FRAME))
    rgb = B.base.copy(); G = B.cover & ~nets; L = rgb.mean(2, keepdims=True); rgb = np.where(L > 4, rgb * 1.12, rgb); ay = float(Q['axis'][1]); wr = np.min([np.hypot(B.y - (ay - K * (y + .245)), B.z - .552) for y in (-1.525, .405, 1.015)], 0); tyre = G & (wr > .30) & (wr < .60) & (B.ax > .70) & (B.z < 1.14) & (np.ptp(B.base, 2) < 40); rgb[tyre] = rgb[tyre] * .5 + (4, 4, 3); tone = np.median(B.base[G & (B.z > 3.5)], 0); print('фарба антени', tone); B.skin[nets] = True; rgb[nets] = tone * 1.12
    im = np.asarray(A.color_image(B, rgb, 4096, .45).convert('RGBA')).copy(); im[nets, 3] = alpha[nets]; im[nets, :3] = (tone * 1.05).clip(0, 255); Image.fromarray(im).save(texture_path('p15_khaki.png'), compress_level=9); A.save_nml(B, 'p15', 90, other=.5)
    gu = ((B.N - 36) / B.N, 1 - 32 / B.N)

    def moved(t, m): t = t.copy(); t[..., :3] = go(m, t[..., :3].astype(float)); t[..., 3:6] = t[..., 3:6] @ m[:3, :3].T; return t

    def both(t): b = t[:, ::-1].copy(); b[..., 3:6] *= -1; return np.concatenate([t, b])
    ax = Q['axis']; off = np.eye(4); off[:3, 3] = (-ax[0], -ax[1], 0); spin = ['ANIM_begin', 'ANIM_trans\t%.4f\t0\t%.4f\t%.4f\t0\t%.4f\t0\t0\tnone' % (ax[0], -ax[1], ax[0], -ax[1]), 'ANIM_rotate_begin\t0\t1\t0\tsim/time/total_running_time_sec', 'ANIM_rotate_key\t0\t0', 'ANIM_rotate_key\t10\t-360', 'ANIM_keyframe_loop\t10', 'ANIM_rotate_end']
    for name in ('p15_khaki', 'p15_rot_khaki', 'p15_travel_khaki'):
        lods = []
        for k, a, b in (('near', 0, 160), ('far', 160, 3500)):
            t, l = T[k], lab[k]; E = np.eye(4); glass = A.mesh(both(z['glass']), gu); N = [(u, g) for u, g in net]
            if 'travel' in name: s = A.mesh(np.concatenate([moved(t[l == g], M[g]) for g in range(10) if g != FEEDG])); n = A.mesh(both(np.concatenate([moved(u, M[g]) for u, g in N]))); parts = [(s, ['ATTR_no_blend\t0.5']), (n, ['ATTR_blend']), (glass, [])]
            else:
                on = (l > BODY) & (l < STOWG); m = off if 'rot' in name else E; s, r = A.mesh(t[l == BODY]), A.mesh(moved(t[on], m)); n = A.mesh(both(np.concatenate([moved(u, m) for u, _ in N])))
                parts = [(s, ['ATTR_no_blend\t0.5']), (r, spin if 'rot' in name else []), (n, ['ATTR_blend']), (glass, ['ANIM_end'] if 'rot' in name else [])]
            lods.append((a, b, parts))
        write_obj8(object_path('vehicles/%s.obj' % name), lods, '../../textures/p15_khaki.png', '../../textures/p15_NML.png'); print(name, [sum(len(p[0].tris) for p in q[2]) for q in lods])


if __name__ == '__main__':
    if '--' in sys.argv: a = sys.argv[sys.argv.index('--') + 1:]; build(*a[1:3])
    else: a = sys.argv[1:]; sys.argv = [sys.argv[0]] + a[2:]; paint(a[1])
