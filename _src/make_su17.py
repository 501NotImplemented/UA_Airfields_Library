"""Су-17М4 на стоянці: aircraft/su17_camo (чотириколірний камуфляж 2000-х), aircraft/su17_faded (вицвілий, зі стоянки зберігання).

Основа: «SU 17M4 (Subdive Ready)», AndanteOle, CC BY 4.0, https://sketchfab.com/3d-models/su-17m4-subdive-ready-c1b7858d971c46c0b8a7c67c186551c4 (без текстур)
Зміни: шасі піднято в ніші на висоту за фото, стулки ніш відкрито, прибрано озброєння й баки, спрощено; фарбування, шви, заклепки, знак України власні.
Фарбування за фото spotters.net.ua (2001-2010), без бортових номерів. Осі: x праворуч, y ніс, z вгору; колеса на z = 0.
Запуск: 1) blender -b --factory-startup --python make_su17.py -- mesh робоча_тека модель.glb   2) blender ... aircraft_bake.py -- робоча_тека/cfg.json
        3) python make_su17.py paint робоча_тека [тека виводу]"""
import json
import math
import os
import sys

CX, K, UP = 14.115, .92, .50      # вісь літака в джерелі, масштаб (довжина з ПВД 19,0 м), підйом шасі
MAT = dict(skin=((128, 13, 128), .5), gear=((34, 34, 90), .5), rubber=((22, 60, 22), .85), cab=((90, 40, 30), .8), steel=((120, 120, 190), .4), door=((190, 120, 40), .5), glass=((200, 250, 250), .05))
DROP = ('003', '054', '055', '056')      # ракети, баки, пілони ракет


def build(work, glb):
    import bmesh
    import bpy
    from mathutils import Matrix, Vector
    bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=glb); acc = {k: bmesh.new() for k in MAT}

    def islands(bm):
        seen = set()
        for v0 in bm.verts:
            if v0 in seen: continue
            st, P = [v0], []; seen.add(v0)
            while st:
                a = st.pop(); P.append(a)
                for e in a.link_edges:
                    w = e.other_vert(a)
                    if w not in seen: seen.add(w); st.append(w)
            yield P

    def put(mat, bm, T=Matrix()):
        me = bpy.data.meshes.new('t'); b = bm.copy(); b.transform(T); b.to_mesh(me); acc[mat].from_mesh(me); b.free()

    def turn(x, z, deg): return Matrix.Translation((x, 0, z)) @ Matrix.Rotation(math.radians(deg), 4, 'Y') @ Matrix.Translation((-x, 0, -z))

    def half(bm, x, keep):
        b = bm.copy(); g = bmesh.ops.bisect_plane(b, geom=b.verts[:] + b.edges[:] + b.faces[:], plane_co=(x, 0, 0), plane_no=(keep, 0, 0), clear_inner=True)['geom_cut']; bmesh.ops.holes_fill(b, edges=[e for e in g if isinstance(e, bmesh.types.BMEdge)], sides=0); return b

    grp = {}
    for o in bpy.data.objects:
        if o.type == 'MESH': grp.setdefault(o.name.split('_4.')[1][:3] + ('c' if 'chassis' in o.name else 'g' if 'Cokpit' in o.name else ''), []).append(o)
    for k, obs in grp.items():
        if k[:3] in DROP: continue
        bm = bmesh.new()
        for o in obs: me = o.data.copy(); me.transform(o.matrix_world); bm.from_mesh(me)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
        if k[3:] == 'c':
            for P in islands(bm):
                lo = [min(p.co[i] for p in P) for i in range(3)]; hi = [max(p.co[i] for p in P) for i in range(3)]; tyre = len(P) == 9696; b = bmesh.new(); ix = {v: b.verts.new(v.co) for v in P}
                for f in {f for v in P for f in v.link_faces}: b.faces.new([ix[v] for v in f.verts])
                if hi[2] > .8:      # стояк продовжено до стелі ніші
                    top = [v for v in b.verts if v.co.z > hi[2] - .02]
                    for v in top: v.co.z += 1.74 - UP - hi[2]
                put('rubber' if tyre else 'gear', b, Matrix.Translation((0, 0, UP))); b.free()
        elif k == '047':      # стулки передньої ніші висять уздовж бортів ніші
            for s in (-1, 1): put('door', half(bm, CX, s), turn(CX + s * .285, 1.30, -s * 88))
        elif k == '043':      # зовнішня частина стулки - на стояку, внутрішня закрита
            for s in (-1, 1):
                b = half(bm, CX, s); put('skin', half(b, CX + s * 1.62, -s)); put('door', half(b, CX + s * 1.62, s), turn(CX + s * 2.46, 1.56, -s * 86))
        else: put({'058': 'cab', '039': 'steel', '038': 'steel'}.get(k, 'glass' if k[3:] == 'g' else 'skin'), bm)
        bm.free()
    for o in list(bpy.data.objects): bpy.data.objects.remove(o)
    lin = lambda c: tuple(((v / 255 + .055) / 1.055) ** 2.4 if v > 10 else v / 255 / 12.92 for v in c) + (1,); T = Matrix.Scale(K, 4) @ Matrix.Rotation(math.pi, 4, 'Z') @ Matrix.Translation((-CX, 0, 0))
    for k, bm in acc.items():
        bm.transform(T); me = bpy.data.meshes.new(k); bm.to_mesh(me); m = bpy.data.materials.new(k); m.use_nodes = True; p = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'); p.inputs['Base Color'].default_value = lin(MAT[k][0]); p.inputs['Roughness'].default_value = MAT[k][1]; me.materials.append(m)
        o = bpy.data.objects.new(k, me); bpy.context.scene.collection.objects.link(o); bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); bpy.context.view_layer.objects.active = o; bpy.ops.object.shade_smooth_by_angle(angle=math.radians(35)); print('MESH', k, len(me.polygons))
    os.makedirs(os.path.join(work, 'bake'), exist_ok=True); out = os.path.abspath(os.path.join(work, 'clean.glb')); bpy.ops.export_scene.gltf(filepath=out, export_format='GLB', export_apply=True)
    json.dump(dict(glb=out, out=os.path.abspath(os.path.join(work, 'bake')), size=4096, turn=0, scale=1., drop=[], clean={}, cage=.012, ray=.04, far=6000, keep=.02, glass=[['glass', 700]], parts=[['skin', ['skin', 'steel', 'door'], 23000, 1], ['gear', ['gear', 'rubber', 'cab'], 9000, .8]]), open(os.path.join(work, 'cfg.json'), 'w'))


def paint(work):
    import numpy as np

    import sf_aircraft as A
    B = A.Baked(work); z = dict(np.load(os.path.join(work, 'bake', 'mesh.npz'))); c = B.cover; nx, ny, nz = B.nx, B.ny, B.nz; names = [k for k in MAT if k != 'glass']
    near = np.stack([np.abs(B.base - np.array(MAT[k][0], np.float32)).sum(2) for k in names], 2).argmin(2); M = {k: c & (near == i) for i, k in enumerate(names)}; B.d[:] = 1
    X, Y, H = B.x / K, .415 - B.y / K, B.z / K - .24; ax = np.abs(X)      # координати джерела: ніс Y = -7.9, хвіст 10.8
    s = M['skin']; R = np.hypot(X, H - 2.12); rad = (nx * X + nz * (H - 2.12)) / np.maximum(R, 1e-3)
    cone = s & (Y < -5.5) & (R < .44) & (rad > -.3); duct = s & (Y < -4.5) & (R < .62) & (rad < -.3) & ~cone; s = s & ~cone & ~duct; B.skin = s | M['door']; B.up = s
    fin = s & (ax < .17) & (H > 3.0) & (Y > 4); flat = s & (ax > .85) & (np.abs(nz) > .5); wing, stab = flat & (Y < 7.3), flat & (Y >= 7.3); fus = s & ~fin & ~flat & (ax < .95); arc = np.arctan2(X, H - 2.) * .75; side = fus & (np.abs(ny) < .5)
    B.seams(side, Y, [-6.55, -5.6, -3.2, -1.9, .4, 2.6, 4.6, 6.6, 8.1], .004, .7); fr = np.arange(-7.2, 8.6, .5); B.rivets(side, Y, [v + d for v in fr for d in (-.02, .02)], arc, .036, .0038, .3); B.rivets(side, H, [1.55, 2.35], Y, .05, .0038, .25)
    B.rivets(flat, ax, np.arange(1.0, 5.8, .34), Y, .05, .0038, .3); B.seams(wing, ax, [1.95, 3.1, 4.4], .0035, .5); B.rivets(fin, H, np.arange(3.1, 4.5, .28), Y, .05, .0038, .3); B.seam(fin, np.abs(H - 4.42), .004, .8)
    gear = M['gear']; hub = gear & (np.abs(nx) > .45) & ((np.hypot(Y + 4.07, H - .11) < .19) | (np.hypot(Y - 2.02, H - .17) < .25) & (ax > 1.5) & (ax < 2.2)); steel = M['steel'] & (Y > 5); pit = M['steel'] & ~steel
    A.save_nml(B, 'su17', np.where(steel, 110, 92), other=.3, steel=steel)
    for v in ('camo', 'faded'):
        pal = [(.32, (38, 48, 33)), (.27, (64, 90, 48)), (.27, (150, 106, 68)), (.14, (58, 43, 34))] if v == 'camo' else [(.48, (134, 110, 102)), (.36, (112, 130, 92)), (.16, (92, 100, 80))]; t = np.zeros(X.shape + (3,), np.float32); t[s] = A.camo(B, s, [(a, np.array(q, np.float32)) for a, q in pal], (.80, .95, .75), 21 if v == 'camo' else 35)
        low = np.clip((-.25 - nz) / .12 + .5, 0, 1); low = np.where(fus, np.clip((1.52 - .05 * np.sin(Y * 1.4) - H) / .03 + .5, 0, 1), low); low = np.where(fin, 0, np.where(s & (ax > .95) & (np.abs(nz) < .5), np.maximum(low, np.clip((1.44 - H) / .04 + .5, 0, 1)), low)); low[M['door'] | (fus & (ax > .6) & (H < np.interp(Y, (-1.6, -.9, 3.0, 4.8), (1.5, 1.74, 1.74, 1.5))))] = 1; well = s & (Y > -.1) & (Y < 2.4) & (ax > .8) & (ax < 2.6) & (H > 1.42) & (H < 1.77) & ((np.abs(nz) < .5) | (H > 1.66) & (nz < 0)) | s & (ax < .30) & (Y > -5.6) & (Y < -3.5) & (H > 1.22) & (H < 1.85) & (nz < .3); blue = np.array((146, 162, 178) if v == 'camo' else (152, 160, 166), np.float32); t = t * (1 - low[..., None]) + blue * low[..., None]
        t[well] = (96, 108, 98); green = np.array((58, 106, 58) if v == 'camo' else (74, 116, 70), np.float32); t[fin & (H > 4.42)] = green; tail = fus & (Y > 8.1); t[tail] = (104, 99, 92) if v == 'camo' else (112, 106, 98)
        hot = np.clip((Y - 6.9) / 1.2, 0, 1) * fus * ~tail * .25; t = t * (1 - hot[..., None]) + np.array((88, 78, 68), np.float32) * hot[..., None]; rgb = B.skin_rgb(t, 1., .05 if v == 'camo' else .09)
        if v == 'faded':      # облізла фарба: світлі плями ґрунту на верхніх поверхнях
            q = np.zeros(X.shape, np.float32); q[s] = A.M.noise3(B.pos[s].astype(np.float32), .003, (.10, .16, .10), 51) + .6 * A.M.noise3(B.pos[s].astype(np.float32), .003, (.5, .8, .5), 52); w = np.clip((q - 1.75) / .15, 0, 1) * np.clip(nz + .5, 0, 1) * (low < .5) * .7; rgb = rgb * (1 - w[..., None]) + np.array((150, 150, 138), np.float32) * w[..., None]
        for m, q in ((M['rubber'], (42, 42, 41)), (gear, (136, 143, 148)), (hub, (66, 102, 76)), (cone, (48, 96, 56) if v == 'camo' else (140, 44, 34)), (duct, (104, 108, 108)), (M['cab'], (52, 56, 58)), (steel, (92, 86, 80)), (pit, (116, 108, 96) if v == 'camo' else (130, 116, 104))): rgb[m] = q
        rgb[duct] *= np.interp(Y, (-7.9, -7.2, -5.8), (1, .75, .25))[duct][:, None]; rgb[steel] *= (np.interp(Y, (7.6, 8.8), (.35, 1)) * (.88 + .12 * np.sin(np.arctan2(X, H - 1.6) * 24)))[steel][:, None]
        by = lambda q: (.415 - q) * K; bz = lambda q: (q + .24) * K; a = A.side_decal(B, rgb, A.M.shield(), by(7.75), bz(3.75), .62, fin); b = A.side_decal(B, rgb, A.M.roundel(), by(-3.3), bz(2.12), .54, fus); print('знаки', a is not None, b is not None); A.save(B, 'su17_' + v, rgb, 4096, .45)
    print({k: int(m.sum()) for k, m in dict(M, cone=cone, duct=duct, fin=fin, wing=wing, stab=stab, hub=hub).items()}); z = A.level(z, 1.); A.mesh_out(z, B.N, [('su17_' + v,) * 2 for v in ('camo', 'faded')], 'su17_NML', 220, 3500)


if __name__ == '__main__':
    if '--' in sys.argv: a = sys.argv[sys.argv.index('--') + 1:]; build(*a[1:3])
    else: A_ = sys.argv[1:]; sys.argv = [sys.argv[0]] + A_[2:]; import make_su17 as me_; me_.paint(A_[1])
