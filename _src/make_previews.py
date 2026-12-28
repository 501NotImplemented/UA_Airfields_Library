"""Прев'ю ассетів для каталогу: docs/previews/<категорія>/<назва>.jpg, 400 x 300.

  python make_previews.py [-j N] [--force] [шаблон ...]     напр. "aircraft/an2*"; без шаблону всі, без --force лише нові й змінені

Малює Blender (EEVEE, без вікна) з готових OBJ, FAC і POL: лише ближній LOD, анімації у нульовому положенні. Шлях до Blender: змінна BLENDER."""
import fnmatch
import glob
import math
import os
import subprocess
import sys

SRC = os.path.dirname(os.path.realpath(__file__)); ROOT = os.path.dirname(SRC); OUT = os.path.join(ROOT, 'docs', 'previews'); W, H = 400, 300
NORTH = ('aircraft', 'vehicles', 'ordnance', 'monuments')                    # ніс на північ: знімати спереду; решта лицем на південь


def assets(): return sorted(os.path.relpath(f, os.path.join(ROOT, 'objects')).replace('\\', '/') for f in glob.glob(os.path.join(ROOT, 'objects', '*', '*.*')) if f.endswith(('.obj', '.fac', '.pol')))
def target(a): return os.path.join(OUT, a.rsplit('.', 1)[0] + '.jpg')


# ---- далі виконується в Blender

def anim_matrix(cmd, w, keys):
    """матриця ANIM_* при нульовому dataref; осі OBJ"""
    import numpy as np
    f = lambda q: np.array([float(x) for x in q]); M = np.eye(4)
    def at0(v0, v1, a, b): return a if v1 == v0 else a + (b - a) * min(1, max(0, (0 - v0) / (v1 - v0)))
    if cmd == 'ANIM_trans': q = f(w[:6]); v = f(w[6:8]) if len(w) > 7 else (0, 0); M[:3, 3] = at0(v[0], v[1], q[:3], q[3:]); return M
    if cmd == 'ANIM_trans_end': k = sorted(keys, key=lambda r: abs(r[0]))[0]; M[:3, 3] = k[1:4]; return M
    if cmd == 'ANIM_rotate': ax = f(w[:3]); q = f(w[3:7]); ang = at0(q[2], q[3], q[0], q[1])
    else: ax = f(w); ang = sorted(keys, key=lambda r: abs(r[0]))[0][1]
    ax = ax / (np.linalg.norm(ax) or 1); a = math.radians(ang); K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]]); M[:3, :3] = np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K; return M


def read_obj(path):
    """[(вершини, нормалі, uv, текстура, clip)] у осях Blender"""
    import numpy as np
    vt, idx, runs, tex, texd = [], [], [], None, None; clip = drap = False; near = True; st = [np.eye(4)]; keys = []; rot = None
    for l in open(path, encoding='utf-8', errors='replace'):
        w = l.split()
        if not w: continue
        c = w[0]
        if c == 'VT': vt.append([float(q) for q in w[1:9]])
        elif c in ('IDX10', 'IDX'): idx += [int(q) for q in w[1:]]
        elif c == 'TEXTURE' and len(w) > 1: tex = os.path.normpath(os.path.join(os.path.dirname(path), w[1]))
        elif c == 'TEXTURE_DRAPED': texd = os.path.normpath(os.path.join(os.path.dirname(path), w[1]))
        elif c in ('ATTR_draped', 'ATTR_no_draped'): drap = c == 'ATTR_draped'
        elif c in ('GLOBAL_no_blend', 'ATTR_no_blend'): clip = True
        elif c == 'ATTR_blend': clip = False
        elif c == 'ATTR_LOD': near = float(w[1]) == 0
        elif c == 'ANIM_begin': st.append(st[-1])
        elif c == 'ANIM_end': st.pop()
        elif c in ('ANIM_trans', 'ANIM_rotate'): st[-1] = st[-1] @ anim_matrix(c, w[1:], None)
        elif c == 'ANIM_rotate_begin': rot, keys = w[1:4], []
        elif c == 'ANIM_trans_begin': keys = []
        elif c in ('ANIM_rotate_key', 'ANIM_trans_key'): keys.append([float(q) for q in w[1:]])
        elif c == 'ANIM_rotate_end': st[-1] = st[-1] @ anim_matrix(c, rot, keys)
        elif c == 'ANIM_trans_end': st[-1] = st[-1] @ anim_matrix(c, None, keys)
        elif c == 'TRIS' and (near or drap): runs.append((int(w[1]), int(w[2]), (clip and not drap, texd or tex if drap else tex), st[-1]))
    vt = np.array(vt); idx = np.array(idx); out = []
    for cl in sorted({k for _, _, k, _ in runs}, key=str):
        P = []
        for a, n, k, M in runs:
            if k != cl or not n: continue
            q = vt[idx[a:a + n]].copy(); q[:, :3] = q[:, :3] @ M[:3, :3].T + M[:3, 3]; q[:, 3:6] = q[:, 3:6] @ M[:3, :3].T; P.append(q)
        if P: q = np.concatenate(P); out.append((q, cl[1], cl[0]))
    return out


def read_fac(path):
    """відрізок паркану завдовжки близько 12 м на північ"""
    import numpy as np
    L = [l.split() for l in open(path, encoding='utf-8', errors='replace')]; L = [w for w in L if w]; tex = next(w[1] for w in L if w[0] == 'TEXTURE'); tex = os.path.normpath(os.path.join(os.path.dirname(path), tex))
    if not any(w[0] == 'MESH' for w in L):
        s = next(w for w in L if w[0] == 'SCALE'); x, z = float(s[1]), float(s[2]); b = next(w for w in L if w[0] == 'BOTTOM'); t = next((w for w in L if w[0] == 'TEX_SIZE'), None); v = float(b[2]) / float(t[2]) if t else 1
        q = [(0, 0, 0, 0, 0), (0, 0, -x, 1, 0), (0, z, -x, 1, v), (0, 0, 0, 0, 0), (0, z, -x, 1, v), (0, z, 0, 0, v)]; return [(np.array([(a, y, c, 1, 0, 0, u, w) for a, y, c, u, w in q], float), tex, True)]
    P, V, I, on = [], [], [], False
    def flush():
        if V and I: P.append(np.array(V)[np.array(I)])
        V.clear(); I.clear()
    for w in L:
        if w[0] == 'SEGMENT': flush(); on = w[1] == '0'
        elif w[0] in ('SEGMENT_CURVED', 'SPELLING', 'ROOF'): flush(); on = False
        elif on and w[0] == 'MESH': flush()
        elif on and w[0] == 'VERTEX': V.append([float(q) for q in w[1:9]])
        elif on and w[0] == 'IDX': I += [int(q) for q in w[1:]]
    flush(); q = np.concatenate(P).reshape(-1, 3, 8)[:, ::-1].reshape(-1, 8); n = max(1, round(12 / max(1, -q[:, 2].min()))); d = -q[:, 2].min(); return [(np.concatenate([q + np.array([0, 0, -d * i, 0, 0, 0, 0, 0]) for i in range(n)]), tex, True)]


def read_pol(path):
    import numpy as np
    W_ = {w[0]: w for w in (l.split() for l in open(path, encoding='utf-8', errors='replace')) if w}; s = float(W_['SCALE'][1]); r = max(s, 6.4) / 2; k = r / s
    q = [(-r, r, -k, -k), (r, r, k, -k), (r, -r, k, k), (-r, r, -k, -k), (r, -r, k, k), (-r, -r, -k, k)]; return [(np.array([(x, 0, z, 0, 1, 0, u, v) for x, z, u, v in q], float), os.path.normpath(os.path.join(os.path.dirname(path), W_['TEXTURE'][1])), True)]


def render(names):
    import bpy
    import numpy as np
    for a in names:
        bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; path = os.path.join(ROOT, 'objects', a); V = []
        for q, tex, clip in {'obj': read_obj, 'fac': read_fac, 'pol': read_pol}[a[-3:]](path):
            q = q.reshape(-1, 3, 8)[:, ::-1].reshape(-1, 8) if a[-3:] == 'obj' else q; P = np.stack([q[:, 0], -q[:, 2], q[:, 1]], 1); N = np.stack([q[:, 3], -q[:, 5], q[:, 4]], 1); P[:, 2] += .012; V.append(P)
            me = bpy.data.meshes.new('m'); n = len(P); me.vertices.add(n); me.vertices.foreach_set('co', P.ravel()); me.loops.add(n); me.loops.foreach_set('vertex_index', np.arange(n)); me.polygons.add(n // 3); me.polygons.foreach_set('loop_start', np.arange(0, n, 3))
            me.uv_layers.new().data.foreach_set('uv', q[:, 6:8].ravel()); me.update(calc_edges=True); me.polygons.foreach_set('use_smooth', np.ones(n // 3, bool)); me.normals_split_custom_set(N.tolist())
            o = bpy.data.objects.new('o', me); sc.collection.objects.link(o); mt = bpy.data.materials.new('t'); mt.use_nodes = True; mt.use_backface_culling = True; nt = mt.node_tree; bs = nt.nodes['Principled BSDF']; bs.inputs['Roughness'].default_value = .75
            t = nt.nodes.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(tex); nt.links.new(t.outputs[0], bs.inputs['Base Color']); al = t.outputs[1]
            if clip: g = nt.nodes.new('ShaderNodeMath'); g.operation = 'GREATER_THAN'; g.inputs[1].default_value = .5; nt.links.new(al, g.inputs[0]); al = g.outputs[0]
            else: mt.surface_render_method = 'DITHERED'                 # BLENDED не сортує грані всередині сітки
            nt.links.new(al, bs.inputs['Alpha']); me.materials.append(mt)
        V = np.concatenate(V); ext = np.ptp(V, axis=0); flat = ext[2] < .12 * max(ext[0], ext[1]) and not a.startswith('fences/')
        az = (1, -.45) if a.endswith('.fac') else (.8, 1) if a.split('/')[0] in NORTH else (.55, -1); el = math.radians(52 if flat and a.split('/')[0] not in NORTH else 16); d = np.array([az[0], az[1], 0.]); d /= np.linalg.norm(d); d = np.array([d[0] * math.cos(el), d[1] * math.cos(el), math.sin(el)])
        rt = np.cross([0, 0, 1.], d); rt /= np.linalg.norm(rt); up = np.cross(d, rt); tx = 18 / 60; ty = tx * H / W; c = (V.min(0) + V.max(0)) / 2; D = 1.
        for _ in range(4):
            R = V - c; x, y, z = R @ rt, R @ up, R @ d; D = max((z + np.abs(x) / (tx * .93)).max(), (z + np.abs(y) / (ty * .90)).max(), .3); s, t = x / (D - z), y / (D - z); c = c + rt * (s.max() + s.min()) / 2 * D + up * (t.max() + t.min()) / 2 * D
        R = V - c; x, y, z = R @ rt, R @ up, R @ d; D = max((z + np.abs(x) / (tx * .93)).max(), (z + np.abs(y) / (ty * .90)).max(), .3); cd = bpy.data.cameras.new('c'); cd.lens = 60; cd.sensor_width = 36; cd.clip_start = D * .01; cd.clip_end = D * 60 + 500; co = bpy.data.objects.new('c', cd); sc.collection.objects.link(co); sc.camera = co
        from mathutils import Matrix
        M = Matrix(((rt[0], up[0], d[0]), (rt[1], up[1], d[1]), (rt[2], up[2], d[2]))).to_4x4(); M.translation = (c + d * D).tolist(); co.matrix_world = M
        bpy.ops.mesh.primitive_plane_add(size=D * 100, location=(0, 0, min(0, V[:, 2].min() - .012))); g = bpy.data.materials.new('g'); g.use_nodes = True; b = g.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value = (.36, .38, .36, 1); b.inputs['Roughness'].default_value = 1; b.inputs['Specular IOR Level'].default_value = 0; bpy.context.object.data.materials.append(g)
        w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (.62, .74, .90, 1); w.node_tree.nodes['Background'].inputs[1].default_value = .75
        su = bpy.data.lights.new('s', 'SUN'); su.energy = 3.2; su.angle = .03; so = bpy.data.objects.new('s', su); sc.collection.objects.link(so); from mathutils import Vector
        l = d + rt * -.75 + np.array([0, 0, .75]); so.rotation_euler = Vector(l.tolist()).to_track_quat('Z', 'Y').to_euler()
        sc.render.engine = 'BLENDER_EEVEE'; sc.eevee.taa_render_samples = 32; sc.view_settings.view_transform = 'Standard'; r = sc.render; r.resolution_x, r.resolution_y = W, H; r.image_settings.file_format = 'JPEG'; r.image_settings.quality = 84; r.filepath = target(a); os.makedirs(os.path.dirname(target(a)), exist_ok=True); bpy.ops.render.render(write_still=True)


def main():
    av = sys.argv[1:]; force = '--force' in av; j = int(av[av.index('-j') + 1]) if '-j' in av else 4; pats = [q for i, q in enumerate(av) if not q.startswith('-') and (i == 0 or av[i - 1] != '-j')]
    L = [a for a in assets() if not pats or any(fnmatch.fnmatch(a.rsplit('.', 1)[0], p) for p in pats)]; T = lambda f: os.path.getmtime(f) if os.path.exists(f) else 0
    if not force: L = [a for a in L if T(target(a)) < T(os.path.join(ROOT, 'objects', a))]
    print('малювати:', len(L)); exe = os.environ.get('BLENDER') or sorted(glob.glob('C:/Program Files/Blender Foundation/*/blender.exe'))[-1]; os.makedirs(os.path.join(SRC, '_tmp'), exist_ok=True); P = []
    for i in range(min(j, len(L))):
        f = os.path.join(SRC, '_tmp', 'previews_%d.txt' % i); open(f, 'w', encoding='utf-8').write('\n'.join(L[i::j])); P.append(subprocess.Popen([exe, '-b', '--factory-startup', '--python-exit-code', '1', '--python', os.path.abspath(__file__), '--', f], stdout=open(f[:-4] + '.log', 'w'), stderr=subprocess.STDOUT))
    bad = [i for i, p in enumerate(P) if p.wait()]; miss = [a for a in L if not os.path.exists(target(a))]; print('без прев\'ю:', miss or 'немає', '| процеси з помилкою:', bad or 'немає'); sys.exit(bool(bad or miss))


if __name__ == '__main__':
    if 'bpy' in sys.modules or '--python' in sys.argv: render(open(sys.argv[sys.argv.index('--') + 1], encoding='utf-8').read().split('\n'))
    else: main()
