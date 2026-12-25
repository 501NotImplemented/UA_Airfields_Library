"""Tiny mesh builder + X-Plane OBJ8 writer + bpy preview helper.
World axes while building: x = east, y = north, z = up (metres).
OBJ8 axes: x = east, y = up, z = south  ->  (x, z, -y)."""
import numpy as np, math

class Mesh:
    def __init__(self):
        self.tris = []          # list of (p, n, uv) * 3

    def tri(self, a, b, c, ua, ub, uc, n=None):
        a, b, c = map(np.asarray, (a, b, c))
        if n is None:
            n = np.cross(b - a, c - a); l = np.linalg.norm(n)
            if l < 1e-12: return
            n = n / l
        self.tris.append(((a, n, ua), (b, n, ub), (c, n, uc)))

    def quad(self, p0, p1, p2, p3, uv0, uv1, uv2, uv3, n=None):
        """counter-clockwise seen from the front"""
        self.tri(p0, p1, p2, uv0, uv1, uv2, n); self.tri(p0, p2, p3, uv0, uv2, uv3, n)

    def extend(self, other):
        self.tris += other.tris

    def transformed(self, rotz_deg=0.0, off=(0, 0, 0)):
        m = Mesh(); c, s = math.cos(math.radians(rotz_deg)), math.sin(math.radians(rotz_deg))
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]); o = np.asarray(off, float)
        for t in self.tris:
            m.tris.append(tuple((R @ p + o, R @ n, uv) for p, n, uv in t))
        return m

    # --- helpers -------------------------------------------------------
    def box(self, x0, x1, y0, y1, z0, z1, uvf, faces='nsewtb'):
        """uvf(face, p) -> (u,v) ; face in n,s,e,w,t,b"""
        P = lambda x, y, z: np.array([x, y, z], float)
        F = {
            'n': [P(x1, y1, z0), P(x0, y1, z0), P(x0, y1, z1), P(x1, y1, z1)],
            's': [P(x0, y0, z0), P(x1, y0, z0), P(x1, y0, z1), P(x0, y0, z1)],
            'e': [P(x1, y0, z0), P(x1, y1, z0), P(x1, y1, z1), P(x1, y0, z1)],
            'w': [P(x0, y1, z0), P(x0, y0, z0), P(x0, y0, z1), P(x0, y1, z1)],
            't': [P(x0, y0, z1), P(x1, y0, z1), P(x1, y1, z1), P(x0, y1, z1)],
            'b': [P(x0, y1, z0), P(x1, y1, z0), P(x1, y0, z0), P(x0, y0, z0)],
        }
        for f in faces:
            ps = F[f]; self.quad(*ps, *[uvf(f, p) for p in ps])

    def cyl(self, cx, cy, z0, z1, r, uv_side, uv_cap=None, N=10, r1=None, caps=True):
        r1 = r if r1 is None else r1
        for k in range(N):
            a0, a1 = 2 * math.pi * k / N, 2 * math.pi * (k + 1) / N
            p0 = (cx + r * math.cos(a0), cy + r * math.sin(a0), z0); p1 = (cx + r * math.cos(a1), cy + r * math.sin(a1), z0)
            p2 = (cx + r1 * math.cos(a1), cy + r1 * math.sin(a1), z1); p3 = (cx + r1 * math.cos(a0), cy + r1 * math.sin(a0), z1)
            u0, u1 = k / N, (k + 1) / N
            na, nb = (math.cos(a0), math.sin(a0), 0), (math.cos(a1), math.sin(a1), 0)
            uvs = [uv_side(u0, 0), uv_side(u1, 0), uv_side(u1, 1), uv_side(u0, 1)]
            # smooth normals
            pts = [np.array(p0), np.array(p1), np.array(p2), np.array(p3)]
            ns = [np.array(na), np.array(nb), np.array(nb), np.array(na)]
            for i, j, l in ((0, 1, 2), (0, 2, 3)):
                self.tris.append(((pts[i], ns[i], uvs[i]), (pts[j], ns[j], uvs[j]), (pts[l], ns[l], uvs[l])))
            if caps and uv_cap:
                c = uv_cap(0.5, 0.5)
                self.tri((cx, cy, z1), p3, p2, c, c, c, n=(0, 0, 1))
                self.tri((cx, cy, z0), p1, p0, c, c, c, n=(0, 0, -1))

    def bar(self, a, b, w, uv, h=None):
        """square-section bar from a to b (world), width w (and h), single uv colour"""
        a, b = np.asarray(a, float), np.asarray(b, float); h = w if h is None else h
        d = b - a; L = np.linalg.norm(d); d /= L
        up = np.array([0, 0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0, 0])
        s1 = np.cross(d, up); s1 /= np.linalg.norm(s1); s2 = np.cross(s1, d)
        s1 *= w / 2; s2 *= h / 2
        cs = [s1 + s2, s1 - s2, -s1 - s2, -s1 + s2]      # обхід проти годинникової, якщо дивитись з b на a: грані лицем назовні
        # uv may be a constant (u, v) or a function f(z_or_t, side) -> (u, v) for weathered textures
        if callable(uv):
            za, zb = (a[2], b[2]) if abs(d[2]) > 0.5 else (0.0, L)
            for i in range(4):
                c0, c1 = cs[i], cs[(i + 1) % 4]
                self.quad(a + c0, a + c1, b + c1, b + c0, uv(za, i / 4), uv(za, (i + 1) / 4), uv(zb, (i + 1) / 4), uv(zb, i / 4))
            ue, ub = uv(zb, 0.5), uv(za, 0.5)
            self.quad(b + cs[0], b + cs[1], b + cs[2], b + cs[3], ue, ue, ue, ue)
            self.quad(a + cs[3], a + cs[2], a + cs[1], a + cs[0], ub, ub, ub, ub)
            return
        for i in range(4):
            c0, c1 = cs[i], cs[(i + 1) % 4]
            self.quad(a + c0, a + c1, b + c1, b + c0, uv, uv, uv, uv)
        self.quad(b + cs[0], b + cs[1], b + cs[2], b + cs[3], uv, uv, uv, uv)
        self.quad(a + cs[3], a + cs[2], a + cs[1], a + cs[0], uv, uv, uv, uv)


def write_obj8(path, mesh_lods, texture, tex_nml=None, tex_lit=None, extra_header=(), attrs=()):
    """mesh_lods: list of (Mesh, lod_near, lod_far) or (lod_near, lod_far, [(Mesh, [attr lines]), ...]).
    Writes indexed OBJ8; per-part attribute lines are emitted before that part's TRIS."""
    VT, IDX, out = [], [], []
    vmap = {}
    for e in mesh_lods:
        if isinstance(e[0], Mesh):
            e = (e[1], e[2], [(e[0], [])])
        l0, l1, parts = e
        segs = []
        for mesh, at in parts:
            start = len(IDX)
            for t in mesh.tris:
                # meshes are built counter-clockwise (front = CCW); X-Plane OBJ8 treats clockwise as front -> reverse
                for p, n, uv in (t[0], t[2], t[1]):
                    x, y, z = p[0], p[2], -p[1]; nx, ny, nz = n[0], n[2], -n[1]
                    key = (round(x, 4), round(y, 4), round(z, 4), round(nx, 3), round(ny, 3), round(nz, 3), round(uv[0], 5), round(uv[1], 5))
                    if key not in vmap:
                        vmap[key] = len(VT); VT.append(key)
                    IDX.append(vmap[key])
            segs.append((list(at), start, len(IDX) - start))
        out.append((l0, l1, segs))
    L = ['I', '800', 'OBJ', '', 'TEXTURE\t' + texture]
    if tex_lit: L.append('TEXTURE_LIT\t' + tex_lit)
    if tex_nml: L += ['TEXTURE_NORMAL\t' + tex_nml, 'NORMAL_METALNESS']
    L += list(extra_header)
    L.append('POINT_COUNTS\t%d\t0\t0\t%d' % (len(VT), len(IDX))); L.append('')
    fmt = lambda a: ('%.4f' % a).rstrip('0').rstrip('.') if abs(a) > 1e-9 else '0'
    for v in VT:
        L.append('VT\t' + '\t'.join(fmt(a) for a in v))
    L.append('')
    for i in range(0, len(IDX) - len(IDX) % 10, 10):
        L.append('IDX10\t' + '\t'.join(map(str, IDX[i:i + 10])))
    for i in range(len(IDX) - len(IDX) % 10, len(IDX)):
        L.append('IDX\t%d' % IDX[i])
    L.append('')
    L += list(attrs)
    for l0, l1, segs in out:
        if len(out) > 1 or l1:
            L.append('ATTR_LOD\t%d\t%d' % (l0, l1))
        for at, s0, c in segs:
            if c == 0: continue
            L += at
            L.append('TRIS\t%d\t%d' % (s0, c))
    L.append('')
    open(path, 'w').write('\n'.join(L))
    return len(VT), len(IDX) // 3
