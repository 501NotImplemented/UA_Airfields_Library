# UA_Airfields_Library: A-frame ("tent") signs - runway edge marker, runway end marker, RD-1 taxiway sign.
# Geometry only; textures come from make_runway_marker_texture.py / make_taxiway_1_aframe_texture.py (textures/runway_*_marker.png, textures/taxiway_1_aframe.png).
#
# Built as closed boxes: every face is listed counter-clockwise seen from outside and written
# reversed (X-Plane OBJ8 treats clockwise as front), normals point outwards. Earlier versions mixed
# windings and had inward normals, so one side of a sign was culled or lit as if in shadow.
#
# OBJ coordinates: +X right, +Y up, +Z towards the viewer of the striped (+Z) face.
# -Z face: 'white' region of the texture, +Z face: 'striped' region (for RD-1 both carry the art).
import os, sys
import numpy as np

from library_paths import object_path, texture_path
U = {'striped': (0.002, 0.502, 0.498, 0.998), 'white': (0.002, 0.002, 0.498, 0.498),
     'raw': (0.502, 0.502, 0.748, 0.998), 'paint': (0.752, 0.502, 0.998, 0.998)}


def uvq(m):
    u0, v0, u1, v1 = U[m]
    return [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]


def emit(V, q, uv, center):
    """q: 4 points; orient so the face looks away from `center`, write clockwise for X-Plane."""
    q = [np.asarray(p, float) for p in q]
    n = np.cross(q[1] - q[0], q[3] - q[0]); n /= np.linalg.norm(n)
    if np.dot(n, (q[0] + q[2]) / 2 - center) < 0:          # facing inwards -> mirror the loop
        q = [q[1], q[0], q[3], q[2]]; uv = [uv[1], uv[0], uv[3], uv[2]]; n = -n
    for i in (0, 2, 1, 0, 3, 2):                            # CCW loop written CW
        V.append((*q[i], *n, *uv[i]))


def box(V, f, t, front, back, edge):
    """slab: front quad f (a,b,c,d bottom-left, bottom-right, top-right, top-left seen from the front),
    thickness t behind it."""
    f = [np.asarray(p, float) for p in f]
    n = np.cross(f[1] - f[0], f[3] - f[0]); n /= np.linalg.norm(n)
    bk = [p - n * t for p in f]
    c = (sum(f) + sum(bk)) / 8
    emit(V, f, uvq(front), c)
    emit(V, [bk[1], bk[0], bk[3], bk[2]], uvq(back), c)
    for i in range(4):
        j = (i + 1) % 4
        emit(V, [f[i], bk[i], bk[j], f[j]], uvq(edge), c)


def beam(V, p0, p1, wx, wd):
    """square-ish bar along p0->p1 (in a YZ plane), width wx along X, depth wd perpendicular."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    t = p1 - p0; t /= np.linalg.norm(t)
    d = np.cross([1.0, 0, 0], t); d /= np.linalg.norm(d)
    x = np.array([wx / 2, 0, 0]); h = d * wd / 2
    f = [p0 - x + h, p0 + x + h, p1 + x + h, p1 - x + h]
    box(V, f, wd, 'paint', 'paint', 'paint')


def aframe(L, Hh, B, leg, inset, yb, T=0.018, sink=0.02):
    V = []
    top = 0.019
    k = sink / Hh                                           # extend panels below ground along their slope
    for s, mat in ((-1, 'white'), (1, 'striped')):
        zb = s * (B + (B - top) * k); zt = s * top
        l, r = (L / 2, -L / 2) if s < 0 else (-L / 2, L / 2)   # left/right as seen from that side
        box(V, [(l, -sink, zb), (r, -sink, zb), (r, Hh, zt), (l, Hh, zt)], T, mat, 'raw', 'raw')
    ya = Hh - 0.14                                          # trestle apex
    zl = B - 0.09                                           # leg foot
    for xs in (-1, 1):
        x = xs * (L / 2 - inset)
        for s in (-1, 1):
            beam(V, (x, -sink, s * zl * (1 + sink / ya)), (x, ya, 0), leg, leg)
        zc = zl * (1 - (yb + 0.025) / ya)                   # leg centre line at crossbar height
        xc = x - xs * leg                                   # beside the legs, towards the middle
        box(V, [(xc - leg / 2, yb, zc), (xc + leg / 2, yb, zc), (xc + leg / 2, yb + 0.05, zc),
                (xc - leg / 2, yb + 0.05, zc)][::1], 2 * zc, 'paint', 'paint', 'paint')
    return V


def write(name, tex, V, lod=2500):
    n = len(V)
    L = ["I", "800", "OBJ", "", "TEXTURE\t" + tex, "POINT_COUNTS\t%d\t0\t0\t%d" % (n, n), ""]
    L += ["VT\t" + "\t".join('%.4f' % a for a in v) for v in V] + [""]
    L += ["IDX10\t" + "\t".join(str(j) for j in range(i, i + 10)) for i in range(0, n - n % 10, 10)]
    L += ["IDX\t%d" % j for j in range(n - n % 10, n)]
    L += ["", "ATTR_LOD\t0\t%d" % lod, "TRIS\t0 %d" % n, ""]
    with open(object_path(name), 'w', newline='\n') as fh:
        fh.write("\n".join(L))
    print(name, n // 3, 'tris')


if __name__ == '__main__':
    write('signs/runway_edge_marker.obj', '../../textures/runway_edge_marker.png', aframe(1.2, 0.62, 0.30, 0.035, 0.06, 0.24))
    write('signs/runway_end_marker.obj', '../../textures/runway_end_marker.png', aframe(2.4, 0.62, 0.30, 0.07, 0.12, 0.24))
    write('signs/taxiway_1_aframe.obj', '../../textures/taxiway_1_aframe.png', aframe(0.93, 0.42, 0.20, 0.035, 0.05, 0.16))
