# UA_Airfields_Library: type-2 (A/1000) fence facades built from the existing 3 m fence objects, so a fence is drawn in WED
# as a line (click the nodes) instead of copying 3 m pieces by hand.
#   chainlink_yellow.fac    : chainlink_yellow_3m.obj (post + yellow chain-link panel), end segment adds chainlink_yellow_post.obj
#   chainlink_red_white.fac : chainlink_red_white_3m.obj (red/white runway-side fence); its end post is dropped except on the last segment
# Facade convention (as in X-Plane's own type-2 facades): segment runs along -Z from the node, wall faces +X.
# The objects run along +X with their face to +Z, so (x, y, z) -> (z, y, -x) (a proper rotation: winding is kept,
# and X-Plane front faces are clockwise, as the Blender-exported source objects already are).
import numpy as np, sys, os
from library_paths import LIBRARY, object_path
SRC = os.path.join(LIBRARY, 'objects')

def load(f):
    V = []; I = []
    for l in open(os.path.join(SRC, f)):
        p = l.split()
        if not p: continue
        if p[0] == 'VT': V.append([float(x) for x in p[1:9]])
        elif p[0] in ('IDX', 'IDX10'): I += [int(x) for x in p[1:]]
    return np.array(V), np.array(I).reshape(-1, 3)

def mesh(parts):
    """parts: list of (V, T, dx); returns MESH lines"""
    VV = []; II = []
    for V, T, dx in parts:
        b = len(VV); used = sorted(set(T.ravel())); remap = {o: i for i, o in enumerate(used)}
        for o in used:
            x, y, z, nx, ny, nz, u, v = V[o]; x += dx
            VV.append((z, y, -x, nz, ny, -nx, u, v))
        II += [b + remap[i] for i in T.ravel()]
    L = ['MESH 0 1500 1 %d %d' % (len(VV), len(II))]
    L += ['VERTEX %.4f %.4f %.4f %.4f %.4f %.4f %.5f %.5f' % v for v in VV]
    for i in range(0, len(II), 12): L.append('IDX ' + ' '.join(map(str, II[i:i + 12])))
    return L

def facade(name, seg0, seg1, wall):
    H = ['A', '1000', 'FACADE', '', 'RING 0', 'NO_ROOF_MESH', '', 'SHADER_WALL', 'TEXTURE ../../textures/atlas_leisure.png',
         'NO_BLEND 0.5', '', 'FLOOR Default']
    B = []
    for kind in ('SEGMENT', 'SEGMENT_CURVED'):
        for i, parts in enumerate((seg0, seg1)):
            B += ['%s %d' % (kind, i)] + mesh(parts) + ['']
    B += ['WALL 0 10000 0 360 %s' % wall]
    for n in range(1, 81): B.append('SPELLING ' + ' '.join(['0'] * (n - 1) + ['1']))
    open(object_path(name), 'w').write('\n'.join(H + B) + '\n'); print(name)

Vy, Ty = load('fences/chainlink_yellow_3m.obj'); Vp, Tp = load('fences/chainlink_yellow_post.obj')
facade('fences/chainlink_yellow.fac', [(Vy, Ty, 0.0)], [(Vy, Ty, 0.0), (Vp, Tp, 3.0)], 'Yellow')
Vr, Tr = load('fences/chainlink_red_white_3m.obj'); keep = Vr[Tr, 0].min(1) <= 2.9
facade('fences/chainlink_red_white.fac', [(Vr, Tr[keep], 0.0)], [(Vr, Tr, 0.0)], 'Red')
