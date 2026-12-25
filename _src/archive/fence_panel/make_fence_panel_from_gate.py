# Yellow framed chain-link fence as a type-2 facade, built from the panels of the Tsuniv apron gate model
# (tsuniv_gate_apron.obj, modelled from photos): post + 2.47 m framed panel per segment, end segment adds the last post.
# Also cuts the wicket (centre of the gate model, |x| < 1.1 m) out as its own object, re-centred on the fence line,
# so it can stand in a gap of the facade.
#   python3 make_fence_panel_from_gate.py <dir with tsuniv_gate_apron.obj> <out dir>
# Writes fence_mesh_yellow.fac (texture ../_tex/ua_af_fence_panel.png) and tsuniv_wicket.obj (texture tsuniv_gate.png).
import numpy as np, sys, os
SRC, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
V = []; I = []; head = []
for l in open(os.path.join(SRC, 'tsuniv_gate_apron.obj')):
    p = l.split()
    if not p: continue
    if p[0] == 'VT': V.append([float(x) for x in p[1:9]])
    elif p[0] in ('IDX', 'IDX10'): I += [int(x) for x in p[1:]]
V = np.array(V); T = np.array(I).reshape(-1, 3); C = V[T, :3].mean(1)
ZL = 0.29                       # the gate's fence line lies at z = -0.29 in its own model
X0, PITCH = -5.83, 2.47         # first post centre, post-to-post spacing

def mesh(tris, dx):
    used = sorted(set(tris.ravel())); remap = {o: i for i, o in enumerate(used)}; VV = []
    for o in used:
        x, y, z, nx, ny, nz, u, v = V[o]; x = x - X0 + dx; z = z + ZL
        VV.append((z, y, -x, nz, ny, -nx, u, v))            # facade: segment along -Z, face to +X (proper rotation)
    II = [remap[i] for i in tris.ravel()]
    L = ['MESH 0 1500 1 %d %d' % (len(VV), len(II))]
    L += ['VERTEX %.4f %.4f %.4f %.4f %.4f %.4f %.5f %.5f' % v for v in VV]
    for i in range(0, len(II), 12): L.append('IDX ' + ' '.join(map(str, II[i:i + 12])))
    return L

seg0 = T[(C[:, 0] >= -6.0) & (C[:, 0] < -3.55)]               # post + framed panel
post = T[(C[:, 0] >= -3.55) & (C[:, 0] < -3.25)]              # the next post
H = ['A', '1000', 'FACADE', '', 'RING 0', 'NO_ROOF_MESH', '', 'SHADER_WALL', 'TEXTURE ../_tex/ua_af_fence_panel.png',
     'TEXTURE_NORMAL 1.0 ../_tex/ua_af_fence_panel_NML.png', 'NORMAL_METALNESS', 'NO_BLEND 0.5', '', 'FLOOR Default']
B = []
for kind in ('SEGMENT', 'SEGMENT_CURVED'):
    B += ['%s 0' % kind] + mesh(seg0, 0.0) + ['']
    B += ['%s 1' % kind] + mesh(np.vstack([seg0, post]), 0.0) + ['']
B += ['WALL 0 10000 0 360 Yellow']
for n in range(1, 100): B.append('SPELLING ' + ' '.join(['0'] * (n - 1) + ['1']))
open(os.path.join(OUT, 'fence_mesh_yellow.fac'), 'w').write('\n'.join(H + B) + '\n')

# wicket object
xmn = V[T, 0].min(1); xmx = V[T, 0].max(1)
W = T[(np.abs(C[:, 0]) < 1.1) & (xmn > -1.05) & (xmx < 1.05)]; used = sorted(set(W.ravel())); remap = {o: i for i, o in enumerate(used)}
L = ['I', '800', 'OBJ', '', 'TEXTURE\ttsuniv_gate.png', 'TEXTURE_NORMAL\ttsuniv_gate_NML.png', 'NORMAL_METALNESS', 'GLOBAL_specular\t1',
     'POINT_COUNTS\t%d\t0\t0\t%d' % (len(used), W.size), '']
for o in used:
    v = V[o].copy(); v[2] += ZL; L.append('VT\t' + '\t'.join('%.6f' % x for x in v))
IX = [remap[i] for i in W.ravel()]; L.append('')
for k in range(0, len(IX) - len(IX) % 10, 10): L.append('IDX10\t' + '\t'.join(map(str, IX[k:k + 10])))
for k in range(len(IX) - len(IX) % 10, len(IX)): L.append('IDX\t%d' % IX[k])
L += ['', '\tATTR_no_blend\t0.5', '\tTRIS\t0 %d' % len(IX), '']
open(os.path.join(OUT, 'tsuniv_wicket.obj'), 'w').write('\n'.join(L))
xs = V[used, 0]; print('segment tris', len(seg0), 'post tris', len(post), 'wicket tris', len(W), 'wicket x', xs.min().round(2), xs.max().round(2))
