"""The sculpted Blender gecko made ready for the web: skin weights, the photo pose's corrective
shape and the colour taken over from the parametric gecko (whose texture was matched to the side
photo), skin relief baked as a normal map, eyes painted; written as one skinned glTF.

  python3 blender/finish.py   (FINAL=<gecko_blend export .npz>, OLD=<old_samples .npz>)
"""
import contextlib, io, math, os, sys
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage, sparse
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
with contextlib.redirect_stdout(io.StringIO()):
    import rig_gecko as RG
    import gecko_tex as GT
import gecko_glb

smooth = GT.smooth
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
BIND = np.array(RG.SK.bind)
NJ = len(RG.SK.names)


def neighbours(Q, NQ, O, tree, k=12, sigma=.06):
    """the old surface's samples around each query point that face the same way, with weights"""
    d, I = tree.query(Q, k=k)
    cos = np.einsum('nkc,nc->nk', O['N'][I], NQ)
    w = np.exp(-(d / sigma) ** 2) * smooth(.1, .6, cos)
    bad = w.sum(1) < 1e-8                                   # nothing near facing this way: the closest
    w[bad] = 0; w[bad, np.argmax(cos[bad] - d[bad] * 4, axis=1)] = 1
    return I, w / w.sum(1, keepdims=True)


def skin_weights(P, N, F, eye, O, tree):
    I, w = neighbours(P, N, O, tree, k=16, sigma=.12)
    n = len(P)
    rows = np.repeat(np.arange(n), I.shape[1] * 2)
    cols = O['J'][I].reshape(n, -1)
    vals = (w[..., None] * O['W'][I]).reshape(n, -1)
    M = sparse.csr_matrix((vals.ravel(), (rows, cols.ravel())), shape=(n, NJ))
    # a few rounds of smoothing over the surface: no seams where limbs meet the body
    e0 = np.concatenate([F[:, 0], F[:, 1], F[:, 2]]); e1 = np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    A = sparse.csr_matrix((np.ones(len(e0)), (e0, e1)), shape=(n, n))
    A = A + A.T; A.data[:] = 1
    deg = np.asarray(A.sum(1)).ravel()
    Lm = sparse.diags(1 / np.maximum(deg, 1)) @ A
    for _ in range(6):
        M = (M + Lm @ M) * .5
    M = M.toarray()
    M[eye] = 0; M[eye, RG.J_HEAD] = 1
    J = np.argsort(-M, axis=1)[:, :4]
    W = np.take_along_axis(M, J, 1)
    W[W < .01] = 0
    W /= W.sum(1, keepdims=True)
    return J, W


def unskin(P, N, J, W, R, T):
    """bind-pose positions and normals of posed points (LBS inverted per vertex)"""
    Msum = np.einsum('nk,nkab->nab', W, R[J])
    off = np.einsum('nk,nka->na', W, T[J] - np.einsum('nkab,nkb->nka', R[J], BIND[J]))
    Pb = np.linalg.solve(Msum, (P - off)[..., None])[..., 0]
    Nb = unit(np.linalg.solve(Msum, N[..., None])[..., 0])
    return Pb, Nb


def vertex_normals(P, F):
    key = np.round(P, 5)
    _, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.ravel()
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    acc = np.zeros((inv.max() + 1, 3))
    for k in range(3):
        np.add.at(acc, inv[F[:, k]], fn)
    return unit(acc[inv])


def photo_corrective(P, N, I, J, Wt, eye, rounds=8, sc=4):
    """a shape correction for the photo pose only: outline vertices moved in the image plane onto
    the photo's outline, the moves spread smoothly over the surface (as rig_gecko.photo_corrective)"""
    PF = RG.PF
    Pp = RG.skin_points(P, J, Wt, RG.R_ph, RG.T_ph); Np = RG.skin_normals(N, J, Wt, RG.R_ph)
    key = np.round(P, 5)
    _, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.ravel(); nW = inv.max() + 1
    e = inv[np.vstack([I[:, [0, 1]], I[:, [1, 2]], I[:, [2, 0]]])]
    A = sparse.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(nW, nW)).tocsr()
    A.data[:] = 1
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)[:, None]
    m4 = ndimage.zoom(PF.alpha_matte(), sc, order=1) > .5
    phi = RG.sdf(m4, sc)
    gy, gx = np.gradient(ndimage.gaussian_filter(phi, 1.0))
    x0, y0, _ = PF.project(Pp)
    graze = np.abs(Np @ np.array([0, PF.CE, PF.SE]))
    samp = lambda img, x, y: ndimage.map_coordinates(img, [y * sc - .5, x * sc - .5], order=1, mode='nearest')
    D = np.zeros((nW, 2))
    fixed = np.zeros(nW, bool); fixed[inv[eye]] = True
    for it in range(rounds):
        X = x0 + D[inv, 0]; Y = y0 + D[inv, 1]
        mm = RG.raster_xy(X, Y, I, sc)
        psi = RG.sdf(mm, sc)
        f_phi = samp(phi, X, Y); f_psi = samp(psi, X, Y)
        gxv, gyv = samp(gx, X, Y), samp(gy, X, Y); gn = np.hypot(gxv, gyv) + 1e-9
        sil = (np.abs(f_psi) < .9) & (graze < .45) & ~eye
        step = -np.clip(f_phi, -2.5, 2.5)[:, None] * np.c_[gxv / gn, gyv / gn]
        c = np.zeros((nW, 2)); n = np.zeros(nW)
        np.add.at(c, inv[sil], step[sil]); np.add.at(n, inv[sil], 1)
        con = n > 0; c[con] /= n[con, None]
        Fm = np.zeros((nW, 2))
        for _ in range(250):
            Fm = (A @ Fm) / deg; Fm[con] = c[con]
        for _ in range(15):
            Fm = .5 * Fm + .5 * (A @ Fm) / deg
        D += Fm
        print(f'  corrective round {it}: IoU (4x) {(mm & m4).sum() / (mm | m4).sum():.4f}, outline verts {int(con.sum())}, max move {np.abs(D).max():.2f} px')
    # the eyes ride along with the skin round them
    ex = np.array([-PF.K, 0, 0]); ey = PF.K * np.array([0, PF.SE, -PF.CE])
    dW = D[inv, 0:1] * ex + D[inv, 1:2] * ey
    if eye.any():
        tr = cKDTree(P[~eye]); _, nb = tr.query(P[eye], k=8)
        dW[eye] = dW[~eye][nb].mean(1)
    M = np.einsum('nk,nkab->nab', Wt, RG.R_ph[J])
    return np.linalg.solve(M, dW[..., None])[..., 0]


def fill(a, m):
    idx = ndimage.distance_transform_edt(~m, return_distances=False, return_indices=True)
    return a[idx[0], idx[1]]


def eye_frames():
    S = np.load(os.environ.get('SDF', '/tmp/gecko_sdf.npz'))
    out = []
    for c, o in zip(S['eye_c'], S['eye_out']):
        o = unit(o); up = unit(np.array([0, 0, 1.0]) - o * o[2]); x = np.cross(up, o)
        out.append((c, x, up, o))
    return out


def old_in_photo(O, old, sc=2):
    """the parametric gecko's albedo as the photo camera sees it in the photo pose (z-buffered
    splats of its samples): the colour it took from each photo pixel"""
    PF = RG.PF
    view = np.array([0, PF.CE, PF.SE])
    x, y, dep = PF.project(O['Pph'])
    ok = (O['Nph'] @ view) > .05
    xi = np.clip((x[ok] * sc).astype(int), 0, PF.PW * sc - 1); yi = np.clip((y[ok] * sc).astype(int), 0, PF.PH * sc - 1)
    pix = yi * PF.PW * sc + xi
    o = np.lexsort((-dep[ok], pix))                         # per pixel, the nearest first
    pix_s = pix[o]; first = np.r_[True, pix_s[1:] != pix_s[:-1]]
    idx = np.nonzero(ok)[0][o][first]
    H0, W0 = old.shape[:2]
    uv = O['uv'][idx]
    img = np.zeros((PF.PH * sc * PF.PW * sc, 3)); has = np.zeros(PF.PH * sc * PF.PW * sc, bool)
    for c in range(3):
        img[pix_s[first], c] = ndimage.map_coordinates(old[..., c], [uv[:, 1] * H0 - .5, uv[:, 0] * W0 - .5], order=1, mode='nearest')
    has[pix_s[first]] = True
    img = img.reshape(PF.PH * sc, PF.PW * sc, 3); has = has.reshape(PF.PH * sc, PF.PW * sc)
    has2 = ndimage.binary_closing(has, iterations=2) & ndimage.binary_erosion(np.kron(PF.MASK, np.ones((sc, sc), bool)), iterations=sc)
    img = fill(img, has)
    kimg = np.full(PF.PH * sc * PF.PW * sc, -1); kimg[pix_s[first]] = O['kind'][idx]
    kimg = kimg.reshape(PF.PH * sc, PF.PW * sc)
    kimg = fill(kimg, kimg >= 0)
    return img, has2, kimg


def texture(Pimg, Nimg, eye_tex, O, tree, size, ph=None):
    m = (Pimg[..., 3] > .5) | eye_tex
    P = Pimg[..., :3]; N = unit(Nimg[..., :3])
    sk = m & ~eye_tex
    Q, NQ = P[sk], N[sk]
    I, w = neighbours(Q, NQ, O, tree, k=8, sigma=.04)
    old = np.asarray(Image.open(os.path.join(ROOT, 'renders', 'albedo.jpg')).convert('RGB')).astype(np.float32) / 255
    H0, W0 = old.shape[:2]
    uv = O['uv'][I]
    xs = uv[..., 0] * W0 - .5; ys = uv[..., 1] * H0 - .5
    col = np.zeros((len(Q), 3))
    for c in range(3):
        v = ndimage.map_coordinates(old[..., c], [ys.ravel(), xs.ravel()], order=1, mode='nearest').reshape(xs.shape)
        col[:, c] = (v * w).sum(1)
    kind_q = O['kind'][I[:, 0]]
    if ph is not None:
        # where the photo sees the new surface: the colour from that very photo pixel
        PF = RG.PF; sc = 2
        Pph, Nph = ph(Q)
        view = np.array([0, PF.CE, PF.SE])
        x, y, dep = PF.project(Pph)
        xi = np.clip((x * sc).astype(int), 0, PF.PW * sc - 1); yi = np.clip((y * sc).astype(int), 0, PF.PH * sc - 1)
        zb = np.full(PF.PH * sc * PF.PW * sc, -1e9); np.maximum.at(zb, yi * PF.PW * sc + xi, dep)
        zb = zb.reshape(PF.PH * sc, PF.PW * sc)
        vis = smooth(.10, .04, zb[yi, xi] - dep) * smooth(.15, .4, Nph @ view)
        # the photo itself, its light divided out (as gecko_tex does for the parametric gecko)
        SS = GT.SS
        T4 = GT.to_lin(PF.target4(SS))
        cp = os.path.join(ROOT, 'reference', 'color_corr_rig.npy')
        corr = np.clip(np.load(cp), .6, 1.8) if os.path.exists(cp) else np.ones_like(T4)
        if corr.shape != T4.shape:
            corr = np.ones_like(T4)
        inner = ndimage.gaussian_filter(ndimage.binary_erosion(PF.MASK, iterations=1).astype(float), .7)
        vis = vis * ndimage.map_coordinates(inner, [y - .5, x - .5], order=1)
        _, _, kimg = old_in_photo(O, old, sc)
        kseen = kimg[yi, xi]
        limbish = lambda k: (k == 1) | (k == 2)
        same = limbish(kseen) == limbish(kind_q)
        vis = vis * same
        smp = lambda img: np.stack([ndimage.map_coordinates(img[..., c], [y * SS - .5, x * SS - .5], order=1, mode='nearest') for c in range(3)], -1)
        pc = GT.to_srgb(smp(T4) * smp(corr) / GT.light(Nph))
        has = None
        col = col * (1 - vis[:, None]) + pc * vis[:, None]
        print(f'  photo-seen texels {float((vis > .5).mean()):.2f}')
        if os.environ.get('DEBUG'):
            v0 = smooth(.10, .04, zb[yi, xi] - dep); v1 = smooth(.15, .4, Nph @ view)
            dbg = np.zeros((PF.PH * sc, PF.PW * sc, 3))
            for k, a in enumerate((v0, v1, vis)):
                im = np.zeros(PF.PH * sc * PF.PW * sc); np.maximum.at(im, yi * PF.PW * sc + xi, a); dbg[..., k] = im.reshape(dbg.shape[:2])

            Image.fromarray((dbg * 255).astype(np.uint8)).resize((PF.PW * 4, PF.PH * 4)).save(os.path.join(os.environ.get('OUTDIR', '/tmp'), 'vis_dbg.png'))
    alb = np.zeros(P.shape)
    alb[sk] = col
    # region info for the relief
    kind = O['kind'][I[:, 0]]; s = (O['s'][I] * w).sum(1); sn = (O['sn'][I] * w).sum(1)
    # ---- eyes
    for c, x, up, o in eye_frames():
        e = eye_tex & (np.linalg.norm(P - c, axis=-1) < .6)
        if not e.any():
            continue
        q = (P[e] - c) / .44
        g = dict(x=q @ x, y=q @ up, z=q @ o)
        alb[e] = GT.to_srgb(GT.eye_colour(g))
    # ---- relief (cm)
    Pq = Q
    d1, r1 = GT.worley(Pq, .085, 11)
    h = .006 * smooth(.034, .0, d1) * (.6 + .4 * r1)
    body = kind == 0
    dors = smooth(-.45, .05, sn) * smooth(RG.LEN, RG.LEN - 3, s) * smooth(.8, 2.0, s) * body
    headm = smooth(RG.S_HEAD + .4, RG.S_HEAD - .2, s)
    d2, r2 = GT.worley(Pq, .22, 23)
    tub = smooth(1, 0, d2 / (.085 * (.75 + .5 * r2))) ** 1.5 * (.6 + .4 * r2)
    h = h + .03 * tub * dors * (1 - .7 * headm) * (r2 > .25)
    d3, r3 = GT.worley(Pq, .2, 31)
    h = h + .02 * smooth(1, 0, d3 / (.07 * (.75 + .5 * r3))) ** 1.5 * (r3 > .35) * (kind == 1)
    hgt = np.zeros(P.shape[:2]); hgt[sk] = h
    hgt = fill(hgt, sk); Pf = fill(P, m)
    du = np.linalg.norm(np.gradient(Pf, axis=1), axis=-1); dv = np.linalg.norm(np.gradient(Pf, axis=0), axis=-1)
    hx = np.gradient(hgt, axis=1) / np.maximum(du, 1e-5); hy = np.gradient(hgt, axis=0) / np.maximum(dv, 1e-5)
    nrm = unit(np.stack([-hx, hy, np.ones_like(hx)], -1)) * .5 + .5
    nrm[eye_tex] = (.5, .5, 1)
    mr = np.zeros(P.shape); mr[..., 0] = 1; mr[..., 1] = .62
    mr[sk, 1] = .62 - .12 * np.clip(h / .03, 0, 1)            # tubercle tops a little glossier
    mr[eye_tex, 1] = .12
    alb = fill(alb, m); nrm = fill(nrm, m); mr = fill(mr, m)
    return np.clip(alb, 0, 1), np.clip(nrm, 0, 1), np.clip(mr, 0, 1)


if __name__ == '__main__':
    import time
    t0 = time.time()
    D = np.load(os.environ['FINAL']); O = dict(np.load(os.environ['OLD']))
    tree = cKDTree(O['P'])
    P, N, F, eye = D['P'].astype(float), D['N'].astype(float), D['F'], D['eye']
    UV = D['UV'].copy(); UV[:, 1] = 1 - UV[:, 1]               # Blender's v runs up, glTF's down
    J, W = skin_weights(P, N, F, eye, O, tree)
    if 'WJ' in D.files and os.environ.get('AUTOW', '1') == '1':          # Blender's bone-heat weights
        WJ, WW = D['WJ'], D['WW'].astype(float)
        ok = (WW.sum(1) > .2) & ~eye
        WW = WW / np.maximum(WW.sum(1, keepdims=True), 1e-9)
        J[ok], W[ok] = WJ[ok], WW[ok]
        print('bone-heat weights on', int(ok.sum()), 'of', len(P), 'vertices')
    Pb, Nb = unskin(P, N, J, W, RG.R_nat, RG.T_nat)
    # the photo pose's corrective shape
    dB = photo_corrective(Pb, Nb, F, J, W, eye)
    dN = vertex_normals(Pb + dB, F) - vertex_normals(Pb, F)
    dN[eye] = 0
    # check against the photo
    ref = RG.PF.MASK
    for nm, d in (('no corrective', 0), ('with corrective', dB)):
        Pp = RG.skin_points(Pb + d, J, W, RG.R_ph, RG.T_ph)
        m1 = RG.raster(Pp, F).reshape(RG.PF.PH, 4, RG.PF.PW, 4).mean((1, 3)) > .5
        print(f'photo pose {nm}: IoU {(ref & m1).sum() / (ref | m1).sum():.3f}, photo only {int((ref & ~m1).sum())}, model only {int((~ref & m1).sum())}')
    # texture
    size = D['Pimg'].shape[0]
    Pimg = D['Pimg'][::-1]; Nimg = D['Nimg'][::-1]
    im = Image.new('L', (size, size), 0); dr = ImageDraw.Draw(im)
    for t in F[eye[F].all(1)]:
        dr.polygon([tuple(UV[i] * size) for i in t], fill=255)
    eye_tex = np.asarray(im) > 127
    vt = cKDTree(P)
    Mn = np.einsum('nk,nkab->nab', W, RG.R_nat[J]); Mp = np.einsum('nk,nkab->nab', W, RG.R_ph[J])
    Rrel = Mp @ np.linalg.inv(Mn)
    Pv_ph = RG.skin_points(Pb + dB, J, W, RG.R_ph, RG.T_ph)

    def ph(Q):
        _, i = vt.query(Q)
        return Pv_ph[i] + np.einsum('nab,nb->na', Rrel[i], Q - P[i]), unit(np.einsum('nab,nb->na', Rrel[i], fill_n(Q, i)))
    fill_n = lambda Q, i: N[i]
    alb, nrm, mr = texture(Pimg, Nimg, eye_tex, O, tree, size, ph)
    Image.fromarray((alb * 255).astype(np.uint8)).save(os.path.join(os.environ.get('OUTDIR', '/tmp'), 'albedo_new.jpg'), quality=92)
    images = [(gecko_glb.img_bytes(alb, 'JPEG', quality=90), 'image/jpeg'),
              (gecko_glb.img_bytes(nrm, 'JPEG', quality=92), 'image/jpeg'),
              (gecko_glb.img_bytes(mr, 'JPEG', quality=90), 'image/jpeg')]
    origin = [(P[:, 0].max() + P[:, 0].min()) / 2, (P[:, 1].max() + P[:, 1].min()) / 2, 0.0]
    out = os.environ.get('GLB', os.path.join(ROOT, 'leopard_gecko.glb'))
    gecko_glb.write(out, RG.SK.names, RG.SK.parent, BIND, {'natural': (RG.R_nat, RG.T_nat), 'photo': (RG.R_ph, RG.T_ph)},
                    Pb, Nb, UV, F, J, W, images, origin, morph=('photo', dB, dN))
    print(f'wrote {out}: {len(P)} verts, {len(F)} tris, {os.path.getsize(out) // 1024} KB, ground min z {P[:, 2].min():.3f}, {time.time() - t0:.0f} s')
    RG.PF.save_camera(origin, os.path.join(ROOT, 'renders', 'camera.json'))
