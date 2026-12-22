"""Dense samples of the parametric gecko (rig_gecko) in its standing pose, carrying everything the
sculpted mesh takes over from it: where its texels sit in the old atlas (the colour matched to the
side photo), the skin weights, the photo pose's corrective offsets and the body coordinates."""
import contextlib, io, os, sys
import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
with contextlib.redirect_stdout(io.StringIO()):
    import rig_gecko as RG

KIND = {'body': 0, 'limb': 1, 'toe': 2, 'lid': 3}


def samples(fine=3):
    PARTS = RG.build_parts()
    dB, dN, dW, OFFS = RG.photo_corrective(PARTS)
    out = {k: [] for k in ('P', 'N', 'Pph', 'Nph', 'uv', 'J', 'W', 'dW', 'kind', 's', 'sn')}
    for sf, p, o in zip(RG.surfaces(), PARTS, OFFS[:-1]):
        key = sf['key']
        k0 = key if isinstance(key, str) else key[0]
        if k0 == 'eye':
            continue
        f = fine + (1 if k0 == 'body' else 0)
        nu, nv = sf['nu'] * f, sf['nv'] * f
        U, V = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1), indexing='ij')
        u, v = U.ravel(), V.ravel()
        P, info = sf['f'](u, v)
        J, W = sf['w'](u, v, info)
        g = P.reshape(nu + 1, nv + 1, 3)
        Pu = np.gradient(g, axis=0); Pv = np.gradient(g, axis=1)
        N = np.cross(Pu, Pv).reshape(-1, 3)
        ctr = (RG.bind_axis(info['s']) + RG.head_offset(info['s'])) if k0 == 'body' else g.reshape(-1, 3).mean(0)
        N = N * np.sign(np.sum(N * (P - ctr), -1) + 1e-12)[:, None]
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
        x0, y0, w, h = RG.atlas_rect(key)
        uv = np.stack([(x0 + .5 + u * (w - 1)) / RG.ATLAS_W, (y0 + .5 + v * (h - 1)) / RG.ATLAS_H], -1)
        mg = dW[o:o + len(p['P'])].reshape(p['nu'] + 1, p['nv'] + 1, 3)
        uu, vv = u * p['nu'], v * p['nv']
        d = np.stack([ndimage.map_coordinates(mg[..., k], [uu, vv], order=1, mode='nearest') for k in range(3)], -1)
        out['P'].append(RG.skin_points(P, J, W, RG.R_nat, RG.T_nat))
        out['N'].append(RG.skin_normals(N, J, W, RG.R_nat))
        out['Pph'].append(RG.skin_points(P, J, W, RG.R_ph, RG.T_ph) + d)
        out['Nph'].append(RG.skin_normals(N, J, W, RG.R_ph))
        out['uv'].append(uv); out['J'].append(J); out['W'].append(W); out['dW'].append(d)
        out['kind'].append(np.full(len(P), KIND[k0]))
        out['s'].append(info['s'] if k0 == 'body' else np.full(len(P), -1.0))
        out['sn'].append(info['sn'] if k0 == 'body' else np.zeros(len(P)))
    return {k: np.concatenate(v) for k, v in out.items()}


if __name__ == '__main__':
    S = samples()
    np.savez_compressed(os.environ.get('OLD_OUT', '/tmp/old_samples.npz'), **S)
    print('samples', len(S['P']))
