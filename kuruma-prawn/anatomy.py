"""Anatomical appendages of the Kuruma prawn, posed as in the side photo.

Every joint position below was read off the photo (pixel coordinates of the
600x209 reference). What is modelled, per body side:

  antennule (1st antenna)   3-part peduncle + 2 short flagella
  antenna (2nd antenna)     peduncle + scaphocerite (antennal scale) + 1 long flagellum
  maxillipeds 1-3           mxp3 leg-like, pointing forward under the head
  pereiopods 1-5            7 podomeres each (coxa, basis, ischium, merus, carpus,
                            propodus, dactylus); 1-3 end in a chela, 4-5 are simple
  pleopods 1-5              one pair on each of abdominal segments 1-5:
                            protopod + exopod + endopod
(uropods + telson on segment 6 belong to the body model.)

An appendage is a list of bones. A bone is a rigid piece with its own joint:
  pts    joint polyline in photo px        r     radius per point (px)
  parent index of the parent bone (-1 = attaches to the body)
  w      per point 0..1: how far it has swung outward from the body
  dy     extra depth offset (cm)           flat  thickness / width (blades)
  extra  additional rigid geometry on the same bone (fixed finger of a chela)
"""
import numpy as np

LEAN = 12.0        # degrees: outward lean shared by the walking legs and the long antennae
PODOMERES = ["coxa", "basis", "ischium", "merus", "carpus", "propodus", "dactylus"]


def _a(*p):
    return [list(map(float, q)) for q in p]


def _rot(p, c, deg):
    a = np.radians(deg)
    v = np.array(p, float) - np.array(c, float)
    return (np.array(c, float) + [v[0] * np.cos(a) - v[1] * np.sin(a), v[0] * np.sin(a) + v[1] * np.cos(a)]).tolist()


def leg(root, im, mc, cp, tip, pd=None, chelate=False, rs=1.0):
    root, im, mc, cp, tip = (np.array(q, float) for q in (root, im, mc, cp, tip))
    cb = root + (im - root) / 3
    bi = root + (im - root) * 2 / 3
    pd = np.array(pd, float) if pd is not None else cp + (tip - cp) * (0.62 if chelate else 0.6)
    J = [root, cb, bi, im, mc, cp, pd, tip]
    R = np.array([3.2, 3.2, 3.5, 3.6, 2.5, 2.1, 1.9 if chelate else 1.5, 0.5]) * rs
    W = [0, 0.6, 1, 1, 1, 1, 1, 1]      # the short basal joints carry the leg out to its lane
    bones = []
    for i in range(7):
        b = dict(name=PODOMERES[i], pts=_a(J[i], J[i + 1]), r=[R[i], R[i + 1]], parent=i - 1, w=[W[i], W[i + 1]])
        if chelate and i == 5:      # fixed finger of the claw is part of the propodus
            b["extra"] = [dict(pts=_a(pd, _rot(tip, pd, 20)), r=[1.3 * rs, 0.45], w=[1, 1])]
        bones.append(b)
    return bones


def whip(pts, r0, r1, nseg, w_in=0.3, first=0):
    """A flagellum: polyline split into nseg flexible pieces."""
    P = np.array(pts, float)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    t = np.linspace(0, s[-1], nseg * 6 + 1)
    Q = np.stack([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])], 1)
    u = t / s[-1]
    R = r0 + (r1 - r0) * u
    W = np.clip(u / w_in, 0, 1)
    out = []
    for k in range(nseg):
        a, b = k * 6, k * 6 + 7
        out.append(dict(name="flagellum", pts=Q[a:b].tolist(), r=R[a:b].tolist(), w=W[a:b].tolist(),
                        parent=first + k - 1))
    return out


def pleopod(base, pj, exo, endo):
    base, pj = np.array(base, float), np.array(pj, float)

    def ramus(tip, name, dy):
        tip = np.array(tip, float)
        return dict(name=name, pts=_a(pj, pj + (tip - pj) * 0.45, tip), r=[2.0, 3.8, 1.2], w=[0.5, 1, 1],
                    parent=0, flat=0.25, dy=dy)
    return [dict(name="protopod", pts=_a(base, pj), r=[3.0, 2.6], w=[0, 0.5], parent=-1),
            ramus(exo, "exopod", 0.11), ramus(endo, "endopod", -0.11)]


def appendages(side):
    """side = +1: the side facing the camera in the photo, -1: the far side."""
    near = side > 0
    A = []

    def add(name, kind, ident, parent, y0, spread, bones, lean=0.0):
        # lean (deg): the appendage hangs in a frame tilted outward by this angle; `spread` is then
        # its lane in that frame and its joints turn about the lane axis (see export_rig.bone_geo)
        A.append(dict(name=name, kind=kind, id=ident, parent=parent, y0=y0, spread=spread, bones=bones, lean=lean))

    # --- head ---------------------------------------------------------------
    add("antennule", "A", 1, "Body", 0.12, 0.03, [
        dict(name="peduncle", pts=_a((90, 47), (64, 45), (45, 38.5), (30, 33)), r=[2.5, 2.4, 2.1, 1.6],
             w=[0, 0.3, 0.6, 1], parent=-1),
        dict(name="flagellum (outer)", pts=_a((30, 32.5), (20, 32), (8, 32)), r=[0.7, 0.5, 0.3], w=[1, 1, 1], parent=0, dy=0.04),
        dict(name="flagellum (inner)", pts=_a((30, 34), (20, 37), (11, 40)), r=[0.7, 0.5, 0.3], w=[1, 1, 1], parent=0, dy=-0.04)])
    flag = ([(86, 51), (90, 70), (103, 100), (110, 118), (122, 150), (140, 190), (151, 206)] if near else
            [(88, 52), (100, 70), (112, 88), (130, 105), (147, 122), (170, 143), (200, 163), (220, 172),
             (250, 187), (290, 199), (308, 206)])
    fl = whip([(85, 48)] + flag, 1.0, 0.35, 7, first=2)
    fl[0]["parent"] = 0
    add("antenna", "A", 2, "Body", 0.42, 0.92, [
        dict(name="peduncle", pts=_a((96, 51), (90, 48.5), (85, 48)), r=[3.0, 2.8, 2.3], w=[0, 0, 0], parent=-1),
        # the antennal scale is the outer branch (exopod) of the antenna
        dict(name="scaphocerite", pts=_a((86, 44), (72, 38), (58, 33), (44, 27), (34, 22), (28, 19.5)),
             r=[3, 5.5, 6.5, 6, 4.5, 2], w=[0] * 6, parent=0, flat=0.2, dy=-0.02)] + fl,
        lean=LEAN)
    # --- mouthparts -----------------------------------------------------------
    add("maxilliped 1", "S", 4, "Body", 0.05, 0.0, [
        dict(name="endopod", pts=_a((150, 85), (146, 90), (141, 92)), r=[0.8, 0.7, 0.5], w=[0, 0, 0], parent=-1)])
    add("maxilliped 2", "S", 5, "Body", 0.06, 0.0, [
        dict(name="endopod", pts=_a((161, 91), (156, 96), (150, 98)), r=[1.1, 1.0, 0.7], w=[0, 0, 0], parent=-1)])
    add("maxilliped 3", "M", 6, "Body", 0.20, 0.0,
        leg((153, 84), (146, 87), (125, 80), (108, 67), (93, 57), rs=0.8))
    # --- walking legs ---------------------------------------------------------
    if near:
        P = [dict(root=(170, 89), im=(163, 98), mc=(140, 101), cp=(119, 106), tip=(92, 115), chelate=True),
             dict(root=(188, 96), im=(180, 104), mc=(139, 95), cp=(113, 124), tip=(100, 157), chelate=True),
             dict(root=(205, 102), im=(196, 110), mc=(148, 120), cp=(128, 148), tip=(113, 175), chelate=True),
             dict(root=(222, 107), im=(214, 117), mc=(165, 119), cp=(163, 150), pd=(173, 176), tip=(186, 187), rs=0.8),
             dict(root=(238, 110), im=(228, 119), mc=(187, 129), cp=(195, 155), pd=(215, 163), tip=(232, 157), rs=0.8)]
    else:
        P = [dict(root=(170, 89), im=(163, 98), mc=(134, 97), cp=(112, 89), tip=(93, 109), chelate=True),
             dict(root=(188, 96), im=(181, 108), mc=(143, 103), cp=(113, 126), tip=(100, 158), chelate=True),
             dict(root=(205, 102), im=(197, 114), mc=(152, 125), cp=(129, 149), tip=(114, 175), chelate=True),
             dict(root=(222, 107), im=(214, 118), mc=(179, 130), cp=(171, 150), pd=(174, 163), tip=(185, 170), rs=0.8),
             dict(root=(238, 110), im=(228, 120), mc=(176, 146), cp=(182, 162), pd=(197, 171), tip=(212, 170), rs=0.8)]
    # Seen from the front the legs are staggered: every leg stands in its own lane, and all of
    # them lean outward together. Legs that cross each other in the side view are at least a
    # leg's thickness apart in lane, and since the joints turn about the lane axis they stay so.
    LANE = [0.20, 0.51, 0.80, -0.04, 0.38]
    for i, p in enumerate(P):
        add(f"pereiopod {i + 1}", "W", 11 + i, "Body", 0.30, LANE[i], leg(**p), lean=LEAN)
    # --- swimmerets ------------------------------------------------------------
    PL = [((268, 108), (262, 118), (239, 139), (258, 134)),
          ((310, 108), (305, 118), (290, 141), (302, 147)),
          ((350, 102), (346, 110), (337, 120), (352, 117)),     # 3-5 lie folded back along the belly
          ((388, 93), (392, 98), (412, 95), (406, 99)),
          ((428, 83), (432, 87), (448, 82), (444, 86))]
    for i, p in enumerate(PL):
        # exopod outside, endopod inside; neighbouring pairs are offset sideways by one blade
        # thickness so the blades shingle past each other when the abdomen curls
        add(f"pleopod {i + 1}", f"P{i + 1}", 21 + i, f"Seg{i + 1}", 0.25 if i % 2 == 0 else 0.37, 0.08, pleopod(*p))
    return A
