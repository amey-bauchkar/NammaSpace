"""Register export cameras to a textured GLB using RGB feature correspondences."""
import numpy as np

from namma.capture.polycam_raw import opencv_c2w, scaled_K
from namma.studio.mesh_import import _accessor, _parse_glb, scene_primitives
from namma.studio.mesh_repair import _texture


class TexturedSurface:
    def __init__(self, glb):
        import open3d as o3d

        self.tensor = o3d.core.Tensor
        self.scene = o3d.t.geometry.RaycastingScene()
        self.textures = {}
        doc, binary = _parse_glb(glb)
        for p, matrix in scene_primitives(doc):
            attrs = p["attributes"]
            if p.get("mode", 4) != 4:
                continue
            v = _accessor(doc, binary, attrs["POSITION"])
            v = (v @ matrix[:3, :3].T + matrix[:3, 3]).astype(np.float32)
            f = (_accessor(doc, binary, p["indices"]) if "indices" in p else np.arange(len(v)))
            f = f.reshape(-1, 3).astype(np.uint32)
            gid = self.scene.add_triangles(self.tensor(v), self.tensor(f))
            tex = _texture(doc, binary, p) if "TEXCOORD_0" in attrs else None
            if tex is not None:
                uv = _accessor(doc, binary, attrs["TEXCOORD_0"])[f]
                self.textures[gid] = uv, tex

    def cast(self, K, c2w, width, height):
        y, x = np.mgrid[:height, :width]
        rays_camera = np.stack(((x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.ones_like(x)), axis=-1)
        dirs = rays_camera @ c2w[:3, :3].T
        origins = np.broadcast_to(c2w[:3, 3], dirs.shape)
        rays = np.concatenate((origins, dirs), axis=-1).astype(np.float32)
        hits = self.scene.cast_rays(self.tensor(rays))
        return rays, hits

    def texture_coordinates(self, hits):
        geometry = hits["geometry_ids"].numpy()
        faces = hits["primitive_ids"].numpy()
        bary = hits["primitive_uvs"].numpy()
        for gid, (uv, tex) in self.textures.items():
            pixels = geometry == gid
            if not pixels.any():
                continue
            b = bary[pixels]
            u, v = np.einsum("ij,ijk->ik", np.c_[1 - b.sum(axis=1), b], uv[faces[pixels]]).T
            yield gid, pixels, u, v

    def render(self, K, c2w, width, height):
        rays, hits = self.cast(K, c2w, width, height)
        rgb = np.zeros((height, width, 3), np.uint8)
        mask = np.zeros((height, width), np.uint8)
        for gid, pixels, u, v in self.texture_coordinates(hits):
            tex = self.textures[gid][1]
            rgb[pixels] = tex[np.clip((v * tex.shape[0]).astype(int), 0, tex.shape[0] - 1),
                              np.clip((u * tex.shape[1]).astype(int), 0, tex.shape[1] - 1)]
            mask[pixels] = 255
        return rgb, mask, rays, hits["t_hit"].numpy()


def _match_view(surface, ex, kid, guess, sift, matcher):
    import cv2

    width, height = 512, 384
    K = scaled_K(ex.intrinsics(kid), (height, width))
    original = opencv_c2w(ex.pose(kid))
    estimated = guess @ original
    photo = cv2.resize(ex.image(kid, gray=True), (width, height), interpolation=cv2.INTER_AREA)
    rgb, mask, rays, depth = surface.render(K, estimated, width, height)
    p, pd = sift.detectAndCompute(photo, None)
    q, qd = sift.detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), mask)
    if pd is None or qd is None or len(qd) < 2:
        return None
    matches = [a for a, b in matcher.knnMatch(pd, qd, k=2) if a.distance < 0.78 * b.distance]
    if len(matches) < 12:
        return None
    image = np.array([p[m.queryIdx].pt for m in matches], np.float32)
    coords = np.rint([q[m.trainIdx].pt for m in matches]).astype(int)
    x, y = np.clip(coords[:, 0], 0, width - 1), np.clip(coords[:, 1], 0, height - 1)
    # Multiple photo features can claim the same render feature. Count a mesh position only once.
    _, unique = np.unique(np.c_[x, y], axis=0, return_index=True)
    use = unique[mask[y[unique], x[unique]] > 0]
    if len(use) < 12:
        return None
    x, y = x[use], y[use]
    world = rays[y, x, :3] + rays[y, x, 3:] * depth[y, x, None]
    image = image[use]
    ok, r, t, inliers = cv2.solvePnPRansac(world, image, K, None, iterationsCount=1000, reprojectionError=3.5)
    if not ok or inliers is None or len(inliers) < max(12, 0.35 * len(use)):
        return None
    i = inliers[:, 0]
    R = cv2.Rodrigues(r)[0]
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R.T, (-R.T @ t).ravel()
    if np.linalg.norm(T[:3, 3] - estimated[:3, 3]) > 1.5:
        return None
    return T @ np.linalg.inv(original), len(i)


def textured_alignment(glb, export, guess):
    """Estimate one rigid transform backed by matches in multiple parts of the scan."""
    import cv2
    from scipy.spatial.distance import cdist
    from scipy.spatial.transform import Rotation

    surface = TexturedSurface(glb)
    if not surface.textures:
        return None
    sift = cv2.SIFT_create(nfeatures=4000, contrastThreshold=0.015)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    samples = np.unique(np.linspace(0, len(export.ids) - 1, min(54, len(export.ids)), dtype=int))
    # Refitting once from the consensus brings more projected views inside the feature matching window.
    for _ in range(2):
        rows = [(i, result) for i in samples
                if (result := _match_view(surface, export, export.ids[i], guess, sift, matcher)) is not None]
        if len(rows) < 8:
            return None
        transforms = np.stack([result[0] for _, result in rows])
        translations = transforms[:, :3, 3]
        rotations = Rotation.from_matrix(transforms[:, :3, :3])
        dots = np.abs(rotations.as_quat() @ rotations.as_quat().T)
        agreement = (cdist(translations, translations) <= 0.30) & (dots >= np.cos(np.radians(4) / 2))
        keep = agreement[agreement.sum(axis=1).argmax()]
        positions = np.array([idx for idx, _ in rows])[keep]
        if len(positions) < 8 or len(set(4 * positions // len(export.ids))) < 3:
            return None
        guess = np.eye(4)
        guess[:3, :3] = rotations[keep].mean().as_matrix()
        guess[:3, 3] = np.median(translations[keep], axis=0)
    return guess, {"sampled_views": len(samples), "matched_views": len(rows), "agreeing_views": len(positions),
                   "inliers": int(sum(row[1][1] for row, k in zip(rows, keep) if k))}
