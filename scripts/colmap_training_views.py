"""Stream registered observations for the selected image inventory from a COLMAP binary model."""
import struct
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def training_views(path, allowed):
    obs = np.dtype([("xy", "<f8", 2), ("id", "<i8")])
    with path.open("rb") as stream:
        for _ in range(struct.unpack("<Q", stream.read(8))[0]):
            index, w, x, y, z, tx, ty, tz, camera = struct.unpack("<i7di", stream.read(64))
            name = bytearray()
            while True:
                char = stream.read(1)
                if char == b"\0":
                    break
                if not char:
                    raise EOFError("Truncated image name")
                name.extend(char)
            name = Path(name.decode()).as_posix()
            count, = struct.unpack("<Q", stream.read(8))
            if name not in allowed:
                stream.seek(obs.itemsize * count, 1)
                continue
            data = np.frombuffer(stream.read(obs.itemsize * count), dtype=obs)
            yield name, camera, Rotation.from_quat([x, y, z, w]).as_matrix(), np.array([tx, ty, tz]), data[data["id"] >= 0]
