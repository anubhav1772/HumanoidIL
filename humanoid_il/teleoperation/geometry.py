"""Small SO(3) helpers; matrices map local axes to the neutral operator frame."""
import numpy as np


def unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if not np.isfinite(n) or n < 1e-8:
        raise ValueError('Degenerate direction')
    return v / n


def frame_xy(x, y_hint):
    x = unit(x)
    y = unit(y_hint - x * np.dot(x, y_hint))
    return np.column_stack((x, y, np.cross(x, y)))


def body_frame(left, up_hint):
    y = unit(left)
    x = unit(np.cross(y, up_hint))
    return np.column_stack((x, y, np.cross(x, y)))


def foot_frame(ankle, heel, toe):
    x = unit(toe - heel)
    z = unit((ankle - heel) - x * np.dot(x, ankle - heel))
    return frame_xy(x, np.cross(z, x))


def transport(previous, direction):
    """Minimal swing from previous local X to direction; twist is a convention."""
    x, target = previous[:, 0], unit(direction)
    cross = np.cross(x, target)
    c = np.clip(np.dot(x, target), -1., 1.)
    s = np.linalg.norm(cross)
    if s < 1e-8:
        axis = previous[:, 1]
        rot = np.eye(3) if c >= 0 else 2 * np.outer(axis, axis) - np.eye(3)
    else:
        a, b, d = cross / s
        k = np.array([[0., -d, b], [d, 0., -a], [-b, a, 0.]])
        rot = np.eye(3) + s * k + (1 - c) * (k @ k)
    return frame_xy(target, rot @ previous[:, 1])


def quat_wxyz(r):
    """Convert a proper rotation matrix to a unit scalar-first quaternion."""
    r = np.asarray(r, dtype=float)
    if r.shape != (3, 3) or not np.allclose(r.T @ r, np.eye(3), atol=1e-7) or not np.isclose(np.linalg.det(r), 1):
        raise ValueError('Expected proper rotation')
    t = np.trace(r)
    if t > 0:
        s = 2 * np.sqrt(t + 1)
        q = [s / 4, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(r)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(1 + r[i, i] - r[j, j] - r[k, k])
        q = np.zeros(4)
        q[0], q[i + 1] = (r[k, j] - r[j, k]) / s, s / 4
        q[j + 1], q[k + 1] = (r[j, i] + r[i, j]) / s, (r[k, i] + r[i, k]) / s
    return unit(q)
