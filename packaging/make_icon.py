"""Draw the shield app icon with OpenCV and pack PNG frames into a .ico (no Pillow needed)."""

import struct
import sys
from pathlib import Path

import cv2
import numpy as np


def draw(size: int) -> bytes:
    s = size * 4  # supersample, then downscale for smooth edges
    img = np.zeros((s, s, 4), np.uint8)
    pts = np.array(
        [[0.50, 0.06], [0.88, 0.20], [0.84, 0.58], [0.50, 0.95], [0.16, 0.58], [0.12, 0.20]]
    ) * s
    cv2.fillPoly(img, [pts.astype(np.int32)], (214, 120, 37, 255), cv2.LINE_AA)  # BGR blue
    inner = (pts - s / 2) * 0.78 + s / 2
    cv2.fillPoly(img, [inner.astype(np.int32)], (245, 160, 66, 255), cv2.LINE_AA)
    # Eye in the middle = "camera watches for you"
    c = (s // 2, int(s * 0.47))
    cv2.ellipse(img, c, (int(s * 0.22), int(s * 0.12)), 0, 0, 360, (255, 255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(img, c, int(s * 0.085), (90, 50, 20, 255), -1, cv2.LINE_AA)
    cv2.circle(img, (c[0] + int(s * 0.03), c[1] - int(s * 0.03)), int(s * 0.025), (255, 255, 255, 255), -1, cv2.LINE_AA)
    small = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    ok, png = cv2.imencode(".png", small)
    assert ok
    return png.tobytes()


def main(out: Path) -> None:
    sizes = [16, 24, 32, 48, 64, 128, 256]
    frames = [draw(n) for n in sizes]
    header = struct.pack("<HHH", 0, 1, len(sizes))
    offset = 6 + 16 * len(sizes)
    entries = b""
    for n, data in zip(sizes, frames):
        entries += struct.pack("<BBBBHHII", n % 256, n % 256, 0, 0, 1, 32, len(data), offset)
        offset += len(data)
    out.write_bytes(header + entries + b"".join(frames))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
