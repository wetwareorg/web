"""Generate deterministic rank-1, rank-3, and alpha-channel web samples."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ref"))
import web  # noqa: E402

SAMPLES = ROOT / "samples"


def save_npy(path, media):
    np.save(path, media, allow_pickle=False)


def encode(name, media_path, media):
    blob = web.encode(media)
    web_path = SAMPLES / f"{name}.web"
    web_path.write_bytes(blob)
    print(json.dumps({
        "name": name,
        "path": f"samples/{web_path.name}",
        "root": web.root(blob),
        "bytes": len(blob),
        "media": f"samples/{media_path.name}",
        "sha256": hashlib.sha256(media_path.read_bytes()).hexdigest(),
        "psnr": round(web.psnr(web.decode(blob), media), 2),
        "fit": {"steps": 10000, "lr": 0.001, "seed": 0, "optimiser": "adam"},
    }, sort_keys=True))


def main():
    t = np.arange(1024, dtype=np.float64) / 1023
    chirp = np.rint(127.5 + 127.5 * np.sin(2 * np.pi * (4 * t + 28 * t**2)))
    chirp = np.clip(chirp, 0, 255).astype(np.uint8)[:, None]
    chirp_path = SAMPLES / "chirp-1024.npy"
    save_npy(chirp_path, chirp)
    encode("chirp-1024", chirp_path, chirp)

    astronaut = web.read_png(SAMPLES / "astronaut-64.png")
    frame = web.shrink(astronaut, 2)
    pan = np.stack([np.roll(frame, 4 * k, axis=1) for k in range(8)])
    pan_path = SAMPLES / "astronaut-pan-8x32.npy"
    save_npy(pan_path, pan)
    encode("astronaut-pan-8x32", pan_path, pan)

    yy, xx = np.ogrid[:64, :64]
    alpha = (((yy - 31.5) ** 2 + (xx - 31.5) ** 2) <= 30**2).astype(np.uint8) * 255
    rgba = np.concatenate((astronaut, alpha[..., None]), axis=-1)
    rgba_path = SAMPLES / "astronaut-64-rgba.png"
    web.write_png(rgba_path, rgba)
    encode("astronaut-64-rgba", rgba_path, rgba)


if __name__ == "__main__":
    main()
