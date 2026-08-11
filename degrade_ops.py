import numpy as np, random
from degrade import get_blur, get_down, get_noise, get_jpeg, get_restore

OPS = ['blur_iso', 'blur_aniso', 'down', 'noise', 'jpeg']

def degrade_single(img, op):
    """Apply ONE BSRGAN operation, sampled from the same ranges as the
    composite pipeline. Returns image at original size."""
    h, w, c = img.shape

    if op == 'blur_iso':
        d = {"mode": "blur",
             "kernel_size": random.choice([7,9,11,13,15,17,19,21]),
             "is_aniso": False,
             "sigma": random.uniform(0.1, 2.8)}
        return get_blur(img, d)

    if op == 'blur_aniso':
        d = {"mode": "blur",
             "kernel_size": random.choice([7,9,11,13,15,17,19,21]),
             "is_aniso": True,
             "x_sigma": random.uniform(0.5, 8),
             "y_sigma": random.uniform(0.5, 8),
             "rotation": random.uniform(0, 180)}
        return get_blur(img, d)

    if op == 'down':
        sf = random.uniform(2, 4)
        d = {"mode": "down", "sf": sf,
             "down_mode": random.choice(["bilinear", "bicubic"])}
        img = get_down(img, d)
        return get_restore(img, h, w,
                           {"mode": "restore", "sf": sf, "need_shift": False})

    if op == 'noise':
        d = {"mode": "noise", "noise_level": random.randint(1, 25)}
        return get_noise(img, d)

    if op == 'jpeg':
        d = {"mode": "jpeg", "qf": random.randint(30, 95)}
        return get_jpeg(np.clip(img,0,255).astype(np.uint8), d).astype(np.float32)

    raise ValueError(f"unknown op: {op}")
