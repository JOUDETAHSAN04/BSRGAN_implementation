import numpy as np
from degrade import (get_degrade_seq, get_blur, get_down,
                     get_noise, get_jpeg, get_restore)

def degradation_pipeline_notf(img):
    """BSRGAN pipeline minus the camera-sensor-noise op (TF-dependent)."""
    h, w, c = img.shape
    for d in get_degrade_seq():
        m = d["mode"]
        if   m == "blur":    img = get_blur(img, d)
        elif m == "down":    img = get_down(img, d)
        elif m == "noise":   img = get_noise(img, d)
        elif m == "jpeg":    img = get_jpeg(np.clip(img,0,255).astype(np.uint8), d).astype(np.float32)
        elif m == "camera":  continue
        elif m == "restore": img = get_restore(img, h, w, d)
    return img
