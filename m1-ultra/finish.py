"""Final saturation lift, plus a native 2560x1600 copy. Usage: finish.py <render.png> <output-name>"""
import sys
import numpy as np
from PIL import Image, ImageFilter
src, name = sys.argv[1:3]
a = np.asarray(Image.open(src).convert("RGB")).astype(np.float32)
l = (a @ np.array([.25, .62, .13], np.float32))[..., None]
im = Image.fromarray((l + (a - l) * 1.38 + .5).clip(0, 255).astype(np.uint8))
im.save(f"{name}-4k.png")
im.resize((2560, 1600), Image.LANCZOS).filter(ImageFilter.UnsharpMask(.7, 45, 2)).save(f"{name}-2560x1600.png")
