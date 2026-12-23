"""Tile page images into one grid for quick viewing: python tools/montage.py <folder> <from> <to> <out.png> [columns]"""
import sys
from pathlib import Path

from PIL import Image

d, a, b, out = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
cols = int(sys.argv[5]) if len(sys.argv) > 5 else 3
im = [Image.open(p) for p in sorted(d.glob("p*.png"))[a - 1:b]]
w, h = im[0].size
g = Image.new("RGB", (cols * (w + 8), -(-len(im) // cols) * (h + 8)), "gray")
for i, x in enumerate(im):
    g.paste(x, (i % cols * (w + 8), i // cols * (h + 8)))
g.save(out)
