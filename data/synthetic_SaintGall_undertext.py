from pathlib import Path
from PIL import Image

src = Path(__file__).parent / "synthetic_SaintGall_undertext"
imgs = [Image.open(p).convert("RGB") for p in sorted(src.glob("*.png"))[:16]]

rows, cols = 2, 8
w = max(im.width for im in imgs)
h = max(im.height for im in imgs)

out = Image.new("RGB", (cols * w, rows * h), (255, 255, 255))

for i, im in enumerate(imgs):
    r, c = divmod(i, cols)
    out.paste(im, (c * w, r * h))

out.save(Path(__file__).parent / "synthetic_SaintGall_undertext.png")
