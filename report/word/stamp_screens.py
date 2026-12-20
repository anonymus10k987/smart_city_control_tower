"""Add the member stamp under the group's own editor screenshots (report/word/screens/*.png)
and save them as results/figures/code_<name>.png for the report."""
import os

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(os.path.dirname(os.path.dirname(HERE)), "results", "figures")
STAMP = "Amna Siddiqui (503743) | Faiza Ilyas (506156) | M. Abdullah (505231)"
FONTS = ["/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"]

for f in sorted(os.listdir(os.path.join(HERE, "screens"))):
    if not f.endswith(".png"):
        continue
    im = Image.open(os.path.join(HERE, "screens", f)).convert("RGB")
    w, h = im.size
    size = max(14, w // 60)
    font = next((ImageFont.truetype(p, size) for p in FONTS if os.path.exists(p)), ImageFont.load_default())
    strip = int(size * 2.0)
    out = Image.new("RGB", (w, h + strip), "white")
    out.paste(im, (0, 0))
    d = ImageDraw.Draw(out)
    tw = d.textlength(STAMP, font=font)
    d.text(((w - tw) / 2, h + (strip - size) / 2 - 2), STAMP, fill=(0x1F, 0x4E, 0x9C), font=font)
    out.save(os.path.join(FIG, "code_" + f))
    print("code_" + f, out.size)
