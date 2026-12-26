"""Generate docs/cover.png (1600x900) for the Kaggle Media Gallery. No external assets."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
W, H = 1600, 900
img = Image.new("RGB", (W, H), (255, 243, 236))
d = ImageDraw.Draw(img, "RGBA")
ORANGE, DARK, TEAL = (232, 106, 51), (43, 43, 43), (23, 125, 120)

# Paw-print scatter (decorative)
def paw(cx, cy, s, color):
    d.ellipse([cx - 0.55 * s, cy - 0.15 * s, cx + 0.55 * s, cy + 0.75 * s], fill=color)
    for dx, dy in [(-0.85, -0.55), (-0.3, -0.85), (0.3, -0.85), (0.85, -0.55)]:
        d.ellipse([cx + dx * s - 0.22 * s, cy + dy * s - 0.3 * s,
                   cx + dx * s + 0.22 * s, cy + dy * s + 0.3 * s], fill=color)

for cx, cy, s in [(1400, 160, 90), (250, 740, 70), (1480, 700, 55), (120, 180, 45)]:
    paw(cx, cy, s, ORANGE + (70,))

def font(name, size):
    for p in [rf"C:\Windows\Fonts\{name}", f"/usr/share/fonts/truetype/dejavu/{name}"]:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default()

d.text((90, 230), "FurGood Booster", font=font("arialbd.ttf", 110), fill=DARK)
d.text((90, 370), "Better listings. Funded pets.", font=font("arialbd.ttf", 62), fill=ORANGE)
d.text((90, 450), "Faster adoptions.", font=font("arialbd.ttf", 62), fill=TEAL)
d.rectangle([90, 560, 1510, 566], fill=TEAL + (160,))
d.text((90, 600), "ML pawpularity + adoption-speed scoring  ·  sponsor-a-pet  ·  community points with bot filtering",
       font=font("arial.ttf", 34), fill=DARK)
d.text((90, 655), "PetFinder.my AI Fur Good  ·  classical ML  ·  near-zero running cost",
       font=font("arial.ttf", 34), fill=DARK)
paw(1430, 430, 130, TEAL + (200,))

out = ROOT / "docs" / "cover.png"
img.save(out)
print("Wrote", out)
