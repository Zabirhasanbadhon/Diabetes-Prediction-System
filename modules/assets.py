"""Generate the logo and sidebar icons with Pillow (created on first run)."""
from PIL import Image, ImageDraw

from .config import ASSETS_DIR, COLORS, ICONS_DIR

ICON_NAMES = ["dashboard", "predict", "history", "analytics", "reports", "settings"]
SCALE = 4  # draw large, then downsample for smooth edges


def _canvas(size):
    s = size * SCALE
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    return img, ImageDraw.Draw(img), s


def _draw_icon(name, size, color):
    img, d, s = _canvas(size)
    u = s / 24
    w = max(2, int(2 * u))
    if name == "dashboard":
        for x, y in ((3, 3), (13, 3), (3, 13), (13, 13)):
            d.rounded_rectangle([x * u, y * u, (x + 8) * u, (y + 8) * u], int(1.5 * u), fill=color)
    elif name == "predict":  # medical cross
        d.rounded_rectangle([9 * u, 3 * u, 15 * u, 21 * u], int(1.5 * u), fill=color)
        d.rounded_rectangle([3 * u, 9 * u, 21 * u, 15 * u], int(1.5 * u), fill=color)
    elif name == "history":  # clock
        d.ellipse([3 * u, 3 * u, 21 * u, 21 * u], outline=color, width=w)
        d.line([12 * u, 7 * u, 12 * u, 12 * u, 16 * u, 14.5 * u], fill=color, width=w, joint="curve")
    elif name == "analytics":  # bars
        for x, h in ((3, 8), (10, 14), (17, 19)):
            d.rounded_rectangle([x * u, (21 - h) * u, (x + 4) * u, 21 * u], int(u), fill=color)
    elif name == "reports":  # document
        d.rounded_rectangle([5 * u, 3 * u, 19 * u, 21 * u], int(2 * u), outline=color, width=w)
        for y in (9, 13, 17):
            d.line([8 * u, y * u, 16 * u, y * u], fill=color, width=w)
    elif name == "settings":  # gear-like
        d.ellipse([6 * u, 6 * u, 18 * u, 18 * u], outline=color, width=int(3 * u))
        for x0, y0, x1, y1 in ((10.5, 2, 13.5, 6), (10.5, 18, 13.5, 22),
                               (2, 10.5, 6, 13.5), (18, 10.5, 22, 13.5)):
            d.rectangle([x0 * u, y0 * u, x1 * u, y1 * u], fill=color)
    return img.resize((size, size), Image.LANCZOS)


def _draw_logo(size=256):
    img, d, s = _canvas(size)
    d.ellipse([0, 0, s - 1, s - 1], fill=COLORS["primary"])
    u = s / 24
    d.rounded_rectangle([10 * u, 4.5 * u, 14 * u, 19.5 * u], int(u), fill="white")
    d.rounded_rectangle([4.5 * u, 10 * u, 19.5 * u, 14 * u], int(u), fill="white")
    return img.resize((size, size), Image.LANCZOS)


def ensure_assets():
    """Create assets/logo.png and assets/icons/*.png if missing."""
    ICONS_DIR.mkdir(parents=True, exist_ok=True)
    logo = ASSETS_DIR / "logo.png"
    if not logo.exists():
        _draw_logo().save(logo)
    for name in ICON_NAMES:
        for suffix, color in (("", "#9CA3AF"), ("_active", "#FFFFFF")):
            path = ICONS_DIR / f"{name}{suffix}.png"
            if not path.exists():
                _draw_icon(name, 24, color).save(path)
    return logo
