"""Static views of environment states."""

from PIL import Image, ImageDraw, ImageFont


def draw_lake(desc: tuple[str, ...], position: int) -> Image.Image:
    """Draw a numbered lake with a coral marker on the current cell."""
    # Draw at double resolution for smooth edges on small tiles.
    size, margin = 240, 24
    width = len(desc[0]) * size + 2 * margin
    height = len(desc) * size + 2 * margin
    image = Image.new("RGB", (width, height), "#103850")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=34)

    for index, tile in enumerate("".join(desc)):
        row, col = divmod(index, len(desc[0]))
        x = margin + col * size + size // 2
        y = margin + row * size + size // 2
        ice = "#dbf6fd" if (row + col) % 2 else "#c5ebf7"
        color = {"S": "#a7e6ea", "G": "#aff1cd", "H": "#82c5da"}.get(tile, ice)
        draw.rounded_rectangle(
            (x - 116, y - 116, x + 116, y + 116), radius=20, fill="#589fb8"
        )
        draw.rounded_rectangle(
            (x - 116, y - 116, x + 116, y + 106), radius=20, fill=color
        )
        draw.text((x - 96, y - 102), str(index), font=font, fill="#16455c")
        if tile == "H":
            draw.ellipse((x - 86, y - 53, x + 86, y + 69), "#e4faff")
            draw.ellipse((x - 82, y - 53, x + 82, y + 59), "#0e4767")
            draw.ellipse((x - 72, y - 34, x + 72, y + 58), "#092c48")
            draw.arc((x - 58, y - 16, x + 58, y + 44), 27, 128, "#439dbc", 5)
        elif tile == "G":
            draw.ellipse((x - 59, y + 39, x + 51, y + 68), "#69cea6")
            draw.line((x - 20, y - 79, x - 20, y + 54), "#17475c", 10)
            draw.polygon(
                [(x - 15, y - 78), (x + 74, y - 46), (x - 15, y - 12)], "#087455"
            )
        elif tile == "S":
            draw.text((x, y + 81), "START", font=font, anchor="mm", fill="#165567")
        else:
            draw.line((x + 18, y + 48, x + 68, y - 2), "white", 9)
            draw.line((x + 53, y + 46, x + 73, y + 26), "white", 6)

        if position == index and tile == "H":
            _draw_splash(draw, x, y)
        elif position == index:
            # Offset the marker so the flag stays visible.
            if tile == "G":
                x, y = x + 61, y + 57
            draw.ellipse((x - 45, y - 43, x + 45, y + 47), "#163950")
            draw.ellipse((x - 44, y - 50, x + 44, y + 38), "#ff5944", "white", 7)
            draw.ellipse((x - 17, y - 23, x + 17, y + 11), "white")

    return image.resize((width // 2, height // 2), Image.Resampling.LANCZOS)


def _draw_splash(draw: ImageDraw.ImageDraw, x: int, y: int) -> None:
    """Show the agent falling through the ice: ripples, a crown of water and drops."""
    water, foam = "#38b4e6", "#d9f6ff"
    # Rings spreading over the dark water.
    draw.ellipse((x - 66, y + 2, x + 66, y + 54), outline="#3d93b8", width=5)
    draw.ellipse((x - 44, y + 14, x + 44, y + 44), outline="#6cc6e6", width=4)
    # Curved jets thrown up and out of the hole, each ending in a drop.
    for sign in (-1, 1):
        for reach, height, width, drop in ((74, -30, 8, 10), (50, -70, 9, 11), (20, -92, 8, 10)):
            start, control = (x + sign * 12, y + 20), (x + sign * reach * 0.35, y + height - 10)
            end = (x + sign * reach, y + height)
            curve = [
                tuple((1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t**2 * p2
                      for p0, p1, p2 in zip(start, control, end, strict=True))
                for t in (i / 12 for i in range(13))
            ]
            draw.line(curve, water, width, joint="curve")
            draw.ellipse((end[0] - drop, end[1] - drop, end[0] + drop, end[1] + drop),
                         water, foam, 3)
    # Crown of water rising from the impact.
    crown = [
        (x - 54, y + 32), (x - 46, y - 10), (x - 32, y + 10), (x - 20, y - 42),
        (x - 6, y + 4), (x + 4, y - 56), (x + 14, y + 4), (x + 28, y - 40),
        (x + 38, y + 10), (x + 50, y - 12), (x + 56, y + 32),
    ]
    draw.polygon(crown, fill=water, outline=foam, width=5)
    draw.ellipse((x - 56, y + 18, x + 58, y + 46), fill="#1f86b5", outline=foam, width=5)
