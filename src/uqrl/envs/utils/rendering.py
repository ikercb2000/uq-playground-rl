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

        if position == index:
            # Offset the marker so the goal and hole remain visible.
            if tile in "HG":
                x, y = x + 61, y + 57
            draw.ellipse((x - 45, y - 43, x + 45, y + 47), "#163950")
            draw.ellipse((x - 44, y - 50, x + 44, y + 38), "#ff5944", "white", 7)
            draw.ellipse((x - 17, y - 23, x + 17, y + 11), "white")

    return image.resize((width // 2, height // 2), Image.Resampling.LANCZOS)
