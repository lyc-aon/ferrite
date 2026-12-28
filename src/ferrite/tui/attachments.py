"""Inline previews using two pixels per cell, including in scrollback and over SSH."""

import base64
import io
from functools import lru_cache
from typing import cast

from PIL import Image
from rich.color import Color
from rich.style import Style
from rich.text import Text
from textual.widgets import Static

from ferrite.app import App
from ferrite.attachments import Attachment


@lru_cache(64)
def preview(file: Attachment, *, small: bool = False) -> Text:
    pictures = file.images[:1] if small else file.images
    if not pictures:
        lines = file.text.expandtabs(4).splitlines()[: 1 if small else 4]
        return Text(
            "\n".join("".join(c for c in line[:72] if c.isprintable()) for line in lines),
            style="dim",
        )
    images: list[Image.Image] = []
    for data in pictures:
        with Image.open(io.BytesIO(base64.b64decode(data))) as source:
            source.thumbnail((26, 6) if small else (54 // len(pictures), 24))
            images.append(source.convert("RGB"))
    out = Text(no_wrap=True, overflow="crop")
    for row in range(0, max(p.height for p in images), 2):
        if row:
            out.append("\n")
        for i, image in enumerate(images):
            if i:
                out.append(" ")
            if row >= image.height:
                out.append(" " * image.width)
                continue
            for x in range(image.width):
                top = cast(tuple[int, int, int], image.getpixel((x, row)))
                bottom = cast(
                    tuple[int, int, int], image.getpixel((x, min(row + 1, image.height - 1)))
                )
                out.append("▀", Style(color=Color.from_rgb(*top), bgcolor=Color.from_rgb(*bottom)))
    return out


class Tile(Static):
    """A draft attachment. Click to remove it without changing the editor."""

    def __init__(self, core: App, file: Attachment, number: int) -> None:
        self._core = core
        self._file = file
        title = Text(f"{number} × {file.name}", style="bold")
        title.truncate(32, overflow="ellipsis")
        content = preview(file, small=True)
        if not file.images:
            content.truncate(32, overflow="ellipsis")
        super().__init__(Text.assemble(title, "\n", content))
        self.tooltip = f"{file.label} · Click to remove"

    def on_click(self) -> None:
        self._core.detach(self._file)
