"""Prepare a file once, locally. Replay the snapshot, never a fresh read of a saved path."""

import base64
import codecs
import io
import math
import mimetypes
import os
import shlex
import stat
import subprocess
from collections.abc import Iterator, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import unquote

from pydantic import BaseModel

from ferrite.errors import FerriteError

if TYPE_CHECKING:
    from PIL import Image

_TEXT = 32 * 1024
_PDF = 5 * 1024 * 1024
_LIMIT = 8
_DROP = 16 * 1024
"""Longer pasted text is not looked at for file names."""


class Attachment(BaseModel, frozen=True, defer_build=True):
    path: Path
    size: int
    modified: int
    mime: str
    detail: str
    text: str = ""
    images: tuple[str, ...] = ()  # JPEG, base64 for both APIs and the saved chat
    pdf: str = ""

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def label(self) -> str:
        if self.size < 1024:
            size = f"{self.size} B"
        elif self.size < 1048576:
            size = f"{self.size / 1024:.1f} KiB"
        else:
            size = f"{self.size / 1048576:.1f} MiB"
        return f"{self.name} · {size} · {self.detail}"

    @property
    def estimate(self) -> int:
        return len(self.text.encode()) + self.picture_estimate + len(self.name) + 80

    @property
    def picture_estimate(self) -> int:
        # In text-equivalent bytes. Base64 length says little about vision tokens.
        return 4500 * len(self.images)

    @property
    def encoded(self) -> int:
        """What it adds to a request at most, besides text."""
        return len(self.pdf) + sum(map(len, self.images))

    def parts(self, *, documents: bool) -> Iterator[tuple[str, str]]:
        """Label the representation so the model knows what it has, and what needs tools."""
        native = documents and self.pdf
        detail = "PDF" if native else self.detail
        label = f"Attached file: {self.path} ({self.mime}, {self.size} bytes; {detail})"
        if self.text and not native:
            label += "\n" + self.text
        yield "text/plain", label
        if native:
            yield "application/pdf", self.pdf
        else:
            for data in self.images:
                yield "image/jpeg", data


def paths(argument: str) -> list[str]:
    try:
        names = shlex.split(argument)
    except ValueError as error:
        raise FerriteError(f"Check the file names: {error}") from error
    if not names:
        raise FerriteError('Use /attach "path to a file" or drop files after /attach.')
    return [_plain(name) for name in names]


def dropped(text: str) -> list[str]:
    """The files in pasted text that is nothing but full paths of files, which is
    how terminals pass on dropped ones. Any other text gives none."""
    # When ferrite draws text, Tern leaves out the folder it was started in, as
    # for a shell. The space tells a dropped name from a pasted one.
    in_tern = os.environ.get("TERM_PROGRAM") == "tern" and text.endswith(" ")
    folder = os.environ.get("PWD") if in_tern else None
    text = text.strip()
    if len(text) > _DROP:
        return []
    # Terminals differ: as it is, one on each line, or escaped as for a shell.
    readings = [[text], [line.strip() for line in text.splitlines() if line.strip()]]
    with suppress(ValueError):
        readings.append(shlex.split(text))
    for reading in readings:
        names: list[str] = []
        for name in reading:
            path = _full_path(_plain(name), folder)
            if path is None:
                break
            names.append(path)
        else:
            if names:
                return names
    return []


def _plain(name: str) -> str:
    return unquote(name[7:]) if name.startswith("file:///") else name


def _full_path(name: str, folder: str | None) -> str | None:
    """`None` if this is not a file, or its folder is unknown."""
    if folder is None and not name.startswith(("/", "~/")):
        return None
    try:
        path = Path(folder or "", Path(name).expanduser())
        return str(path) if path.is_file() else None
    except (OSError, ValueError, RuntimeError):
        # Too long for a name, for one.
        return None


def prepare(names: Sequence[str], previous: tuple[Attachment, ...] = ()) -> tuple[Attachment, ...]:
    """One batch succeeds or fails as a whole. Run off the UI thread."""
    if not names:
        return previous
    from PIL import Image

    files = {file.path: file for file in previous}
    for name in names:
        try:
            path = Path(name).expanduser().absolute()
            info = path.stat()
            if not stat.S_ISREG(info.st_mode):
                raise FerriteError(f"Not a regular file: {name}")
            if any(not (char.isprintable() or char == "\u202f") for char in str(path)):
                raise FerriteError("File names must not contain control characters.")
            if len(files) >= _LIMIT and path not in files:
                raise FerriteError(f"Attach at most {_LIMIT} files per message.")
            files[path] = _read(path, info.st_size, info.st_mtime_ns)
        except (OSError, ValueError, RuntimeError, Image.DecompressionBombError) as error:
            raise FerriteError(f"Cannot attach {name}: {error}") from error
        if sum(file.encoded for file in files.values()) > 16 * 1024 * 1024:
            raise FerriteError("These previews exceed 16 MiB. Send fewer files together.")
    return tuple(files.values())


def _read(path: Path, size: int, modified: int) -> Attachment:
    from PIL import Image, UnidentifiedImageError

    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    with path.open("rb") as file:
        head = file.read(_TEXT)
    text = pdf = ""
    images: tuple[str, ...] = ()
    detail = "path only"
    if head.startswith(b"%PDF-"):
        mime = "application/pdf"
        if size <= _PDF:
            pdf = base64.b64encode(path.read_bytes()).decode("ascii")
        page = _decode(path, "pdftoppm", "-singlefile", "-scale-to", "1280", "-jpeg", "-")
        if page:
            images = (base64.b64encode(page).decode("ascii"),)
        extracted = _decode(path, "pdftotext", "-l", "12", "-", "-")
        text = extracted[:_TEXT].decode(errors="ignore").strip()
        detail = (
            " + ".join(filter(None, ["page 1" if images else "", "excerpt" if text else ""]))
            or detail
        )
        if pdf:
            detail = f"PDF (server: {detail})"
    elif mime.startswith("video/") or mime.startswith("audio/"):
        images, detail = _media(path, audio=mime.startswith("audio/"))
    else:
        try:
            image = Image.open(
                path, formats=("PNG", "JPEG", "GIF", "WEBP", "BMP", "TIFF", "AVIF", "ICO", "PPM")
            )
        except (UnidentifiedImageError, Image.DecompressionBombError):
            if b"\0" not in head:
                try:
                    text = codecs.getincrementaldecoder("utf-8-sig")().decode(
                        head, final=size <= _TEXT
                    )
                except UnicodeDecodeError:
                    pass
                else:
                    detail = "text" if size <= _TEXT else "text excerpt"
        else:
            with image:
                mime = Image.MIME.get(image.format or "", mime)
                detail = f"{image.width}×{image.height}" + (
                    " · first frame" if getattr(image, "is_animated", False) else ""
                )
                images = (_jpeg(image),)
    return Attachment(
        path=path,
        size=size,
        modified=modified,
        mime=mime,
        detail=detail,
        text=text,
        images=images,
        pdf=pdf,
    )


def _jpeg(image: "Image.Image") -> str:
    from PIL import Image, ImageOps

    image.thumbnail((1536, 1536))
    rgb = ImageOps.exif_transpose(image).convert("RGBA")
    flat = Image.new("RGB", rgb.size, "white")
    flat.paste(rgb, mask=rgb.getchannel("A"))
    data = io.BytesIO()
    flat.save(data, "JPEG", quality=90, subsampling=0)
    return base64.b64encode(data.getvalue()).decode("ascii")


def inline_picture(encoded: str, index: int) -> Attachment | None:
    """A tool's inline image. Never open a path or URL supplied by the server."""
    from PIL import Image

    if len(encoded) > 12 * 1024 * 1024:
        return None
    try:
        raw = base64.b64decode(encoded, validate=True)
        with Image.open(io.BytesIO(raw), formats=("PNG", "JPEG", "WEBP")) as image:
            if image.width * image.height > 16_000_000:
                return None
            return Attachment(
                path=Path(f"mcp-{index}.jpg"),
                size=len(raw),
                modified=0,
                mime="image/jpeg",
                detail=f"{image.width}×{image.height}",
                images=(_jpeg(image),),
            )
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return None


def _decode(path: Path, program: str, *args: str) -> bytes:
    """Optional system decoders get one file on stdin, no shell or interactive prompts."""
    try:
        with path.open("rb") as file:
            result = subprocess.run(
                [program, *args],
                stdin=file,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=8,
                check=True,
            )
    except (FileNotFoundError, subprocess.SubprocessError):
        return b""
    return result.stdout


def _media(path: Path, *, audio: bool) -> tuple[tuple[str, ...], str]:
    # A seekable descriptor lets us sample long videos without following playlist URLs.
    source = ("-protocol_whitelist", "fd", "-fd", "0", "-i", "fd:")
    raw = _decode(path, "ffprobe", "-show_entries", "format=duration", "-of", "csv=p=0", *source)
    try:
        duration = float(raw)
    except ValueError:
        duration = 0
    if not math.isfinite(duration) or duration < 0:
        duration = 0
    length = f"{duration:.1f}s · " if duration else ""
    if audio:
        wave = (
            "aformat=channel_layouts=mono,aresample=8000,"
            "showwavespic=s=900x180:colors=0x52becc:scale=sqrt:filter=peak"
        )
        samples = [("-t", "300", *source, "-filter_complex", wave)]
        detail = "waveform only" if duration <= 300 else "waveform of first 5 min"
    else:
        times = [duration * fraction for fraction in (0, 0.5, 0.9)] if duration >= 1 else [0.0]
        samples = [
            ("-ss", str(t), *source, "-vf", "scale=768:768:force_original_aspect_ratio=decrease")
            for t in times
        ]
        detail = "sampled frames only"
    frames: list[str] = []
    for sample in samples:
        frame = _decode(
            path,
            "ffmpeg",
            "-nostdin",
            *sample,
            "-frames:v",
            "1",
            "-c:v",
            "mjpeg",
            "-f",
            "image2pipe",
            "pipe:1",
        )
        if frame:
            frames.append(base64.b64encode(frame).decode("ascii"))
    return tuple(frames), length + (detail if frames else "path only · no FFmpeg preview")
