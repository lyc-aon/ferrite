"""Prepare a file once, locally. Replay the snapshot, never a fresh read of a saved path."""

import base64
import codecs
import io
import math
import mimetypes
import shlex
import stat
import subprocess
from collections.abc import Iterator, Sequence
from pathlib import Path
from urllib.parse import unquote

from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel

from ferrite.errors import FerriteError

_TEXT = 32 * 1024
_PDF = 5 * 1024 * 1024
_LIMIT = 8


class Attachment(BaseModel, frozen=True):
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
        # In text-equivalent bytes. Base64 length says little about vision tokens.
        return len(self.text.encode()) + 4500 * len(self.images) + len(self.name) + 80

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
    return [unquote(name[7:]) if name.startswith("file:///") else name for name in names]


def prepare(names: Sequence[str], previous: tuple[Attachment, ...] = ()) -> tuple[Attachment, ...]:
    """One batch succeeds or fails as a whole. Run off the UI thread."""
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
        if sum(len(f.pdf) + sum(map(len, f.images)) for f in files.values()) > 16 * 1024 * 1024:
            raise FerriteError("These previews exceed 16 MiB. Send fewer files together.")
    return tuple(files.values())


def _read(path: Path, size: int, modified: int) -> Attachment:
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
                image.thumbnail((1536, 1536))
                rgb = ImageOps.exif_transpose(image).convert("RGBA")
                flat = Image.new("RGB", rgb.size, "white")
                flat.paste(rgb, mask=rgb.getchannel("A"))
                data = io.BytesIO()
                flat.save(data, "JPEG", quality=90, subsampling=0)
                images = (base64.b64encode(data.getvalue()).decode("ascii"),)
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
