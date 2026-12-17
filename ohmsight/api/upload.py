"""Reading an uploaded photo: in memory, within limits, checked before decoding.

The service reads the request body itself, not through FastAPI's
``UploadFile``: Starlette writes an upload larger than 1 MiB to a temporary
file on disk (``MultiPartParser.spool_max_size``), and photos must never be
written to disk. Here the body streams into memory and is refused as soon as
it passes the limit, before the rest of it arrives. python-multipart's
parser, the one Starlette uses, splits the form.

The checks, in order, and the answer when one fails:

1. The request is ``multipart/form-data`` with a boundary: else 415.
2. The body is at most the limit plus ``FORM_OVERHEAD``, by its
   Content-Length if it has one and while it streams: else 413.
3. The form is complete, with one ``image`` field that is not empty and at
   most the limit: else 400 (413 if it is too large).
4. The image's declared type is JPEG, PNG or WebP: else 415.
5. Its first bytes (magic bytes) are those of a JPEG, PNG or WebP file: else
   415. These bytes, not the declared type, choose the decoder, and Pillow
   tries no other. A JPEG sent as ``image/png`` is read as a JPEG.
6. Its width x height, read from the header before any pixel is decoded, is
   at most the pixel limit: else 413. A small file can claim billions of
   pixels.
7. It decodes completely: else 400. It is then turned upright as its EXIF
   orientation says, so coordinates refer to the photo as a viewer shows it.

Codes: ``too_large`` for 413, ``invalid_image`` for the others.
"""

import io
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final

from PIL import Image, ImageOps
from python_multipart.exceptions import FormParserError
from python_multipart.multipart import MultipartParser, parse_options_header
from starlette.requests import Request

from ohmsight.api.errors import ApiError, ErrorCode
from ohmsight.api.settings import MEBIBYTE, MEGAPIXEL

if TYPE_CHECKING:  # python-multipart defines it for type checkers only
    from python_multipart.multipart import MultipartCallbacks

FIELD: Final = "image"
"""The form field the photo is sent in."""
FORM_OVERHEAD: Final = 64 * 1024
"""Bytes of the body allowed beyond the photo: boundaries, part headers and
any small extra fields."""


@dataclass(frozen=True)
class ImageKind:
    """An accepted image format.

    Attributes:
        media_type: Its MIME type.
        pillow_format: Pillow's name for its decoder.
        name: Its name in messages.
    """

    media_type: str
    pillow_format: str
    name: str


JPEG: Final = ImageKind("image/jpeg", "JPEG", "JPEG")
PNG: Final = ImageKind("image/png", "PNG", "PNG")
WEBP: Final = ImageKind("image/webp", "WEBP", "WebP")
KINDS: Final = (JPEG, PNG, WEBP)
MEDIA_TYPES: Final = ", ".join(kind.media_type for kind in KINDS)


def sniff(head: bytes) -> ImageKind | None:
    """Return the format whose magic bytes ``head`` starts with, if any.

    Args:
        head: The file's first bytes; 12 are enough.
    """
    if head.startswith(b"\xff\xd8\xff"):
        return JPEG
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return PNG
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return WEBP
    return None


def megabytes(size: int) -> str:
    """Return a size in bytes as MB of 1024 x 1024 bytes, for messages."""
    return f"{size / MEBIBYTE:.3g} MB"


def too_large(max_bytes: int) -> ApiError:
    """The error for a photo larger than ``max_bytes``."""
    return ApiError(
        413,
        ErrorCode.TOO_LARGE,
        f"the photo is larger than {megabytes(max_bytes)}: send a smaller one",
    )


def too_many_pixels(size: tuple[int, int] | None, max_pixels: int) -> ApiError:
    """The error for a photo with more than ``max_pixels`` pixels.

    Args:
        size: Its width and height, if known.
        max_pixels: The limit.
    """
    limit = f"the limit is {max_pixels / MEGAPIXEL:g} megapixels"
    if size is None:
        return ApiError(
            413, ErrorCode.TOO_LARGE, f"the photo claims far too many pixels; {limit}"
        )
    width, height = size
    return ApiError(
        413,
        ErrorCode.TOO_LARGE,
        f"the photo is {width} x {height} pixels; {limit}: send a smaller one",
    )


def wrong_type(declared: str) -> ApiError:
    """The error for a photo sent with a type other than JPEG, PNG or WebP."""
    # The type comes from the client: repr() keeps it on one line in the logs.
    shown = repr(declared[:60]) if declared else "no type"
    return ApiError(
        415,
        ErrorCode.INVALID_IMAGE,
        f"the photo is sent as {shown}: send a JPEG, PNG or WebP image ({MEDIA_TYPES})",
    )


def no_field() -> ApiError:
    """The error for a form without the image field."""
    return ApiError(
        400,
        ErrorCode.INVALID_IMAGE,
        f"the form has no {FIELD} field: send the photo in a field named {FIELD}",
    )


def damaged(kind: ImageKind) -> ApiError:
    """The error for a file that starts like ``kind`` but does not decode."""
    return ApiError(
        400,
        ErrorCode.INVALID_IMAGE,
        f"the file cannot be read as a {kind.name} image: it is damaged or cut short",
    )


@dataclass(eq=False)
class Upload:
    """The photo as sent, held in memory only.

    Attributes:
        data: The file's bytes.
        size: Its length in bytes.
        content_type: Its declared MIME type, lowercase, without parameters.
    """

    data: io.BytesIO
    size: int
    content_type: str


@dataclass(eq=False)
class _Form:
    """Collects the ``image`` field while python-multipart parses the form."""

    max_bytes: int
    headers: dict[bytes, bytes] = field(default_factory=dict)
    header_name: bytearray = field(default_factory=bytearray)
    header_value: bytearray = field(default_factory=bytearray)
    current: io.BytesIO | None = None  # the image while its part is read
    image: io.BytesIO | None = None
    content_type: str = ""
    ended: bool = False

    def callbacks(self) -> "MultipartCallbacks":
        return {
            "on_part_begin": self.on_part_begin,
            "on_header_field": self.on_header_field,
            "on_header_value": self.on_header_value,
            "on_header_end": self.on_header_end,
            "on_headers_finished": self.on_headers_finished,
            "on_part_data": self.on_part_data,
            "on_part_end": self.on_part_end,
            "on_end": self.on_end,
        }

    def on_part_begin(self) -> None:
        self.headers = {}

    def on_header_field(self, data: bytes, start: int, end: int) -> None:
        self.header_name += data[start:end]

    def on_header_value(self, data: bytes, start: int, end: int) -> None:
        self.header_value += data[start:end]

    def on_header_end(self) -> None:
        self.headers[bytes(self.header_name).lower()] = bytes(self.header_value)
        self.header_name.clear()
        self.header_value.clear()

    def on_headers_finished(self) -> None:
        _, options = parse_options_header(self.headers.get(b"content-disposition"))
        if options.get(b"name") != FIELD.encode():
            return  # another field: its data is skipped
        if self.image is not None:
            raise ApiError(
                400,
                ErrorCode.INVALID_IMAGE,
                f"the form has more than one {FIELD} field: send one photo",
            )
        media_type, _ = parse_options_header(self.headers.get(b"content-type"))
        self.content_type = media_type.decode("latin-1").lower()
        self.current = io.BytesIO()

    def on_part_data(self, data: bytes, start: int, end: int) -> None:
        if self.current is None:
            return
        if self.current.tell() + (end - start) > self.max_bytes:
            raise too_large(self.max_bytes)
        self.current.write(data[start:end])

    def on_part_end(self) -> None:
        if self.current is not None:
            self.image, self.current = self.current, None

    def on_end(self) -> None:
        self.ended = True

    def upload(self) -> Upload:
        """The image field, once the whole form is parsed.

        Raises:
            ApiError: If the form ended early, or has no image or an empty one.
        """
        if not self.ended:
            raise ApiError(
                400, ErrorCode.INVALID_IMAGE, "the form ends early: the upload was cut"
            )
        if self.image is None:
            raise no_field()
        size = self.image.tell()
        if size == 0:
            raise ApiError(400, ErrorCode.INVALID_IMAGE, "the photo is empty")
        return Upload(self.image, size, self.content_type)


async def read_upload(request: Request, max_bytes: int) -> Upload:
    """Read the photo of a ``multipart/form-data`` request into memory.

    Args:
        request: The request; its body is streamed and parsed here.
        max_bytes: The largest photo accepted.

    Returns:
        The ``image`` field: its bytes and declared type.

    Raises:
        ApiError: If the request is not a form (415), is larger than allowed
            (413), or is not a complete form with one image (400).
    """
    media_type, options = parse_options_header(request.headers.get("content-type"))
    boundary = options.get(b"boundary")
    if media_type.lower() != b"multipart/form-data" or not boundary:
        raise ApiError(
            415,
            ErrorCode.INVALID_IMAGE,
            f"send the photo as multipart/form-data, in a field named {FIELD}",
        )
    limit = max_bytes + FORM_OVERHEAD
    declared = request.headers.get("content-length", "")
    if declared.isdecimal() and int(declared) > limit:
        raise too_large(max_bytes)  # refused before the body is read
    form = _Form(max_bytes)
    parser = MultipartParser(boundary, form.callbacks())
    received = 0
    try:
        async for chunk in request.stream():
            received += len(chunk)
            if received > limit:
                raise too_large(max_bytes)
            parser.write(chunk)
        parser.finalize()
    except FormParserError as error:
        raise ApiError(
            400,
            ErrorCode.INVALID_IMAGE,
            "the form cannot be read: it is not valid multipart/form-data",
        ) from error
    return form.upload()


def check_type(upload: Upload) -> ImageKind:
    """Check the photo's declared type and its magic bytes.

    Returns:
        The format its magic bytes show, which decides how it is decoded.

    Raises:
        ApiError: 415 if the declared type is not JPEG, PNG or WebP, or the
            file does not start like one of them.
    """
    if upload.content_type not in {kind.media_type for kind in KINDS}:
        raise wrong_type(upload.content_type)
    with upload.data.getbuffer() as view:
        head = bytes(view[:12])
    kind = sniff(head)
    if kind is None:
        raise ApiError(
            415,
            ErrorCode.INVALID_IMAGE,
            "the file is not a JPEG, PNG or WebP image: it does not start like one",
        )
    return kind


def open_image(upload: Upload, kind: ImageKind, max_pixels: int) -> Image.Image:
    """Decode the photo, turned upright as its EXIF orientation says.

    Pillow reads only the header until the pixel count is checked, and only
    the decoder of ``kind``.

    Args:
        upload: The photo.
        kind: Its format, from ``check_type``.
        max_pixels: The most pixels accepted.

    Returns:
        The decoded, upright image. Close it when done.

    Raises:
        ApiError: 413 if it has more than ``max_pixels`` pixels; 400 if it
            does not decode.
    """
    upload.data.seek(0)
    try:
        image = Image.open(upload.data, formats=[kind.pillow_format])
    except Image.DecompressionBombError as error:
        raise too_many_pixels(None, max_pixels) from error
    except Exception as error:  # untrusted bytes: Pillow raises many kinds of error
        raise damaged(kind) from error
    size = image.size
    if size[0] * size[1] > max_pixels:
        image.close()
        raise too_many_pixels(size, max_pixels)
    try:
        image.load()
        ImageOps.exif_transpose(image, in_place=True)
    except Exception as error:  # a damaged or cut file, or damaged EXIF data
        image.close()
        raise damaged(kind) from error
    return image
