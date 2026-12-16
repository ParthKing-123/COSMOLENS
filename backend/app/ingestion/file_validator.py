"""Content-based validation for FITS, JPEG/PNG, camera RAW, and ZIP archives."""

from __future__ import annotations

import hashlib
import stat
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

from PIL import Image, ImageOps, UnidentifiedImageError

FITS_SIGNATURE = b"SIMPLE  ="
JPEG_SIGNATURE = b"\xff\xd8\xff"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
TIFF_SIGNATURES = (b"II*\x00", b"MM\x00*")

SUPPORTED_FITS_EXTS = {".fit", ".fits", ".fts"}
SUPPORTED_RENDERED_EXTS = {".jpg", ".jpeg", ".png"}
SUPPORTED_RAW_EXTS = {".dng", ".cr2", ".cr3", ".nef", ".arw", ".raf"}

MAX_IMAGE_PIXELS = 120_000_000
MAX_ZIP_FILES = 500
MAX_ZIP_UNCOMPRESSED_BYTES = 16 * 1024 * 1024 * 1024  # 16 GiB safety cap
MAX_ZIP_COMPRESSION_RATIO = 100.0

DetectedFormat = Literal["fits", "jpeg", "png", "raw", "zip", "unknown"]


@dataclass
class ValidationResult:
    valid: bool
    detected_format: DetectedFormat
    sha256: str
    file_size_bytes: int
    width: Optional[int] = None
    height: Optional[int] = None
    channels: Optional[int] = None
    naxis: Optional[int] = None
    bitpix: Optional[int] = None
    is_color_cfa: bool = False
    is_linear: bool = False
    warnings: list[str] = field(default_factory=list)
    error: Optional[str] = None


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _detect_magic(path: Path) -> bytes:
    with path.open("rb") as f:
        return f.read(32)


def validate_fits_file(path: Path, sha256: str, size_bytes: int) -> ValidationResult:
    from astropy.io import fits

    warnings: list[str] = []
    try:
        with fits.open(path, memmap=True, do_not_scale_image_data=True) as hdul:
            image_hdu = None
            for hdu in hdul:
                if hdu.data is not None and getattr(hdu.header, "get", None):
                    naxis = int(hdu.header.get("NAXIS", 0) or 0)
                    if naxis >= 2:
                        image_hdu = hdu
                        break

            if image_hdu is None:
                return ValidationResult(
                    valid=False,
                    detected_format="fits",
                    sha256=sha256,
                    file_size_bytes=size_bytes,
                    error="No valid 2D or 3D image HDU found in FITS file.",
                )

            hdr = image_hdu.header
            naxis = int(hdr.get("NAXIS", 0))
            naxis1 = int(hdr.get("NAXIS1", 0) or 0)
            naxis2 = int(hdr.get("NAXIS2", 0) or 0)
            naxis3 = int(hdr.get("NAXIS3", 1) or 1) if naxis >= 3 else 1
            bitpix = int(hdr.get("BITPIX", 0) or 0)

            if naxis1 <= 0 or naxis2 <= 0:
                return ValidationResult(
                    valid=False,
                    detected_format="fits",
                    sha256=sha256,
                    file_size_bytes=size_bytes,
                    error=f"Invalid FITS dimensions: {naxis1}x{naxis2}.",
                )

            if naxis1 * naxis2 > MAX_IMAGE_PIXELS:
                return ValidationResult(
                    valid=False,
                    detected_format="fits",
                    sha256=sha256,
                    file_size_bytes=size_bytes,
                    error=f"Image pixel count exceeds limit ({naxis1}x{naxis2}).",
                )

            if naxis > 3 or (naxis == 3 and naxis3 not in (1, 3)):
                return ValidationResult(
                    valid=False,
                    detected_format="fits",
                    sha256=sha256,
                    file_size_bytes=size_bytes,
                    naxis=naxis,
                    width=naxis1,
                    height=naxis2,
                    channels=naxis3,
                    error=(
                        f"Unsupported FITS data cube (NAXIS={naxis}, NAXIS3={naxis3}). "
                        "Only 2D mono/CFA and 3-channel RGB FITS are supported."
                    ),
                )

            # Verify shape consistency against actual HDU data layout
            shape = image_hdu.data.shape
            if naxis == 2 and len(shape) != 2:
                return ValidationResult(
                    valid=False,
                    detected_format="fits",
                    sha256=sha256,
                    file_size_bytes=size_bytes,
                    error=f"FITS header/data shape mismatch: NAXIS=2 vs shape {shape}.",
                )
            if naxis == 3 and len(shape) != 3:
                return ValidationResult(
                    valid=False,
                    detected_format="fits",
                    sha256=sha256,
                    file_size_bytes=size_bytes,
                    error=f"FITS header/data shape mismatch: NAXIS=3 vs shape {shape}.",
                )

            if bitpix not in (8, 16, 32, -32, -64):
                warnings.append(f"Unusual FITS BITPIX={bitpix}.")

            bayer = str(hdr.get("BAYERPAT", "") or "").strip()
            is_cfa = naxis == 2 and bool(bayer)
            channels = 1 if naxis == 2 else naxis3

            return ValidationResult(
                valid=True,
                detected_format="fits",
                sha256=sha256,
                file_size_bytes=size_bytes,
                width=naxis1,
                height=naxis2,
                channels=channels,
                naxis=naxis,
                bitpix=bitpix,
                is_color_cfa=is_cfa,
                is_linear=True,
                warnings=warnings,
            )
    except Exception as exc:
        return ValidationResult(
            valid=False,
            detected_format="fits",
            sha256=sha256,
            file_size_bytes=size_bytes,
            error=f"Corrupt or unreadable FITS file: {exc}",
        )


def validate_rendered_image(
    path: Path, expected_fmt: Literal["jpeg", "png"], sha256: str, size_bytes: int
) -> ValidationResult:
    warnings: list[str] = []
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img2:
            transposed = ImageOps.exif_transpose(img2)
            transposed.load()
            width, height = transposed.size
            mode = transposed.mode
            channels = len(transposed.getbands())
            if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
                return ValidationResult(
                    valid=False,
                    detected_format=expected_fmt,
                    sha256=sha256,
                    file_size_bytes=size_bytes,
                    error=f"Unreasonable image dimensions: {width}x{height}.",
                )
            if "A" in transposed.getbands():
                warnings.append("Image contains an alpha channel; transparency will be handled conservatively.")
            if mode in ("1", "P"):
                warnings.append(f"Image mode '{mode}' has limited dynamic range.")
            actual_fmt: Literal["jpeg", "png"] = (
                "png" if (img2.format or "").upper() == "PNG" else "jpeg"
            )
            return ValidationResult(
                valid=True,
                detected_format=actual_fmt,
                sha256=sha256,
                file_size_bytes=size_bytes,
                width=width,
                height=height,
                channels=channels,
                naxis=2 if channels == 1 else 3,
                is_linear=False,
                warnings=warnings,
            )
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return ValidationResult(
            valid=False,
            detected_format=expected_fmt,
            sha256=sha256,
            file_size_bytes=size_bytes,
            error=f"Corrupt or invalid {expected_fmt.upper()} image: {exc}",
        )


def validate_raw_file(path: Path, sha256: str, size_bytes: int) -> ValidationResult:
    try:
        import rawpy

        with rawpy.imread(str(path)) as raw:
            sizes = raw.sizes
            width = int(sizes.width)
            height = int(sizes.height)
            if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
                return ValidationResult(
                    valid=False,
                    detected_format="raw",
                    sha256=sha256,
                    file_size_bytes=size_bytes,
                    error=f"Invalid RAW sensor dimensions: {width}x{height}.",
                )
            return ValidationResult(
                valid=True,
                detected_format="raw",
                sha256=sha256,
                file_size_bytes=size_bytes,
                width=width,
                height=height,
                channels=1,
                naxis=2,
                is_color_cfa=True,
                is_linear=True,
            )
    except Exception as exc:
        return ValidationResult(
            valid=False,
            detected_format="raw",
            sha256=sha256,
            file_size_bytes=size_bytes,
            error=f"Unsupported or unreadable camera RAW file: {exc}",
        )


def validate_and_extract_zip(
    zip_path: Path,
    dest_dir: Path,
    max_files: int = MAX_ZIP_FILES,
    max_uncompressed_bytes: int = MAX_ZIP_UNCOMPRESSED_BYTES,
) -> list[Path]:
    """Safely validate and extract a ZIP archive, rejecting traversal, symlinks, and bombs."""
    extracted: list[Path] = []
    dest_resolved = dest_dir.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        if len(infos) > max_files:
            raise ValueError(f"ZIP exceeds maximum entry limit ({len(infos)} > {max_files}).")

        total_uncompressed = 0
        for info in infos:
            filename = info.filename.replace("\\", "/")
            if not filename or filename.startswith("/") or ":" in filename.split("/")[0]:
                raise ValueError(f"Unsafe absolute archive path rejected: {info.filename}")

            parts = [p for p in filename.split("/") if p]
            if any(p in ("..", ".") for p in parts):
                raise ValueError(f"Path traversal entry rejected: {info.filename}")

            # Reject Unix symlinks stored in zip external attributes
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ValueError(f"Symbolic link entry rejected: {info.filename}")

            if info.is_dir():
                continue

            total_uncompressed += info.file_size
            if total_uncompressed > max_uncompressed_bytes:
                raise ValueError("ZIP total extracted size exceeds configured safety limit.")

            if info.compress_size > 0:
                ratio = info.file_size / info.compress_size
                if ratio > MAX_ZIP_COMPRESSION_RATIO and info.file_size > 10 * 1024 * 1024:
                    raise ValueError(f"Potential decompression bomb rejected: {info.filename}")

            target_path = (dest_resolved / Path(*parts)).resolve()
            if not target_path.is_relative_to(dest_resolved):
                raise ValueError(f"Resolved archive path escapes destination: {info.filename}")

            target_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target_path.open("wb") as dst:
                bytes_copied = 0
                while True:
                    chunk = src.read(1024 * 1024)
                    if not chunk:
                        break
                    bytes_copied += len(chunk)
                    if bytes_copied > info.file_size + 4096:
                        raise ValueError(f"ZIP entry exceeded declared size: {info.filename}")
                    dst.write(chunk)

            extracted.append(target_path)

    return extracted


def validate_file(path: Path) -> ValidationResult:
    """Validate file content via magic bytes + actual decoder, not extension alone."""
    if not path.exists() or not path.is_file():
        return ValidationResult(
            valid=False,
            detected_format="unknown",
            sha256="",
            file_size_bytes=0,
            error="File does not exist.",
        )

    size_bytes = path.stat().st_size
    if size_bytes == 0:
        return ValidationResult(
            valid=False,
            detected_format="unknown",
            sha256="",
            file_size_bytes=0,
            error="Empty file (0 bytes).",
        )

    sha256 = compute_sha256(path)
    magic = _detect_magic(path)
    ext = path.suffix.lower()

    if magic.startswith(FITS_SIGNATURE):
        return validate_fits_file(path, sha256, size_bytes)
    if magic.startswith(JPEG_SIGNATURE):
        return validate_rendered_image(path, "jpeg", sha256, size_bytes)
    if magic.startswith(PNG_SIGNATURE):
        return validate_rendered_image(path, "png", sha256, size_bytes)
    if magic.startswith(b"PK\x03\x04"):
        return ValidationResult(
            valid=True,
            detected_format="zip",
            sha256=sha256,
            file_size_bytes=size_bytes,
        )

    if ext in SUPPORTED_RAW_EXTS or magic[:4] in TIFF_SIGNATURES or b"CR3" in magic[:16]:
        if ext in SUPPORTED_RAW_EXTS:
            return validate_raw_file(path, sha256, size_bytes)

    if ext in SUPPORTED_FITS_EXTS:
        return ValidationResult(
            valid=False,
            detected_format="fits",
            sha256=sha256,
            file_size_bytes=size_bytes,
            error="File extension suggests FITS, but FITS header signature ('SIMPLE  =') is missing.",
        )

    if ext in SUPPORTED_RENDERED_EXTS:
        fmt: Literal["jpeg", "png"] = "png" if ext == ".png" else "jpeg"
        return ValidationResult(
            valid=False,
            detected_format=fmt,
            sha256=sha256,
            file_size_bytes=size_bytes,
            error=f"File extension suggests {fmt.upper()}, but magic bytes do not match.",
        )

    return ValidationResult(
        valid=False,
        detected_format="unknown",
        sha256=sha256,
        file_size_bytes=size_bytes,
        error="Unsupported or unrecognized file format.",
    )
