"""Metadata extraction for FITS, EXIF (JPEG/PNG), and camera RAW files."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from PIL import ExifTags, Image

FILENAME_RE = re.compile(
    r"(?P<date>\d{4}-\d{2}-\d{2})_(?P<time>\d{2}-\d{2}-\d{2})__(?P<temp>-?\d+(?:\.\d+)?)_(?P<exp>\d+(?:\.\d+)?)s_(?P<seq>\d+)"
)

ZERO_COORD_STRINGS = {
    "00 00 00",
    "+00 00 00",
    "-00 00 00",
    "00:00:00",
    "+00:00:00",
    "0",
    "0.0",
    "",
}


@dataclass
class ExtractedMetadata:
    source_format: str
    object_name: Optional[str] = None
    image_type_header: Optional[str] = None
    instrument: Optional[str] = None
    telescope: Optional[str] = None
    exposure_seconds: Optional[float] = None
    sensor_temp_c: Optional[float] = None
    gain: Optional[float] = None
    offset: Optional[float] = None
    x_binning: Optional[int] = None
    y_binning: Optional[int] = None
    pixel_size_um: Optional[float] = None
    focal_length_mm: Optional[float] = None
    bayer_pattern: Optional[str] = None
    filter_name: Optional[str] = None
    naxis: Optional[int] = None
    width: Optional[int] = None
    height: Optional[int] = None
    channels: Optional[int] = None
    bitpix: Optional[int] = None
    bzero: Optional[float] = None
    bscale: Optional[float] = None
    date_obs: Optional[str] = None
    ra_deg: Optional[float] = None
    dec_deg: Optional[float] = None
    stack_count: Optional[int] = None
    has_wcs: bool = False
    iso: Optional[int] = None
    f_number: Optional[float] = None
    orientation: Optional[int] = None
    history: list[str] = field(default_factory=list)
    wcs_keywords: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    raw_headers: dict[str, Any] = field(default_factory=dict)

    @property
    def estimated_pixel_scale_arcsec(self) -> Optional[float]:
        if self.pixel_size_um and self.focal_length_mm and self.focal_length_mm > 0:
            binning = self.x_binning or 1
            return round(206.265 * (self.pixel_size_um * binning) / self.focal_length_mm, 4)
        return None


def _safe_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if f == f else None
    except (TypeError, ValueError):
        return None


def _safe_int(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(round(float(val)))
    except (TypeError, ValueError):
        return None


def _safe_str(val: Any) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def _parse_sexagesimal_ra_dec(ra_str: Optional[str], dec_str: Optional[str]) -> tuple[Optional[float], Optional[float]]:
    if not ra_str or not dec_str:
        return None, None
    if ra_str.strip() in ZERO_COORD_STRINGS and dec_str.strip() in ZERO_COORD_STRINGS:
        return None, None
    try:
        from astropy.coordinates import Angle
        import astropy.units as u

        ra_deg = float(Angle(ra_str, unit=u.hourangle).deg)
        dec_deg = float(Angle(dec_str, unit=u.deg).deg)
        if ra_deg == 0.0 and dec_deg == 0.0:
            return None, None
        return ra_deg, dec_deg
    except Exception:
        return None, None


def extract_fits_metadata(path: Path) -> ExtractedMetadata:
    from astropy.io import fits

    meta = ExtractedMetadata(source_format="fits")
    with fits.open(path, memmap=True, do_not_scale_image_data=True) as hdul:
        hdr = hdul[0].header
        for hdu in hdul:
            if hdu.data is not None and int(hdu.header.get("NAXIS", 0) or 0) >= 2:
                hdr = hdu.header
                break

        tracked_keys = [
            "OBJECT",
            "IMAGETYP",
            "INSTRUME",
            "TELESCOP",
            "EXPTIME",
            "EXPOSURE",
            "CCD-TEMP",
            "GAIN",
            "OFFSET",
            "XBINNING",
            "YBINNING",
            "XPIXSZ",
            "YPIXSZ",
            "FOCALLEN",
            "BAYERPAT",
            "FILTER",
            "NAXIS",
            "NAXIS1",
            "NAXIS2",
            "NAXIS3",
            "BITPIX",
            "BZERO",
            "BSCALE",
            "DATE-OBS",
            "RA",
            "DEC",
            "OBJCTRA",
            "OBJCTDEC",
            "STACKCNT",
        ]
        for key in tracked_keys:
            if key in hdr:
                meta.raw_headers[key] = hdr[key]

        meta.object_name = _safe_str(hdr.get("OBJECT"))
        meta.image_type_header = _safe_str(hdr.get("IMAGETYP"))
        meta.instrument = _safe_str(hdr.get("INSTRUME"))
        meta.telescope = _safe_str(hdr.get("TELESCOP"))
        meta.exposure_seconds = _safe_float(hdr.get("EXPTIME")) or _safe_float(hdr.get("EXPOSURE"))
        meta.sensor_temp_c = _safe_float(hdr.get("CCD-TEMP"))
        meta.gain = _safe_float(hdr.get("GAIN"))
        meta.offset = _safe_float(hdr.get("OFFSET"))
        meta.x_binning = _safe_int(hdr.get("XBINNING")) or 1
        meta.y_binning = _safe_int(hdr.get("YBINNING")) or meta.x_binning
        meta.pixel_size_um = _safe_float(hdr.get("XPIXSZ")) or _safe_float(hdr.get("YPIXSZ"))
        meta.focal_length_mm = _safe_float(hdr.get("FOCALLEN"))
        meta.bayer_pattern = _safe_str(hdr.get("BAYERPAT"))
        meta.filter_name = _safe_str(hdr.get("FILTER"))
        meta.naxis = _safe_int(hdr.get("NAXIS"))
        meta.width = _safe_int(hdr.get("NAXIS1"))
        meta.height = _safe_int(hdr.get("NAXIS2"))
        meta.channels = _safe_int(hdr.get("NAXIS3")) if (meta.naxis or 0) >= 3 else 1
        meta.bitpix = _safe_int(hdr.get("BITPIX"))
        meta.bzero = _safe_float(hdr.get("BZERO"))
        meta.bscale = _safe_float(hdr.get("BSCALE"))
        meta.date_obs = _safe_str(hdr.get("DATE-OBS"))
        meta.stack_count = _safe_int(hdr.get("STACKCNT"))

        if "HISTORY" in hdr:
            meta.history = [str(item).strip() for item in hdr["HISTORY"] if str(item).strip()]

        # Coordinates: prefer numeric RA/DEC, then OBJCTRA/OBJCTDEC if non-zero
        ra_num = _safe_float(hdr.get("RA"))
        dec_num = _safe_float(hdr.get("DEC"))
        obj_ra_str = _safe_str(hdr.get("OBJCTRA"))
        obj_dec_str = _safe_str(hdr.get("OBJCTDEC"))
        obj_ra_deg, obj_dec_deg = _parse_sexagesimal_ra_dec(obj_ra_str, obj_dec_str)

        if obj_ra_str in ZERO_COORD_STRINGS and (ra_num is not None and dec_num is not None):
            meta.warnings.append(
                "OBJCTRA/OBJCTDEC are zero-valued while RA/DEC keywords contain pointing coordinates."
            )

        if ra_num is not None and dec_num is not None and not (ra_num == 0.0 and dec_num == 0.0):
            meta.ra_deg = ra_num
            meta.dec_deg = dec_num
        elif obj_ra_deg is not None and obj_dec_deg is not None:
            meta.ra_deg = obj_ra_deg
            meta.dec_deg = obj_dec_deg

        # Check WCS presence
        wcs_keys = [
            "CTYPE1",
            "CTYPE2",
            "CRVAL1",
            "CRVAL2",
            "CRPIX1",
            "CRPIX2",
            "CDELT1",
            "CDELT2",
            "CD1_1",
            "CD1_2",
            "CD2_1",
            "CD2_2",
            "PC1_1",
        ]
        for k in wcs_keys:
            if k in hdr:
                meta.wcs_keywords[k] = hdr[k]

        meta.has_wcs = all(k in hdr for k in ("CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2"))

        # Filename supplemental hints only when header values are absent
        m = FILENAME_RE.search(path.stem)
        if m:
            if meta.exposure_seconds is None:
                meta.exposure_seconds = _safe_float(m.group("exp"))
            if meta.sensor_temp_c is None:
                meta.sensor_temp_c = _safe_float(m.group("temp"))

    return meta


def extract_rendered_metadata(path: Path, fmt: str) -> ExtractedMetadata:
    meta = ExtractedMetadata(source_format=fmt)
    with Image.open(path) as img:
        meta.width, meta.height = img.size
        meta.channels = len(img.getbands())
        meta.naxis = 2 if meta.channels == 1 else 3

        exif = img.getexif()
        if exif:
            camera_parts: list[str] = []
            for tag_id, value in exif.items():
                tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                # Never extract or expose GPS location data
                if "GPS" in tag_name.upper():
                    continue
                if tag_name == "Make":
                    camera_parts.insert(0, str(value).strip())
                elif tag_name == "Model":
                    camera_parts.append(str(value).strip())
                elif tag_name == "ExposureTime":
                    meta.exposure_seconds = _safe_float(value)
                elif tag_name in ("ISOSpeedRatings", "PhotographicSensitivity"):
                    if isinstance(value, (tuple, list)) and value:
                        meta.iso = _safe_int(value[0])
                    else:
                        meta.iso = _safe_int(value)
                elif tag_name == "FocalLength":
                    meta.focal_length_mm = _safe_float(value)
                elif tag_name == "FNumber":
                    meta.f_number = _safe_float(value)
                elif tag_name == "Orientation":
                    meta.orientation = _safe_int(value)
                elif tag_name in ("DateTimeOriginal", "DateTime") and not meta.date_obs:
                    meta.date_obs = _safe_str(value)

            if camera_parts:
                meta.instrument = " ".join(dict.fromkeys(p for p in camera_parts if p))

    return meta


def extract_raw_metadata(path: Path) -> ExtractedMetadata:
    import rawpy

    meta = ExtractedMetadata(source_format="raw")
    with rawpy.imread(str(path)) as raw:
        meta.width = int(raw.sizes.width)
        meta.height = int(raw.sizes.height)
        meta.channels = 1
        meta.naxis = 2
        desc = getattr(raw, "color_desc", b"")
        if isinstance(desc, bytes):
            desc_str = desc.decode("ascii", errors="ignore")
            if desc_str:
                meta.bayer_pattern = desc_str[:4]
    return meta


def extract_metadata(path: Path, detected_format: str) -> ExtractedMetadata:
    if detected_format == "fits":
        return extract_fits_metadata(path)
    if detected_format in ("jpeg", "png"):
        return extract_rendered_metadata(path, detected_format)
    if detected_format == "raw":
        return extract_raw_metadata(path)
    return ExtractedMetadata(source_format=detected_format)
