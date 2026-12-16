"""Astrometry.net plate-solving adapter (existing WCS validation + Nova REST API)."""

from __future__ import annotations

import io
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import httpx
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from app.config import Settings, get_settings
from app.ingestion.metadata_extractor import ExtractedMetadata


@dataclass
class PlateSolveResult:
    solved: bool
    source: str  # existing_wcs | nova_astrometry | skipped | failed
    ra_deg: Optional[float] = None
    dec_deg: Optional[float] = None
    pixel_scale_arcsec: Optional[float] = None
    field_radius_deg: Optional[float] = None
    orientation_deg: Optional[float] = None
    wcs_header: Optional[dict] = None
    confidence: float = 0.0
    warnings: list[str] = field(default_factory=list)
    error: Optional[str] = None


class AstrometryAdapter:
    """Validates existing FITS WCS or runs consented online plate solving via Nova Astrometry.net."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    def validate_existing_wcs(
        self, fits_path: Path, width: int, height: int
    ) -> Optional[PlateSolveResult]:
        try:
            with fits.open(fits_path, memmap=True, do_not_scale_image_data=True) as hdul:
                hdr = hdul[0].header
                if not all(k in hdr for k in ("CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2")):
                    return None
                wcs = WCS(hdr, naxis=2)
                if not wcs.has_celestial:
                    return None
                center = wcs.pixel_to_world(width / 2.0, height / 2.0)
                corner = wcs.pixel_to_world(0.0, 0.0)
                ra = float(center.ra.deg)
                dec = float(center.dec.deg)
                if not (0.0 <= ra <= 360.0 and -90.0 <= dec <= 90.0):
                    return None
                radius_deg = float(center.separation(corner).deg)
                scales = [abs(float(q.to_value("arcsec"))) for q in wcs.proj_plane_pixel_scales()]
                pix_scale = float(np.mean(scales))
                if pix_scale <= 0.01 or pix_scale > 3600.0:
                    return None
                wcs_cards = {k: hdr[k] for k in hdr.keys() if k and k != "HISTORY" and k != "COMMENT"}
                return PlateSolveResult(
                    solved=True,
                    source="existing_wcs",
                    ra_deg=round(ra, 6),
                    dec_deg=round(dec, 6),
                    pixel_scale_arcsec=round(pix_scale, 4),
                    field_radius_deg=round(max(0.05, radius_deg), 4),
                    wcs_header=wcs_cards,
                    confidence=0.95,
                )
        except Exception:
            return None

    def _build_source_list_fits(self, image: np.ndarray) -> Optional[bytes]:
        """Extract bright stellar centroids as a compact FITS binary table (avoids uploading raw pixels)."""
        from astropy.stats import sigma_clipped_stats
        from photutils.detection import DAOStarFinder

        arr = np.asarray(image, dtype=np.float32)
        if arr.ndim == 3:
            lum = 0.2126 * arr[0] + 0.7152 * arr[1] + 0.0722 * arr[2]
        else:
            lum = arr

        _, med, std = sigma_clipped_stats(lum[::2, ::2], sigma=3.0)
        daofind = DAOStarFinder(fwhm=3.0, threshold=max(1e-5, 6.0 * std))
        sources = daofind(lum - med)
        if sources is None or len(sources) < 8:
            return None

        sources.sort("flux")
        sources.reverse()
        top = sources[:200]
        x_col = "x_centroid" if "x_centroid" in top.colnames else "xcentroid"
        y_col = "y_centroid" if "y_centroid" in top.colnames else "ycentroid"
        col_x = fits.Column(name="X", format="D", array=np.asarray(top[x_col], dtype=np.float64) + 1.0)
        col_y = fits.Column(name="Y", format="D", array=np.asarray(top[y_col], dtype=np.float64) + 1.0)
        col_f = fits.Column(name="FLUX", format="D", array=np.asarray(top["flux"], dtype=np.float64))
        hdu = fits.BinTableHDU.from_columns([col_x, col_y, col_f])
        buf = io.BytesIO()
        fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(buf)
        return buf.getvalue()

    def solve(
        self,
        *,
        fits_path: Optional[Path] = None,
        image_array: Optional[np.ndarray] = None,
        meta: Optional[ExtractedMetadata] = None,
        width: int = 0,
        height: int = 0,
        user_consent: bool = False,
        enable_online: bool = True,
    ) -> PlateSolveResult:
        if fits_path and width > 0 and height > 0:
            existing = self.validate_existing_wcs(fits_path, width, height)
            if existing is not None:
                return existing

        if not enable_online:
            return PlateSolveResult(
                solved=False,
                source="skipped",
                warnings=["Online plate solving disabled for this job."],
            )

        if not user_consent:
            return PlateSolveResult(
                solved=False,
                source="skipped",
                warnings=["Online plate solving skipped because user external-upload consent was not granted."],
            )

        if not self.settings.astrometry_configured():
            return PlateSolveResult(
                solved=False,
                source="skipped",
                warnings=["ASTROMETRY_API_KEY is not configured on the backend; continuing without online plate solving."],
            )

        source_table_bytes = self._build_source_list_fits(image_array) if image_array is not None else None
        if source_table_bytes is None and fits_path is None:
            return PlateSolveResult(
                solved=False,
                source="failed",
                error="Insufficient stars detected and no image file available for Astrometry.net submission.",
            )

        base_url = self.settings.astrometry_base_url.rstrip("/")
        timeout = self.settings.astrometry_timeout_seconds

        try:
            with httpx.Client(timeout=30.0, verify=True) as client:
                # Step 1: Authenticate
                login_resp = client.post(
                    f"{base_url}/api/login",
                    data={"request-json": json.dumps({"apikey": self.settings.astrometry_api_key})},
                )
                login_resp.raise_for_status()
                login_data = login_resp.json()
                if login_data.get("status") != "success" or not login_data.get("session"):
                    return PlateSolveResult(
                        solved=False,
                        source="failed",
                        error=f"Astrometry.net authentication failed: {login_data}",
                    )
                session_key = login_data["session"]

                # Step 2: Build upload options with dynamic hints when available
                opts: dict = {
                    "session": session_key,
                    "publicly_visible": "n",
                    "allow_commercial_use": "n",
                    "allow_modifications": "n",
                }
                if meta is not None:
                    pix_scale = meta.estimated_pixel_scale_arcsec
                    if pix_scale is not None:
                        opts.update(
                            {
                                "scale_units": "arcsecperpix",
                                "scale_type": "ev",
                                "scale_est": pix_scale,
                                "scale_err": 25,
                            }
                        )
                    if meta.ra_deg is not None and meta.dec_deg is not None:
                        opts.update(
                            {
                                "center_ra": meta.ra_deg,
                                "center_dec": meta.dec_deg,
                                "radius": 3.0,
                            }
                        )

                if source_table_bytes is not None and width > 0 and height > 0:
                    opts["x"] = 0
                    opts["image_width"] = width
                    opts["image_height"] = height
                    upload_file = ("sources.xyls", source_table_bytes, "application/fits")
                else:
                    assert fits_path is not None
                    upload_file = (fits_path.name, fits_path.read_bytes(), "application/octet-stream")

                up_resp = client.post(
                    f"{base_url}/api/upload",
                    data={"request-json": json.dumps(opts)},
                    files={"file": upload_file},
                )
                up_resp.raise_for_status()
                up_data = up_resp.json()
                subid = up_data.get("subid")
                if not subid:
                    return PlateSolveResult(
                        solved=False,
                        source="failed",
                        error=f"Astrometry.net upload returned no subid: {up_data}",
                    )

                # Step 3 & 4: Bounded polling for job_id & completion
                deadline = time.monotonic() + timeout
                job_id = None
                while time.monotonic() < deadline:
                    sub_resp = client.get(f"{base_url}/api/submissions/{subid}")
                    sub_resp.raise_for_status()
                    jobs = sub_resp.json().get("jobs") or []
                    valid_jobs = [j for j in jobs if j is not None]
                    if valid_jobs:
                        job_id = valid_jobs[0]
                        break
                    time.sleep(3.0)

                if not job_id:
                    return PlateSolveResult(
                        solved=False,
                        source="failed",
                        error=f"Timed out waiting for Astrometry.net submission {subid}.",
                    )

                job_status = None
                while time.monotonic() < deadline:
                    j_resp = client.get(f"{base_url}/api/jobs/{job_id}")
                    j_resp.raise_for_status()
                    job_status = j_resp.json().get("status")
                    if job_status in ("success", "failure"):
                        break
                    time.sleep(3.0)

                if job_status != "success":
                    return PlateSolveResult(
                        solved=False,
                        source="failed",
                        error=f"Astrometry.net job {job_id} finished with status '{job_status}'.",
                    )

                # Step 5: Calibration metadata
                cal_resp = client.get(f"{base_url}/api/jobs/{job_id}/calibration/")
                cal_resp.raise_for_status()
                cal = cal_resp.json()

                # Step 6: WCS file
                wcs_resp = client.get(f"{base_url}/wcs_file/{job_id}")
                wcs_resp.raise_for_status()
                wcs_header_dict: dict = {}
                with fits.open(io.BytesIO(wcs_resp.content)) as whdul:
                    whdr = whdul[0].header
                    wcs_header_dict = {
                        k: whdr[k] for k in whdr.keys() if k and k not in ("HISTORY", "COMMENT")
                    }

                return PlateSolveResult(
                    solved=True,
                    source="nova_astrometry",
                    ra_deg=cal.get("ra"),
                    dec_deg=cal.get("dec"),
                    pixel_scale_arcsec=cal.get("pixscale"),
                    field_radius_deg=cal.get("radius"),
                    orientation_deg=cal.get("orientation"),
                    wcs_header=wcs_header_dict,
                    confidence=0.98,
                )
        except Exception as exc:
            return PlateSolveResult(
                solved=False,
                source="failed",
                error=f"Astrometry.net request error: {exc}",
            )
