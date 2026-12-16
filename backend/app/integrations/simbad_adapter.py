"""SIMBAD celestial object identification adapter via Astroquery with caching and ranking."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from app.config import Settings, get_settings


@dataclass
class ObjectCandidate:
    main_id: str
    object_type: str
    ra_deg: Optional[float]
    dec_deg: Optional[float]
    separation_arcmin: Optional[float]
    major_axis_arcmin: Optional[float]
    score: float
    aliases: list[str] = field(default_factory=list)


@dataclass
class SimbadIdentificationResult:
    identified: bool
    primary_target: Optional[str] = None
    primary_type: Optional[str] = None
    candidates: list[ObjectCandidate] = field(default_factory=list)
    cached: bool = False
    warnings: list[str] = field(default_factory=list)
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "identified": self.identified,
            "primary_target": self.primary_target,
            "primary_type": self.primary_type,
            "candidates": [asdict(c) for c in self.candidates],
            "cached": self.cached,
            "warnings": self.warnings,
            "error": self.error,
        }


DEEP_SKY_OTYPE_PRIORITY: dict[str, float] = {
    "g": 3.0,
    "galaxy": 3.0,
    "hii": 3.0,
    "pn": 3.0,
    "snr": 3.0,
    "neb": 2.8,
    "rfl": 2.7,
    "glc": 2.9,
    "opc": 2.6,
    "cl*": 2.3,
    "ism": 2.0,
    "agn": 2.6,
    "syg": 2.6,
}


def normalize_target_name(name: Optional[str]) -> str:
    if not name:
        return ""
    return re.sub(r"[\s_\-]+", "", name).lower()


class SimbadAdapter:
    """Queries SIMBAD via Astroquery cone search around solved WCS coordinates."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.cache_path = self.settings.reports_dir / "simbad_cache.json"

    def _load_cache(self) -> dict:
        if self.cache_path.exists():
            try:
                return json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _save_cache(self, cache: dict) -> None:
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
        except Exception:
            pass

    def identify_field(
        self,
        ra_deg: float,
        dec_deg: float,
        field_radius_deg: float,
        *,
        target_hint: Optional[str] = None,
        max_candidates: int = 8,
    ) -> SimbadIdentificationResult:
        radius = max(0.05, min(5.0, float(field_radius_deg)))
        cache_key = f"{round(ra_deg, 2)}_{round(dec_deg, 2)}_{round(radius, 2)}_{normalize_target_name(target_hint)}"
        cache = self._load_cache()
        if cache_key in cache:
            entry = cache[cache_key]
            cands = [ObjectCandidate(**c) for c in entry.get("candidates", [])]
            return SimbadIdentificationResult(
                identified=entry.get("identified", False),
                primary_target=entry.get("primary_target"),
                primary_type=entry.get("primary_type"),
                candidates=cands,
                cached=True,
                warnings=entry.get("warnings", []),
            )

        try:
            import astropy.units as u
            from astropy.coordinates import SkyCoord
            from astroquery.simbad import Simbad

            client = Simbad()
            client.TIMEOUT = 20
            client.add_votable_fields("otype", "galdim_majaxis", "ids")

            coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
            table = client.query_region(coord, radius=radius * u.deg)
            if table is None or len(table) == 0:
                return SimbadIdentificationResult(
                    identified=False,
                    warnings=["SIMBAD returned no catalogued objects in the solved field."],
                )

            cols = {c.lower(): c for c in table.colnames}
            id_col = cols.get("main_id")
            otype_col = cols.get("otype")
            ra_col = cols.get("ra")
            dec_col = cols.get("dec")
            maj_col = cols.get("galdim_majaxis")
            ids_col = cols.get("ids")

            hint_norm = normalize_target_name(target_hint)
            candidates: list[ObjectCandidate] = []

            for row in table[:150]:
                main_id = str(row[id_col]).strip() if id_col else ""
                if not main_id:
                    continue
                otype = str(row[otype_col]).strip() if otype_col else "Unknown"
                obj_ra = None
                obj_dec = None
                sep_arcmin = None
                if ra_col and dec_col:
                    try:
                        raw_ra = row[ra_col]
                        raw_dec = row[dec_col]
                        if isinstance(raw_ra, (int, float)):
                            obj_coord = SkyCoord(ra=float(raw_ra) * u.deg, dec=float(raw_dec) * u.deg, frame="icrs")
                        else:
                            obj_coord = SkyCoord(str(raw_ra), str(raw_dec), unit=(u.hourangle, u.deg), frame="icrs")
                        obj_ra = round(float(obj_coord.ra.deg), 5)
                        obj_dec = round(float(obj_coord.dec.deg), 5)
                        sep_arcmin = round(float(coord.separation(obj_coord).arcmin), 2)
                    except Exception:
                        pass

                maj_arcmin = None
                if maj_col and row[maj_col] is not None:
                    try:
                        val = float(row[maj_col])
                        if val == val and val > 0:
                            maj_arcmin = round(val, 2)
                    except Exception:
                        pass

                aliases: list[str] = []
                if ids_col and row[ids_col] is not None:
                    aliases = [a.strip() for a in str(row[ids_col]).split("|") if a.strip()][:12]

                # Score combines object category priority, closeness to center, angular size, and user hint
                otype_score = DEEP_SKY_OTYPE_PRIORITY.get(otype.lower(), 0.4)
                if otype.strip() == "*":
                    otype_score = 0.1
                center_bonus = max(0.0, 2.0 - (sep_arcmin or (radius * 60.0)) / max(1.0, radius * 30.0))
                size_bonus = min(1.5, (maj_arcmin or 0.0) / 10.0)
                hint_bonus = 0.0
                if hint_norm:
                    all_names = [main_id] + aliases
                    if any(hint_norm in normalize_target_name(n) or normalize_target_name(n) in hint_norm for n in all_names):
                        hint_bonus = 2.5

                score = round(otype_score + center_bonus + size_bonus + hint_bonus, 3)
                candidates.append(
                    ObjectCandidate(
                        main_id=main_id,
                        object_type=otype,
                        ra_deg=obj_ra,
                        dec_deg=obj_dec,
                        separation_arcmin=sep_arcmin,
                        major_axis_arcmin=maj_arcmin,
                        score=score,
                        aliases=aliases,
                    )
                )

            candidates.sort(key=lambda c: c.score, reverse=True)
            top = candidates[:max_candidates]
            res = SimbadIdentificationResult(
                identified=len(top) > 0,
                primary_target=top[0].main_id if top else None,
                primary_type=top[0].object_type if top else None,
                candidates=top,
            )
            cache[cache_key] = res.to_dict()
            self._save_cache(cache)
            return res
        except Exception as exc:
            return SimbadIdentificationResult(
                identified=False,
                error=f"SIMBAD query unavailable: {exc}",
                warnings=["SIMBAD lookup failed or offline; continuing without catalog identification."],
            )
