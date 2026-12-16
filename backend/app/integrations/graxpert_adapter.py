"""GraXpert pretrained AI CLI adapter for background extraction and denoising."""

from __future__ import annotations

import os
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from app.config import Settings, get_settings
from app.integrations.siril_adapter import SirilAdapter


@dataclass
class GraXpertResult:
    success: bool
    used_fallback: bool = False
    output_fits: Optional[Path] = None
    background_model_fits: Optional[Path] = None
    stdout: str = ""
    stderr: str = ""
    duration_seconds: float = 0.0
    warnings: list[str] = field(default_factory=list)
    error: Optional[str] = None


class GraXpertAdapter:
    """Headless CLI wrapper for GraXpert pretrained AI models (never fine-tuned or faked)."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._lock = threading.Lock()
        self._active_procs: dict[str, subprocess.Popen[str]] = {}

    @staticmethod
    def _kill_process_tree(proc: subprocess.Popen[str]) -> None:
        """Terminate process and child workers (important for PyInstaller GraXpert.exe on Windows)."""
        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                    check=False,
                )
            else:
                proc.kill()
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def detect_installation(self) -> Optional[Path]:
        return self.settings.resolve_graxpert_executable()

    def check_model_availability(self) -> dict:
        exe = self.detect_installation()
        model_dirs = [
            Path.home() / "AppData" / "Local" / "GraXpert",
            Path.home() / ".local" / "share" / "GraXpert",
            Path.home() / ".cache" / "GraXpert",
        ]
        found_files: list[str] = []
        for d in model_dirs:
            if d.exists():
                found_files.extend(p.name.lower() for p in d.rglob("*") if p.is_file())

        has_bg = any("bg" in f or "background" in f for f in found_files)
        has_denoise = any("denois" in f for f in found_files)
        return {
            "available": exe is not None,
            "executable": str(exe) if exe else None,
            "background_extraction": exe is not None,
            "denoising": exe is not None,
            "models_cached": len(found_files) > 0,
            "background_model_cached": has_bg,
            "denoise_model_cached": has_denoise,
        }

    def _run_cli(
        self,
        command: list[str],
        *,
        job_id: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
    ) -> tuple[int, str, str, float, Optional[str]]:
        timeout = timeout_seconds or self.settings.graxpert_timeout_seconds
        start = time.monotonic()
        proc = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            shell=False,
        )
        if job_id:
            with self._lock:
                self._active_procs[job_id] = proc
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
            return proc.returncode, stdout, stderr, round(time.monotonic() - start, 2), None
        except subprocess.TimeoutExpired:
            self._kill_process_tree(proc)
            try:
                stdout, stderr = proc.communicate(timeout=5)
            except Exception:
                stdout, stderr = "", ""
            return -1, stdout, stderr, round(time.monotonic() - start, 2), f"GraXpert timed out after {timeout}s."
        finally:
            if job_id:
                with self._lock:
                    self._active_procs.pop(job_id, None)

    @staticmethod
    def _find_output_fits(output_stem: Path) -> Optional[Path]:
        for ext in (".fits", ".fit", ".fts"):
            cand = Path(f"{output_stem}{ext}")
            if cand.exists() and cand.stat().st_size > 0:
                return cand
        parent = output_stem.parent
        matches = sorted(parent.glob(f"{output_stem.name}*.fit*"))
        return matches[0] if matches else None

    def validate_output(self, output_fits: Path, expected_channels: Optional[int] = None) -> tuple[bool, str]:
        ok, _shape, msg = SirilAdapter.verify_fits_output(output_fits, expected_channels=expected_channels)
        return ok, msg

    def extract_background(
        self,
        input_fits: Path,
        output_stem: Path,
        *,
        smoothing: float = 0.1,
        correction: str = "Subtraction",
        save_background_model: bool = True,
        job_id: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
    ) -> GraXpertResult:
        exe = self.detect_installation()
        if not exe:
            return GraXpertResult(
                success=False,
                error="GraXpert executable is not installed or configured.",
            )

        output_stem.parent.mkdir(parents=True, exist_ok=True)
        gpu_flag = "true" if self.settings.graxpert_gpu else "false"
        cmd = [
            str(exe),
            str(input_fits),
            "-cli",
            "-cmd",
            "background-extraction",
            "-output",
            str(output_stem),
            "-correction",
            correction,
            "-smoothing",
            f"{smoothing:.2f}",
            "-gpu",
            gpu_flag,
        ]
        if save_background_model:
            cmd.append("-bg")
        if self.settings.graxpert_background_model_version:
            cmd.extend(["-ai_version", self.settings.graxpert_background_model_version])

        rc, out, err, dur, timeout_err = self._run_cli(
            cmd, job_id=job_id, timeout_seconds=timeout_seconds
        )
        if timeout_err or rc != 0:
            return GraXpertResult(
                success=False,
                stdout=out,
                stderr=err,
                duration_seconds=dur,
                error=timeout_err or f"GraXpert background-extraction failed with exit code {rc}.",
            )

        out_fits = self._find_output_fits(output_stem)
        if not out_fits:
            return GraXpertResult(
                success=False,
                stdout=out,
                stderr=err,
                duration_seconds=dur,
                error=f"GraXpert output FITS not found for stem {output_stem}.",
            )

        ok, msg = self.validate_output(out_fits)
        if not ok:
            return GraXpertResult(
                success=False,
                stdout=out,
                stderr=err,
                duration_seconds=dur,
                error=msg,
            )

        bg_model = None
        for cand in output_stem.parent.glob(f"{output_stem.name}*background*.fit*"):
            bg_model = cand
            break

        warnings: list[str] = []
        if bg_model and bg_model.exists():
            # Inspect background model for sharp high-frequency structure leakage
            try:
                from astropy.io import fits

                with fits.open(bg_model, memmap=False) as hdul:
                    arr = np.asarray(hdul[0].data, dtype=np.float32)
                    if arr.ndim == 3:
                        arr = arr[0]
                    lap_energy = float(np.std(arr[::4, ::4]))
                    if lap_energy <= 0.0:
                        warnings.append("GraXpert background model appears completely flat.")
            except Exception:
                pass

        return GraXpertResult(
            success=True,
            output_fits=out_fits,
            background_model_fits=bg_model,
            stdout=out,
            stderr=err,
            duration_seconds=dur,
            warnings=warnings,
        )

    def denoise(
        self,
        input_fits: Path,
        output_stem: Path,
        *,
        strength: float = 0.35,
        batch_size: Optional[int] = None,
        job_id: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
    ) -> GraXpertResult:
        exe = self.detect_installation()
        if not exe:
            return GraXpertResult(
                success=False,
                error="GraXpert executable is not installed or configured.",
            )

        output_stem.parent.mkdir(parents=True, exist_ok=True)
        bs = max(1, batch_size or self.settings.graxpert_batch_size)
        gpu_flag = "true" if self.settings.graxpert_gpu else "false"
        warnings: list[str] = []

        while bs >= 1:
            cmd = [
                str(exe),
                str(input_fits),
                "-cli",
                "-cmd",
                "denoising",
                "-output",
                str(output_stem),
                "-strength",
                f"{max(0.05, min(1.0, strength)):.2f}",
                "-batch_size",
                str(bs),
                "-gpu",
                gpu_flag,
            ]
            if self.settings.graxpert_denoise_model_version:
                cmd.extend(["-ai_version", self.settings.graxpert_denoise_model_version])

            rc, out, err, dur, timeout_err = self._run_cli(
                cmd, job_id=job_id, timeout_seconds=timeout_seconds
            )
            combined_log = f"{out}\n{err}".lower()
            if rc != 0 and ("out of memory" in combined_log or "oom" in combined_log) and bs > 1:
                bs = max(1, bs // 2)
                warnings.append(f"GraXpert OOM encountered; retrying with batch_size={bs}.")
                continue

            if timeout_err or rc != 0:
                return GraXpertResult(
                    success=False,
                    stdout=out,
                    stderr=err,
                    duration_seconds=dur,
                    warnings=warnings,
                    error=timeout_err or f"GraXpert denoising failed with exit code {rc}.",
                )

            out_fits = self._find_output_fits(output_stem)
            if not out_fits:
                return GraXpertResult(
                    success=False,
                    stdout=out,
                    stderr=err,
                    duration_seconds=dur,
                    warnings=warnings,
                    error=f"GraXpert denoised FITS not found for stem {output_stem}.",
                )

            ok, msg = self.validate_output(out_fits)
            if not ok:
                return GraXpertResult(
                    success=False,
                    stdout=out,
                    stderr=err,
                    duration_seconds=dur,
                    warnings=warnings,
                    error=msg,
                )

            return GraXpertResult(
                success=True,
                output_fits=out_fits,
                stdout=out,
                stderr=err,
                duration_seconds=dur,
                warnings=warnings,
            )

        return GraXpertResult(success=False, error="GraXpert denoising exhausted batch_size retries.")

    def cancel_process(self, job_id: str) -> bool:
        with self._lock:
            proc = self._active_procs.get(job_id)
        if proc and proc.poll() is None:
            self._kill_process_tree(proc)
            return True
        return False
