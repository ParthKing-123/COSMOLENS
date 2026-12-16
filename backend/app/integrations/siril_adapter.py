"""Siril 1.4+ headless CLI subprocess adapter and output verifier."""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from app.calibration.calibration_plan import CalibrationPlan
from app.config import Settings, get_settings

logger = logging.getLogger(__name__)


@dataclass
class SirilExecutionResult:
    success: bool
    returncode: int
    script_path: Optional[Path] = None
    output_fits: Optional[Path] = None
    rejection_map_paths: list[Path] = field(default_factory=list)
    stdout: str = ""
    stderr: str = ""
    duration_seconds: float = 0.0
    warnings: list[str] = field(default_factory=list)
    error: Optional[str] = None
    verified_shape: Optional[tuple[int, ...]] = None


class SirilAdapter:
    """Headless subprocess controller for Siril CLI (`siril-cli` / `siril-cli.exe`)."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._lock = threading.Lock()
        self._active_procs: dict[str, subprocess.Popen[str]] = {}

    def detect_installation(self) -> Optional[Path]:
        return self.settings.resolve_siril_executable()

    def get_version(self) -> Optional[str]:
        exe = self.detect_installation()
        if not exe:
            return None
        try:
            proc = subprocess.run(
                [str(exe), "--version"],
                capture_output=True,
                text=True,
                timeout=15,
                shell=False,
            )
            text = (proc.stdout or proc.stderr or "").strip()
            return text or None
        except Exception:
            return None

    def check_capabilities(self) -> dict:
        exe = self.detect_installation()
        version = self.get_version() if exe else None
        return {
            "available": bool(exe and version),
            "executable": str(exe) if exe else None,
            "version": version,
        }

    def _stage_inputs(self, files: list[Path], dest_dir: Path) -> list[Path]:
        """Stage inputs cleanly via hardlink or copy into isolated job directory."""
        dest_dir.mkdir(parents=True, exist_ok=True)
        staged: list[Path] = []
        for idx, src in enumerate(files):
            safe_name = f"frame_{idx:04d}{src.suffix.lower() or '.fit'}"
            dst = dest_dir / safe_name
            if dst.exists():
                dst.unlink()
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
            staged.append(dst)
        return staged

    @staticmethod
    def _siril_rel_or_posix(path: Path, relative_to: Path) -> str:
        try:
            rel = path.resolve().relative_to(relative_to.resolve())
            return rel.as_posix()
        except ValueError:
            return path.resolve().as_posix()

    @staticmethod
    def verify_fits_output(path: Path, expected_channels: Optional[int] = None) -> tuple[bool, Optional[tuple[int, ...]], str]:
        """Strictly verify generated FITS exists, loads cleanly, has finite values and expected shape."""
        if not path.exists() or not path.is_file() or path.stat().st_size == 0:
            return False, None, f"Expected FITS output missing or empty: {path}"
        try:
            from astropy.io import fits

            with fits.open(path, memmap=False) as hdul:
                hdu = None
                for candidate in hdul:
                    if candidate.data is not None and candidate.data.ndim >= 2:
                        hdu = candidate
                        break
                if hdu is None:
                    return False, None, f"No image data HDU in Siril output: {path}"

                data = hdu.data
                shape = tuple(int(s) for s in data.shape)
                if min(shape[-2:]) <= 0:
                    return False, shape, f"Invalid spatial shape in Siril output: {shape}"

                if expected_channels is not None:
                    actual_ch = shape[0] if len(shape) == 3 else 1
                    if actual_ch != expected_channels:
                        return (
                            False,
                            shape,
                            f"Expected {expected_channels} channel(s), got {actual_ch} (shape={shape}).",
                        )

                # Strided finite + non-constant check to validate real data without excessive RAM
                sample = np.asarray(
                    data[..., ::8, ::8] if data.ndim == 3 else data[::8, ::8],
                    dtype=np.float32,
                )
                finite_mask = np.isfinite(sample)
                if not np.any(finite_mask):
                    return False, shape, f"Siril output contains no finite pixels: {path}"
                finite_vals = sample[finite_mask]
                if float(np.max(finite_vals) - np.min(finite_vals)) == 0.0:
                    return False, shape, f"Siril output is completely constant/blank: {path}"

                return True, shape, "ok"
        except Exception as exc:
            return False, None, f"Failed to verify Siril FITS output {path}: {exc}"

    def run_script(
        self,
        workspace: Path,
        script_lines: list[str],
        *,
        script_name: str = "cosmolens_pipeline.ssf",
        job_id: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> SirilExecutionResult:
        exe = self.detect_installation()
        if not exe:
            return SirilExecutionResult(
                success=False,
                returncode=-1,
                error="Siril CLI executable is not installed or not configured.",
            )

        workspace.mkdir(parents=True, exist_ok=True)
        script_path = workspace / script_name
        script_content = "\n".join(script_lines) + "\n"
        script_path.write_text(script_content, encoding="utf-8")

        command = [str(exe), "-d", str(workspace.resolve()), "-s", str(script_path.resolve())]
        timeout = timeout_seconds or self.settings.siril_timeout_seconds
        start = time.monotonic()

        stdout_lines: list[str] = []
        stderr_lines: list[str] = []
        timed_out_flag = threading.Event()

        proc = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            shell=False,
        )

        def _kill_tree() -> None:
            timed_out_flag.set()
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

        watchdog = threading.Timer(float(timeout), _kill_tree)
        watchdog.daemon = True
        watchdog.start()

        if job_id:
            with self._lock:
                self._active_procs[job_id] = proc

        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                stdout_lines.append(line)
                if progress_cb:
                    progress_cb(line.strip())
                if timed_out_flag.is_set() or (time.monotonic() - start) > timeout:
                    _kill_tree()
                    break

            if timed_out_flag.is_set():
                try:
                    proc.wait(timeout=5)
                except Exception:
                    pass
                return SirilExecutionResult(
                    success=False,
                    returncode=-1,
                    script_path=script_path,
                    stdout="".join(stdout_lines),
                    stderr="".join(stderr_lines),
                    duration_seconds=round(time.monotonic() - start, 2),
                    error=f"Siril execution timed out after {timeout}s.",
                )

            remaining_err = proc.stderr.read() if proc.stderr else ""
            if remaining_err:
                stderr_lines.append(remaining_err)
            rc = proc.wait(timeout=15)
        finally:
            watchdog.cancel()
            if job_id:
                with self._lock:
                    self._active_procs.pop(job_id, None)

        duration = round(time.monotonic() - start, 2)
        stdout_str = "".join(stdout_lines)
        stderr_str = "".join(stderr_lines)

        if rc != 0:
            return SirilExecutionResult(
                success=False,
                returncode=rc,
                script_path=script_path,
                stdout=stdout_str,
                stderr=stderr_str,
                duration_seconds=duration,
                error=f"Siril exited with status {rc}.",
            )

        return SirilExecutionResult(
            success=True,
            returncode=rc,
            script_path=script_path,
            stdout=stdout_str,
            stderr=stderr_str,
            duration_seconds=duration,
        )

    def cancel_process(self, job_id: str) -> bool:
        with self._lock:
            proc = self._active_procs.get(job_id)
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            return True
        return False

    def convert_inputs(
        self,
        workspace: Path,
        input_files: list[Path],
        seq_name: str = "light",
        job_id: Optional[str] = None,
    ) -> SirilExecutionResult:
        lights_dir = workspace / "lights"
        process_dir = workspace / "process"
        process_dir.mkdir(parents=True, exist_ok=True)
        self._stage_inputs(input_files, lights_dir)

        lines = [
            "requires 1.4.0",
            "cd lights",
            f"convert {seq_name} -out=../process",
            "cd ..",
            "close",
        ]
        return self.run_script(workspace, lines, script_name="01_convert.ssf", job_id=job_id)

    def prepare_master_frames(
        self,
        workspace: Path,
        plan: CalibrationPlan,
        job_id: Optional[str] = None,
    ) -> tuple[CalibrationPlan, list[str]]:
        """Build missing master calibration frames from raw dark/flat/bias folders when needed."""
        warnings: list[str] = []
        masters_dir = workspace / "masters"
        masters_dir.mkdir(parents=True, exist_ok=True)

        # Build master bias if raw bias frames exist and no master bias
        if not plan.master_bias_path and plan.raw_bias_paths and (plan.use_bias_on_lights or plan.use_bias_on_flat):
            bias_dir = workspace / "biases"
            self._stage_inputs(plan.raw_bias_paths, bias_dir)
            out_bias = masters_dir / "master_bias"
            lines = [
                "requires 1.4.0",
                "cd biases",
                "convert bias -out=../process",
                "cd ../process",
                "stack bias rej w 3 3 -nonorm -out=../masters/master_bias -32b",
                "cd ..",
                "close",
            ]
            res = self.run_script(workspace, lines, script_name="prep_bias.ssf", job_id=job_id)
            bias_fit = self._find_fits_with_stem(out_bias)
            if res.success and bias_fit:
                plan.master_bias_path = bias_fit
            else:
                warnings.append(f"Failed to build master bias: {res.error}")

        # Build master dark if raw darks exist and no master dark
        if plan.use_dark and not plan.master_dark_path and plan.raw_dark_paths:
            dark_dir = workspace / "darks"
            self._stage_inputs(plan.raw_dark_paths, dark_dir)
            out_dark = masters_dir / "master_dark"
            lines = [
                "requires 1.4.0",
                "cd darks",
                "convert dark -out=../process",
                "cd ../process",
                "stack dark rej w 3 3 -nonorm -out=../masters/master_dark -32b",
                "cd ..",
                "close",
            ]
            res = self.run_script(workspace, lines, script_name="prep_dark.ssf", job_id=job_id)
            dark_fit = self._find_fits_with_stem(out_dark)
            if res.success and dark_fit:
                plan.master_dark_path = dark_fit
            else:
                warnings.append(f"Failed to build master dark: {res.error}")
                plan.use_dark = False

        # Build master flat if raw flats exist and no master flat
        if plan.use_flat and not plan.master_flat_path and plan.raw_flat_paths:
            flat_dir = workspace / "flats"
            self._stage_inputs(plan.raw_flat_paths, flat_dir)
            out_flat = masters_dir / "master_flat"
            bias_arg = (
                f"-bias={self._siril_rel_or_posix(plan.master_bias_path, workspace / 'process')}"
                if (plan.use_bias_on_flat and plan.master_bias_path)
                else ""
            )
            lines = [
                "requires 1.4.0",
                "cd flats",
                "convert flat -out=../process",
                "cd ../process",
            ]
            if bias_arg:
                lines.append(f"calibrate flat {bias_arg}")
                lines.append("stack pp_flat rej w 3 3 -norm=mul -out=../masters/master_flat -32b")
            else:
                lines.append("stack flat rej w 3 3 -norm=mul -out=../masters/master_flat -32b")
            lines.extend(["cd ..", "close"])
            res = self.run_script(workspace, lines, script_name="prep_flat.ssf", job_id=job_id)
            flat_fit = self._find_fits_with_stem(out_flat)
            if res.success and flat_fit:
                plan.master_flat_path = flat_fit
            else:
                warnings.append(f"Failed to build master flat: {res.error}")
                plan.use_flat = False

        return plan, warnings

    @staticmethod
    def _find_fits_with_stem(stem_path: Path) -> Optional[Path]:
        for ext in (".fit", ".fits", ".fts"):
            cand = Path(f"{stem_path}{ext}")
            if cand.exists():
                return cand
        return None

    def _stage_master(self, src: Path, masters_dir: Path, name_stem: str) -> Path:
        """Stage an existing master frame into workspace/masters with a clean, space-free path."""
        masters_dir.mkdir(parents=True, exist_ok=True)
        ext = src.suffix.lower() or ".fit"
        dst = masters_dir / f"{name_stem}{ext}"
        if dst.exists():
            return dst
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
        return dst

    def _build_calib_flags(
        self,
        plan: CalibrationPlan,
        working_dir: Path,
        masters_dir: Path,
        is_cfa: bool,
        debayer: bool = True,
    ) -> list[str]:
        flags: list[str] = []
        if plan.use_bias_on_lights and plan.master_bias_path:
            staged_bias = self._stage_master(plan.master_bias_path, masters_dir, "master_bias")
            flags.append(f"-bias={self._siril_rel_or_posix(staged_bias, working_dir)}")
        if plan.use_dark and plan.master_dark_path:
            staged_dark = self._stage_master(plan.master_dark_path, masters_dir, "master_dark")
            flags.append(f"-dark={self._siril_rel_or_posix(staged_dark, working_dir)}")
            if is_cfa:
                flags.append("-cc=dark")
        if plan.use_flat and plan.master_flat_path:
            staged_flat = self._stage_master(plan.master_flat_path, masters_dir, "master_flat")
            flags.append(f"-flat={self._siril_rel_or_posix(staged_flat, working_dir)}")
            if is_cfa:
                flags.append("-equalize_cfa")
        if is_cfa:
            flags.append("-cfa")
            if debayer:
                flags.append("-debayer")
        return flags

    def calibrate_single(
        self,
        workspace: Path,
        light_file: Path,
        plan: CalibrationPlan,
        *,
        is_cfa: bool,
        job_id: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
    ) -> SirilExecutionResult:
        process_dir = workspace / "process"
        masters_dir = workspace / "masters"
        process_dir.mkdir(parents=True, exist_ok=True)
        staged = self._stage_inputs([light_file], process_dir)[0]
        flags = self._build_calib_flags(plan, process_dir, masters_dir, is_cfa=is_cfa, debayer=True)

        lines = ["requires 1.4.0", "cd process"]
        if flags:
            lines.append(f"calibrate_single {staged.stem} {' '.join(flags)}")
            expected_stem = process_dir / f"pp_{staged.stem}"
        else:
            # No calibration frames; still convert/debayer if CFA
            lines.append(f"load {staged.stem}")
            if is_cfa:
                lines.append("debayer")
            lines.append(f"save pp_{staged.stem}")
            expected_stem = process_dir / f"pp_{staged.stem}"
        lines.extend(["cd ..", "close"])

        res = self.run_script(
            workspace,
            lines,
            script_name="calibrate_single.ssf",
            job_id=job_id,
            timeout_seconds=timeout_seconds,
        )
        if not res.success:
            return res

        out_path = self._find_fits_with_stem(expected_stem)
        if not out_path:
            res.success = False
            res.error = f"Expected calibrated output not found at {expected_stem}.fit"
            return res

        expected_ch = 3 if is_cfa else None
        ok, shape, msg = self.verify_fits_output(out_path, expected_channels=expected_ch)
        res.output_fits = out_path
        res.verified_shape = shape
        if not ok:
            res.success = False
            res.error = msg
        return res

    def calibrate_sequence(
        self,
        workspace: Path,
        seq_name: str,
        plan: CalibrationPlan,
        *,
        is_cfa: bool,
        job_id: Optional[str] = None,
    ) -> SirilExecutionResult:
        process_dir = workspace / "process"
        masters_dir = workspace / "masters"
        flags = self._build_calib_flags(plan, process_dir, masters_dir, is_cfa=is_cfa, debayer=True)
        lines = ["requires 1.4.0", "cd process"]
        if flags:
            lines.append(f"calibrate {seq_name} {' '.join(flags)}")
        elif is_cfa:
            lines.append(f"convert {seq_name} -debayer -out=.")
        lines.extend(["cd ..", "close"])
        return self.run_script(workspace, lines, script_name="02_calibrate.ssf", job_id=job_id)

    def register_sequence(
        self,
        workspace: Path,
        seq_name: str,
        job_id: Optional[str] = None,
    ) -> SirilExecutionResult:
        lines = [
            "requires 1.4.0",
            "cd process",
            f"register {seq_name}",
            "cd ..",
            "close",
        ]
        return self.run_script(workspace, lines, script_name="03_register.ssf", job_id=job_id)

    def stack_sequence(
        self,
        workspace: Path,
        seq_name: str,
        frame_count: int,
        *,
        out_name: str = "../result_stacked",
        expected_channels: Optional[int] = None,
        job_id: Optional[str] = None,
    ) -> SirilExecutionResult:
        if frame_count >= 5:
            stack_cmd = (
                f"stack {seq_name} rej w 3 3 -rejmap -norm=addscale "
                f"-weight=wfwhm -rgb_equal -out={out_name} -32b"
            )
        elif frame_count >= 3:
            stack_cmd = f"stack {seq_name} med -norm=addscale -rgb_equal -out={out_name} -32b"
        else:
            stack_cmd = f"stack {seq_name} rej none -norm=addscale -out={out_name} -32b"

        lines = ["requires 1.4.0", "cd process", stack_cmd, "cd ..", "close"]
        res = self.run_script(workspace, lines, script_name="04_stack.ssf", job_id=job_id)
        if not res.success:
            return res

        out_stem = (workspace / "process" / out_name).resolve()
        out_path = self._find_fits_with_stem(out_stem)
        if not out_path:
            res.success = False
            res.error = f"Expected stacked output missing at {out_stem}.fit"
            return res

        ok, shape, msg = self.verify_fits_output(out_path, expected_channels=expected_channels)
        res.output_fits = out_path
        res.verified_shape = shape
        if not ok:
            res.success = False
            res.error = msg
        return res

    def run_full_stack_pipeline(
        self,
        workspace: Path,
        light_files: list[Path],
        plan: CalibrationPlan,
        *,
        is_cfa: bool,
        already_debayered: bool = False,
        job_id: Optional[str] = None,
        progress_cb: Optional[Callable[[str], None]] = None,
        timeout_seconds: Optional[int] = None,
    ) -> SirilExecutionResult:
        """Execute end-to-end Siril convert -> calibrate -> register -> stack in one isolated workspace."""
        exe = self.detect_installation()
        if not exe:
            return SirilExecutionResult(
                success=False,
                returncode=-1,
                error="Siril CLI executable is not installed or configured.",
            )

        process_dir = workspace / "process"
        lights_dir = workspace / "lights"
        process_dir.mkdir(parents=True, exist_ok=True)

        plan, master_warnings = self.prepare_master_frames(workspace, plan, job_id=job_id)
        self._stage_inputs(light_files, lights_dir)

        has_cal = bool(
            (plan.use_bias_on_lights and plan.master_bias_path)
            or (plan.use_dark and plan.master_dark_path)
            or (plan.use_flat and plan.master_flat_path)
        )

        lines = ["requires 1.4.0", "cd lights"]

        if has_cal:
            lines.append("convert light -out=../process")
            lines.append("cd ../process")
            flags = self._build_calib_flags(
                plan,
                process_dir,
                workspace / "masters",
                is_cfa=(is_cfa and not already_debayered),
                debayer=True,
            )
            lines.append(f"calibrate light {' '.join(flags)}".strip())
            reg_seq = "pp_light"
        else:
            deb_flag = " -debayer" if (is_cfa and not already_debayered) else ""
            lines.append(f"convert light{deb_flag} -out=../process")
            lines.append("cd ../process")
            reg_seq = "light"

        lines.append(f"register {reg_seq}")
        stack_seq = f"r_{reg_seq}"

        if len(light_files) >= 5:
            lines.append(
                f"stack {stack_seq} rej w 3 3 -rejmap -norm=addscale -weight=wfwhm -rgb_equal -out=../result_stacked -32b"
            )
        elif len(light_files) >= 3:
            lines.append(f"stack {stack_seq} med -norm=addscale -rgb_equal -out=../result_stacked -32b")
        else:
            lines.append(f"stack {stack_seq} rej none -norm=addscale -out=../result_stacked -32b")

        lines.extend(["cd ..", "close"])

        res = self.run_script(
            workspace,
            lines,
            script_name="cosmolens_stack.ssf",
            job_id=job_id,
            progress_cb=progress_cb,
            timeout_seconds=timeout_seconds,
        )
        res.warnings.extend(master_warnings)
        if not res.success:
            return res

        out_path = self._find_fits_with_stem(workspace / "result_stacked")
        if not out_path:
            res.success = False
            res.error = "Siril finished without producing result_stacked.fit"
            return res

        expected_ch = 3 if (is_cfa or already_debayered) else None
        ok, shape, msg = self.verify_fits_output(out_path, expected_channels=expected_ch)
        res.output_fits = out_path
        res.verified_shape = shape
        if not ok:
            res.success = False
            res.error = msg
            return res

        # Collect rejection map if created
        for cand in workspace.glob("*rej*"):
            if cand.is_file():
                res.rejection_map_paths.append(cand)
        for cand in process_dir.glob("*rej*"):
            if cand.is_file():
                res.rejection_map_paths.append(cand)

        # Parse registered/rejected frame counts if present in Siril log
        m_reg = re.search(r"Registration finished\.\s*(\d+)\s*images processed", res.stdout, re.IGNORECASE)
        if m_reg:
            logger.info("Siril registered %s images", m_reg.group(1))

        return res
