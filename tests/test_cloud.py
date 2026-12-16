"""TDD tests for zero-PC cloud provisioning & E2E runners in `cloud/`."""
from __future__ import annotations

import importlib.util
import json
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
CLOUD_DIR = REPO_ROOT / "cloud"


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestCloudScriptsAndModalTools(unittest.TestCase):
    def test_shell_scripts_use_lf_line_endings_and_valid_bash_syntax(self) -> None:
        sh_files = sorted(CLOUD_DIR.glob("*.sh"))
        self.assertGreaterEqual(len(sh_files), 3)
        bash_bin = shutil.which("bash")
        for sh in sh_files:
            raw = sh.read_bytes()
            self.assertNotIn(b"\r\n", raw, msg=f"{sh.name} contains Windows CRLF line endings!")
            self.assertTrue(raw.startswith(b"#!/usr/bin/env bash\n"), msg=f"{sh.name} missing bash shebang")
            if bash_bin:
                r = subprocess.run([bash_bin, "-n"], input=raw, capture_output=True)
                self.assertEqual(
                    r.returncode, 0,
                    msg=f"bash -n failed on {sh.name}: {r.stderr.decode('utf-8', 'replace')}",
                )

    def test_cloud_files_compile_cleanly_and_leak_zero_credentials_or_local_paths(self) -> None:
        secret_patterns = (
            re.compile(r"hf_[A-Za-z0-9]{20,}"),
            re.compile(r"(?<![A-Za-z0-9])(ak|as)-[A-Za-z0-9]{12,}"),
            re.compile(r"[A-Za-z]:\\\\Users\\\\[A-Za-z0-9_.-]+"),
            re.compile(r"BEGIN (OPENSSH|RSA|EC) PRIVATE KEY"),
        )
        for path in list(CLOUD_DIR.glob("*")) + list((REPO_ROOT / "integrations").glob("*.py")):
            if not path.is_file():
                continue
            if path.suffix == ".py":
                py_compile.compile(str(path), doraise=True)
            txt = path.read_text(encoding="utf-8", errors="ignore")
            for pat in secret_patterns:
                self.assertIsNone(pat.search(txt), msg=f"Forbidden secret/local pattern {pat.pattern!r} in {path.name}")

    def test_cloud_bootstrap_and_modal_regressions(self) -> None:
        """Verify all P0/P1 cloud fixes remain enforced across shell & Modal runners."""
        bf = (CLOUD_DIR / "bootstrap_flowhmr.sh").read_text(encoding="utf-8")
        self.assertIn("534f5a1f3041f728517657ebe1f88380811a0075", bf)
        self.assertIn("Ultralytics/YOLO26", bf)
        self.assertIn("yyfz233/Pi4", bf)
        self.assertIn("KimodoMotionCorrection", bf)
        self.assertIn("RGBMocapCorrection", bf)
        self.assertIn("run_v2m_demo_generation.py", bf)
        self.assertNotIn("facebook/VGGT-Omega", bf)
        self.assertNotIn("/root/", bf)

        ms = (CLOUD_DIR / "modal_setup.py").read_text(encoding="utf-8")
        self.assertNotIn("json.dumps(py_code)", ms)
        self.assertIn("base64.b64decode", ms)

        me = (CLOUD_DIR / "modal_e2e.py").read_text(encoding="utf-8")
        self.assertIn("single_use_containers=True", me)
        self.assertNotIn("opencv-python-headless", me)
        self.assertIn("/opt/mediapipe_models", me)

        bk = (CLOUD_DIR / "bootstrap_kinref.sh").read_text(encoding="utf-8")
        self.assertIn("whl/cpu", bk)
        self.assertIn("--python-preference only-managed", bk)
        self.assertNotIn("/root/", bk)

        eg = (CLOUD_DIR / "run_e2e_gpu_box.sh").read_text(encoding="utf-8")
        self.assertIn("VID_BASE=\"$(basename -- \"${VIDEO}\")\"", eg)
        self.assertIn("trunc(", eg)

    def test_modal_setup_smplh_validation_and_dry_run_subcommands(self) -> None:
        ms = _load_module(CLOUD_DIR / "modal_setup.py", "_test_modal_setup")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            good = root / "model.npz"
            np.savez(
                good,
                v_template=np.zeros((6890, 3), dtype=np.float32),
                J_regressor=np.zeros((52, 6890), dtype=np.float32),
                weights=np.zeros((6890, 52), dtype=np.float32),
                kintree_table=np.zeros((2, 52), dtype=np.int32),
            )
            info = ms.validate_smplh_npz(good)
            self.assertEqual(info["shapes"]["J_regressor"], [52, 6890])

            bad_shape = root / "bad_shape.npz"
            np.savez(
                bad_shape,
                v_template=np.zeros((10, 3), dtype=np.float32),
                J_regressor=np.zeros((52, 6890), dtype=np.float32),
                weights=np.zeros((6890, 52), dtype=np.float32),
                kintree_table=np.zeros((2, 52), dtype=np.int32),
            )
            with self.assertRaises(ValueError):
                ms.validate_smplh_npz(bad_shape)

            bad_nan = root / "bad_nan.npz"
            vt = np.zeros((6890, 3), dtype=np.float32)
            vt[0, 0] = np.nan
            np.savez(
                bad_nan,
                v_template=vt,
                J_regressor=np.zeros((52, 6890), dtype=np.float32),
                weights=np.zeros((6890, 52), dtype=np.float32),
                kintree_table=np.zeros((2, 52), dtype=np.int32),
            )
            with self.assertRaises(ValueError):
                ms.validate_smplh_npz(bad_nan)

            for argv in (
                ["setup-flowhmr", "--volume", "test-vol", "--smplh-model", str(good), "--dry-run"],
                ["setup-flowhmr", "--volume", "test-vol", "--dry-run"],
                ["upload-smplh", "--volume", "test-vol", "--smplh-model", str(good), "--dry-run"],
                ["download-sam", "--volume", "test-vol", "--dry-run"],
                ["setup-kinref", "--volume", "test-kr", "--dry-run"],
                ["check", "--volume", "test-vol", "--kinref-volume", "test-kr", "--dry-run"],
            ):
                proc = subprocess.run(
                    [sys.executable, str(CLOUD_DIR / "modal_setup.py"), *argv],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(proc.returncode, 0, msg=f"{argv} stderr={proc.stderr}")
                parsed = json.loads(proc.stdout)
                self.assertTrue(parsed["dry_run"])

    def test_modal_e2e_plan_and_dry_run_cli(self) -> None:
        me = _load_module(CLOUD_DIR / "modal_e2e.py", "_test_modal_e2e")
        plan_gpu = me.build_execution_plan(
            video="dance.mp4",
            character="hero.glb",
            output_dir="runs/out",
            fps=24.0,
            track_hands=True,
            contact_mode="walk",
        )
        self.assertIn("Modal GPU", plan_gpu["stages"]["1A_flowhmr_gpu"])
        self.assertTrue(plan_gpu["track_hands"])
        self.assertEqual(plan_gpu["contact_mode"], "walk")

        plan_cpu_only = me.build_execution_plan(
            video="",
            character="hero.fbx",
            output_dir="runs/out2",
            flowhmr_npz="flowhmr_latest.npz",
        )
        self.assertIn("SKIP", plan_cpu_only["stages"]["1A_flowhmr_gpu"])

        with self.assertRaises(ValueError):
            me.build_execution_plan(video="", character="hero.glb", output_dir="runs/bad")
        with self.assertRaises(ValueError):
            me.build_execution_plan(video="a.mp4", character="hero.glb", output_dir="runs/bad", contact_mode="fly")

        proc = subprocess.run(
            [
                sys.executable, str(CLOUD_DIR / "modal_e2e.py"),
                "--video", "dance.mp4", "--character", "hero.glb", "--output-dir", "runs/out", "--dry-run",
            ],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        data = json.loads(proc.stdout)
        self.assertTrue(data["dry_run"])
        self.assertEqual(data["clip"], "dance_hero")


if __name__ == "__main__":
    unittest.main()
