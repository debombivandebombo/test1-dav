"""Pruebas unitarias para el laboratorio didáctico VNA + RIS 40x40 (vna_ris_lab)."""

from __future__ import annotations

import math
import sys
import time
import unittest
from pathlib import Path

import numpy as np

TEST1_DAV_DIR = Path(__file__).resolve().parent.parent
if str(TEST1_DAV_DIR) not in sys.path:
    sys.path.insert(0, str(TEST1_DAV_DIR))

from vna_ris_lab.ris_engine import (
    ALGORITHM_CHOICES,
    DEFAULT_UE1_POS,
    DEFAULT_UE2_POS,
    HEATMAP_NX,
    HEATMAP_NY,
    HEATMAP_X_RANGE,
    HEATMAP_Y_RANGE,
    RISLabEngine,
    cart_to_polar_xy,
    polar_to_cart_xy,
    sample_random_asymmetric_2ues,
)
from vna_ris_lab.vna_worker import (
    F_START,
    F_STOP,
    POINTS_DEMO,
    VNAWorker,
    transform_sparams,
)

CLASSICAL_AND_PRESETS = (
    "wmmse_mm",
    "overlay",
    "1d_search",
    "direct_disc",
    "uniform_0",
    "uniform_1",
    "checkerboard",
    "random",
)


class TestVNARISLabEngine(unittest.TestCase):
    """Pruebas del motor físico RIS 40x40, utilidades geométricas y mapa de calor 2D."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = RISLabEngine()
        cls.ue1 = [DEFAULT_UE1_POS]
        cls.ue2 = [DEFAULT_UE1_POS, DEFAULT_UE2_POS]

    def _assert_valid_result(self, res: dict, expected_ues: int) -> None:
        mask = np.asarray(res["mask"])
        self.assertEqual(mask.shape, (40, 40))
        unique_vals = set(np.unique(mask).tolist())
        self.assertTrue(
            unique_vals.issubset({0, 1}),
            f"La máscara contiene valores fuera de {{0, 1}}: {unique_vals}",
        )

        metrics = res["ue_metrics"]
        self.assertEqual(len(metrics), expected_ues)
        for m in metrics:
            for key, val in m.items():
                self.assertTrue(
                    math.isfinite(float(val)),
                    f"Valor no finito en ue_metrics['{key}']: {val}",
                )

    def test_algorithm_choices_catalog(self) -> None:
        keys = [k for k, _ in ALGORITHM_CHOICES]
        self.assertEqual(
            keys,
            ["wmmse_mm", "overlay", "1d_search", "direct_disc", "laya_ris"],
        )
        labels = dict(ALGORITHM_CHOICES)
        self.assertIn("Laya-RIS", labels["laya_ris"])

    def test_classical_and_presets_1_ue(self) -> None:
        for alg in CLASSICAL_AND_PRESETS:
            with self.subTest(algorithm=alg, n_ues=1):
                res = self.engine.compute_configuration(
                    algorithm=alg,
                    ue_positions=self.ue1,
                    send_udp=False,
                )
                self._assert_valid_result(res, expected_ues=1)

    def test_classical_and_presets_2_ues(self) -> None:
        for alg in CLASSICAL_AND_PRESETS:
            with self.subTest(algorithm=alg, n_ues=2):
                res = self.engine.compute_configuration(
                    algorithm=alg,
                    ue_positions=self.ue2,
                    send_udp=False,
                )
                self._assert_valid_result(res, expected_ues=2)

    def test_laya_ris_1_ue_and_2_ues(self) -> None:
        res_cb_1 = self.engine.compute_configuration("checkerboard", self.ue1, send_udp=False)
        gain_cb_1 = res_cb_1["ue_metrics"][0]["s_norm_db"]

        res_laya_1 = self.engine.compute_configuration(
            algorithm="laya_ris",
            ue_positions=self.ue1,
            send_udp=False,
        )
        self._assert_valid_result(res_laya_1, expected_ues=1)
        gain_laya_1 = res_laya_1["ue_metrics"][0]["s_norm_db"]
        self.assertTrue(
            gain_laya_1 > -15.0 or gain_laya_1 > gain_cb_1,
            f"Ganancia Laya-RIS 1 UE inesperada: {gain_laya_1:.2f} dB (cb={gain_cb_1:.2f} dB)",
        )

        res_laya_2 = self.engine.compute_configuration(
            algorithm="laya_ris",
            ue_positions=self.ue2,
            send_udp=False,
        )
        self._assert_valid_result(res_laya_2, expected_ues=2)

    def test_polar_cartesian_roundtrip(self) -> None:
        cases = [
            (0.0, 1.5),
            (-35.5, 2.4),
            (28.0, 3.1),
            (-12.25, 0.9),
            (47.8, 3.65),
        ]
        for angle_deg, dist_m in cases:
            with self.subTest(angle_deg=angle_deg, dist_m=dist_m):
                x, y, z = polar_to_cart_xy(angle_deg, dist_m)
                self.assertEqual(z, 0.0)
                ang_out, dist_out = cart_to_polar_xy(x, y)
                self.assertAlmostEqual(ang_out, angle_deg, places=6)
                self.assertAlmostEqual(dist_out, dist_m, places=6)

    def test_sample_random_asymmetric_2ues(self) -> None:
        samples = [sample_random_asymmetric_2ues() for _ in range(8)]
        unique_tuples = {
            (
                s["ue1_angle_deg"],
                s["ue1_dist_m"],
                s["ue2_angle_deg"],
                s["ue2_dist_m"],
                s["weight_share"],
            )
            for s in samples
        }
        self.assertGreater(len(unique_tuples), 1, "Se esperaban configuraciones aleatorias distintas.")

        for idx, s in enumerate(samples):
            with self.subTest(sample=idx):
                az1, r1 = s["ue1_angle_deg"], s["ue1_dist_m"]
                az2, r2 = s["ue2_angle_deg"], s["ue2_dist_m"]

                self.assertGreaterEqual(abs(r1 - r2), 0.44)
                self.assertGreaterEqual(abs(az1 - az2), 21.9)

                x1, y1, z1 = polar_to_cart_xy(az1, r1)
                x2, y2, z2 = polar_to_cart_xy(az2, r2)
                self.assertEqual(z1, 0.0)
                self.assertEqual(z2, 0.0)

                for x, y in ((x1, y1), (x2, y2)):
                    self.assertGreaterEqual(x, HEATMAP_X_RANGE[0])
                    self.assertLessEqual(x, HEATMAP_X_RANGE[1])
                    self.assertGreaterEqual(y, HEATMAP_Y_RANGE[0])
                    self.assertLessEqual(y, HEATMAP_Y_RANGE[1])

    def test_only_ue2_active_uid_mapping(self) -> None:
        res = self.engine.compute_configuration(
            algorithm="wmmse_mm",
            ue_positions=[DEFAULT_UE2_POS],
            ue_uids=[2],
            send_udp=False,
        )
        self._assert_valid_result(res, expected_ues=1)
        self.assertEqual(int(round(res["ue_metrics"][0]["uid"])), 2)

        eval_metrics = self.engine.evaluate_ues(
            mask=res["mask"],
            ue_positions=[DEFAULT_UE2_POS],
            ue_uids=[2],
        )
        self.assertEqual(len(eval_metrics), 1)
        self.assertEqual(int(round(eval_metrics[0]["uid"])), 2)
        for key, val in eval_metrics[0].items():
            self.assertTrue(
                math.isfinite(float(val)),
                f"Valor no finito en evaluate_ues['{key}']: {val}",
            )

    def test_reject_zero_ues(self) -> None:
        with self.assertRaises(ValueError):
            self.engine.compute_configuration(
                algorithm="wmmse_mm",
                ue_positions=[],
                send_udp=False,
            )

    def test_reject_more_than_two_ues(self) -> None:
        three_ues = [
            DEFAULT_UE1_POS,
            DEFAULT_UE2_POS,
            (0.25, 2.10, 0.0),
        ]
        with self.assertRaises(ValueError):
            self.engine.compute_configuration(
                algorithm="wmmse_mm",
                ue_positions=three_ues,
                send_udp=False,
            )

    def test_heatmap_shape_finiteness_and_speed(self) -> None:
        res = self.engine.compute_configuration(
            algorithm="wmmse_mm",
            ue_positions=self.ue1,
            send_udp=False,
        )
        t0 = time.perf_counter()
        s_norm_db, p_abs_db = self.engine.evaluate_heatmap(res["mask"])
        elapsed = time.perf_counter() - t0

        self.assertEqual(s_norm_db.shape, (HEATMAP_NY, HEATMAP_NX))
        self.assertEqual(p_abs_db.shape, (HEATMAP_NY, HEATMAP_NX))
        self.assertEqual(s_norm_db.shape, (64, 64))
        self.assertTrue(np.all(np.isfinite(s_norm_db)))
        self.assertTrue(np.all(np.isfinite(p_abs_db)))
        self.assertLess(elapsed, 0.5, f"evaluate_heatmap tardó {elapsed:.3f}s (>= 0.5s)")

    def test_1_ue_focusing_gain_improvement(self) -> None:
        res_u0 = self.engine.compute_configuration("uniform_0", self.ue1, send_udp=False)
        res_cb = self.engine.compute_configuration("checkerboard", self.ue1, send_udp=False)
        res_1d = self.engine.compute_configuration("1d_search", self.ue1, send_udp=False)
        res_wm = self.engine.compute_configuration("wmmse_mm", self.ue1, send_udp=False)

        gain_u0 = res_u0["ue_metrics"][0]["s_norm_db"]
        gain_cb = res_cb["ue_metrics"][0]["s_norm_db"]
        gain_1d = res_1d["ue_metrics"][0]["s_norm_db"]
        gain_wm = res_wm["ue_metrics"][0]["s_norm_db"]

        self.assertGreater(gain_1d, gain_u0)
        self.assertGreater(gain_1d, gain_cb)
        self.assertGreater(gain_wm, gain_u0)
        self.assertGreater(gain_wm, gain_cb)

    def test_2_ues_focusing_gain_improvement(self) -> None:
        res_cb = self.engine.compute_configuration("checkerboard", self.ue2, send_udp=False)
        res_wm = self.engine.compute_configuration("wmmse_mm", self.ue2, send_udp=False)
        res_ov = self.engine.compute_configuration("overlay", self.ue2, send_udp=False)

        gains_cb = [m["s_norm_db"] for m in res_cb["ue_metrics"]]
        gains_wm = [m["s_norm_db"] for m in res_wm["ue_metrics"]]
        gains_ov = [m["s_norm_db"] for m in res_ov["ue_metrics"]]

        self.assertGreater(float(np.mean(gains_wm)), float(np.mean(gains_cb)))
        self.assertGreater(float(np.min(gains_wm)), float(np.min(gains_cb)))
        self.assertGreater(float(np.mean(gains_ov)), float(np.mean(gains_cb)))
        self.assertGreater(float(np.min(gains_ov)), float(np.min(gains_cb)))


class TestVNAWorkerAndTransforms(unittest.TestCase):
    """Pruebas de transformaciones de parámetros S y adquisición DEMO."""

    def test_transform_sparams_domains_and_windows(self) -> None:
        n_pts = 256
        freqs_ghz = np.linspace(F_START / 1e9, F_STOP / 1e9, n_pts)
        rng = np.random.default_rng(42)
        sparams = (
            rng.normal(size=(6, n_pts)) + 1j * rng.normal(size=(6, n_pts))
        ).astype(np.complex64)

        domains = ("freq_ghz", "td_ns", "td_m")
        windows = ("hann", "hamming", "blackman", "rect")
        for dom in domains:
            for win in windows:
                with self.subTest(domain=dom, window=win):
                    x_axis, mag_db = transform_sparams(
                        freqs_ghz=freqs_ghz,
                        sparams=sparams,
                        domain=dom,
                        window_name=win,
                    )
                    self.assertEqual(x_axis.shape, (n_pts,))
                    self.assertEqual(mag_db.shape, (6, n_pts))
                    self.assertTrue(np.all(np.isfinite(x_axis)))
                    self.assertTrue(np.all(np.isfinite(mag_db)))

    def test_vna_worker_demo_lifecycle_and_uid2_mapping(self) -> None:
        worker = VNAWorker(demo_mode=True)
        worker.update_demo_scene(
            ue_metrics=[
                {"uid": 2.0, "s_norm_db": -5.0, "p_abs_db": -62.0, "d_total_m": 3.0},
            ],
            freq_ghz=28.0,
        )
        worker.start(demo_mode=True)
        frame = None
        try:
            deadline = time.perf_counter() + 3.0
            while time.perf_counter() < deadline:
                frame, _status, err, _label = worker.poll_latest()
                self.assertEqual(err, "")
                if frame is not None:
                    break
                time.sleep(0.05)

            self.assertIsNotNone(frame, "VNAWorker DEMO no produjo ningún frame a tiempo.")
            sparams = frame["sparams"]
            self.assertEqual(sparams.shape, (6, POINTS_DEMO))
            self.assertTrue(np.all(np.isfinite(sparams)))

            # Con solo uid=2 activo, el canal UE 2 (S31, idx 1) debe superar al canal UE 1 inactivo (S21, idx 0)
            p_ue1_db = float(20.0 * np.log10(np.mean(np.abs(sparams[0])) + 1e-12))
            p_ue2_db = float(20.0 * np.log10(np.mean(np.abs(sparams[1])) + 1e-12))
            self.assertGreater(
                p_ue2_db,
                p_ue1_db + 15.0,
                f"Se esperaba S31 (UE2={p_ue2_db:.1f} dB) >> S21 (UE1={p_ue1_db:.1f} dB)",
            )
        finally:
            worker.stop()

        self.assertIsNone(worker._thread)


if __name__ == "__main__":
    unittest.main()
