from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from scripts.run_final_cartography import (
    Job, _render_identity, _panel_source_jobs, can_resume, catalog_rows, climate_jobs, make_panel_specs,
    select_families, stable_digest, unique_product_ids,
)


def _multiband(path: Path) -> None:
    profile = {"driver": "GTiff", "width": 4, "height": 3, "count": 6,
               "dtype": "float32", "crs": "EPSG:6368", "transform": from_origin(0, 45, 15, 15),
               "nodata": -9999}
    with rasterio.open(path, "w", **profile) as dst:
        for i, period in enumerate((2, 5, 10, 25, 50, 100), 1):
            dst.write(np.full((3, 4), period, dtype="float32"), i)
            dst.set_band_description(i, f"IPH_P1_T{period}")


class BatchCartographyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=r"C:\Doctorado-DCAG\inventario")
        self.tmp_path = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_family_selection_and_rejects_unknown(self):
        self.assertEqual(select_families(["ssp", "physical", "ssp"]), ("ssp", "physical"))
        with self.assertRaises(ValueError):
            select_families(["made_up"])

    def test_manifest_combinations_select_return_period_bands(self):
        path = self.tmp_path / "IPH_P1_SSP119_historico_1981_2010_idw.tif"
        _multiband(path)
        manifest = {"scenarios_detected_dynamically": ["SSP119"],
                    "return_periods_years": [2, 5, 10, 25, 50, 100],
                    "files": {"return_level_multiband_rasters": [],
                              "IPH_multiband_rasters": [str(path)]}}
        jobs = climate_jobs(manifest, root=self.tmp_path)
        selected = [j for j in jobs if j.source == str(path)]
        self.assertEqual(len(selected), 6)
        self.assertEqual([(j.return_period, j.band) for j in selected],
                         list(zip((2, 5, 10, 25, 50, 100), range(1, 7))))
        self.assertTrue(all(f"T{j.return_period}" in j.title for j in selected))
        unique_product_ids(jobs)

    def test_duplicate_ids_are_rejected(self):
        job = Job("same", "ssp", "raster.tif", 1, "T2", "rain", "mm")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            unique_product_ids([job, job])

    def test_manifest_backed_resume_requires_identity_and_file(self):
        job = Job("id", "ssp", "r.tif", 6, "SSP585 T100", "IPH", "0–1", vmin=0, vmax=1)
        render = _render_identity(job)
        output = self.tmp_path / "map.png"
        record = {"status": "complete", "identity_sha256": stable_digest(job.source, job.band, render)}
        self.assertFalse(can_resume(record, job, output))
        output.write_bytes(b"png")
        self.assertTrue(can_resume(record, job, output))
        changed = Job("id", "ssp", "r.tif", 1, "SSP585 T100", "IPH", "0–1", vmin=0, vmax=1)
        self.assertFalse(can_resume(record, changed, output))

    def test_catalog_carries_sources_band_and_unavailable_reason(self):
        job = Job("id", "ssp", "source.tif", 6, "SSP585 T100", "IPH", "0–1",
                  scenario="SSP585", window="2051–2080", return_period=100)
        rows = catalog_rows([{"job": job.__dict__, "status": "unavailable", "reason": "missing"}],
                            "Villa de Álvarez")
        self.assertEqual(rows[0]["source_raster"], "source.tif")
        self.assertEqual(rows[0]["band"], 6)
        self.assertEqual(rows[0]["scenario"], "SSP585")
        self.assertEqual(rows[0]["reason"], "missing")

    def test_panel_plans_require_complete_ssp_groups(self):
        jobs = [Job(f"s{i}", "ssp", f"{i}.tif", 1, f"SSP{i}", "IPH", "0–1",
                    scenario=f"SSP{i}", return_period=100, panel_group="ssp.window.T100.iph")
                for i in range(6)]
        self.assertFalse(any(panel_id == "ssp.window.T100.iph"
                             for panel_id, *_ in make_panel_specs(jobs)))

    def test_supplemental_q95_views_do_not_duplicate_comparison_members(self):
        main = Job("ssp.main", "ssp", "main.tif", 1, "P", "Precipitación extrema", "mm",
                   scenario="SSP119", return_period=25, representation="continuous")
        q95 = Job("ssp.q95", "ssp", "q95.tif", 1, "P q95", "Precipitación extrema", "mm",
                  scenario="SSP119", return_period=25, representation="complementary_visual_clip")
        self.assertEqual([main], _panel_source_jobs([main, q95]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
