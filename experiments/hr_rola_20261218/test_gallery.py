"""Synthetic, offline tests for gallery.py. Run with python3 -B test_gallery.py."""

import csv
import hashlib
import json
from pathlib import Path
import re
import tempfile
import unittest

from PIL import Image

import gallery


class GalleryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "views").mkdir()
        self.rows = []
        samples = ["0_img", "1_img", "4_img", "10_img", "mean"]
        modes = ["sdpa", "da15"] + [f"w{i}" for i in range(1, 10)]
        for i, sample in enumerate(samples):
            baseline = 40 + (i if sample != "mean" else 1.5)
            for j, mode in enumerate(modes):
                total = baseline - j
                self.rows.append([sample, mode, total, total - 1, baseline / total, "</script>"])
                if sample != "mean":
                    image = Image.new("RGB", (24, 8))
                    for view in range(3):
                        image.paste((i, j, view), (8 * view, 0, 8 * (view + 1), 8))
                    image.save(self.root / "views" / f"{sample}-{mode}.png")
        self.write_csv()
        self.sheet = self.root / "views" / "10_img-w9.png"

    def write_csv(self):
        with (self.root / "summary.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(["sample", "mode", "total_s", "hr_s", "speedup", "ignored"])
            writer.writerows(reversed(self.rows))

    def test_all_bindings(self):
        originals = {p: p.read_bytes() for p in (self.root / "views").iterdir()}
        page = gallery.build(self.root)
        self.assertEqual(page, self.root / "index.html")
        html = page.read_text(encoding="utf-8")
        self.assertNotIn("https://", html)
        self.assertNotIn("http://", html)
        self.assertNotIn("</script></script>", html)
        data = json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', html)[1])
        self.assertEqual(data["samples"], ["0_img", "1_img", "4_img", "10_img"])
        self.assertEqual(data["modes"], [row[1] for row in self.rows[:11]])
        self.assertEqual(data["angles"], [25, 115, 215])
        self.assertEqual(data["side"], 8)
        for index, (sample, mode, total, hr, speed, _) in enumerate(self.rows):
            row = data["results"][sample][mode]
            self.assertEqual((row["total_s"], row["hr_s"], row["speedup"]), (total, hr, speed))
            if sample == "mean":
                self.assertNotIn("source", row)
                continue
            path = self.root / row["source"]
            self.assertEqual(path.read_bytes(), originals[path])
            with Image.open(path) as image:
                for view in range(3):
                    self.assertEqual(image.getpixel((8 * view + 4, 4)), (*divmod(index, 11), view))

    def test_missing_sheet(self):
        self.sheet.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "10_img-w9.png"):
            gallery.build(self.root)
        self.assertFalse((self.root / "index.html").exists())

    def test_invalid_sheet(self):
        for color, size in [("RGB", (25, 8)), ("RGB", (27, 9)), ("L", (24, 8))]:
            with self.subTest(color=color, size=size):
                Image.new(color, size).save(self.sheet)
                with self.assertRaisesRegex(ValueError, "10_img-w9.png"):
                    gallery.build(self.root)

    def test_bad_timing(self):
        self.rows.append(self.rows[0])
        self.write_csv()
        with self.assertRaisesRegex(ValueError, "重复计时"):
            gallery.build(self.root)
        self.rows.pop()
        self.rows[-1][4] = "NaN"
        self.write_csv()
        with self.assertRaisesRegex(ValueError, "speedup"):
            gallery.build(self.root)
        self.rows.pop()
        self.write_csv()
        with self.assertRaisesRegex(ValueError, "mean.*w9"):
            gallery.build(self.root)

    def test_inconsistent_speedup_stage_and_mean(self):
        for idx, field, value, kind in ((0, 4, 99, "加速比"), (1, 3, 100, "采样耗时"),
                                        (-1, 3, 5, "四图平均")):
            with self.subTest(kind=kind):
                before = self.rows[idx][field]
                self.rows[idx][field] = value
                self.write_csv()
                with self.assertRaisesRegex(ValueError, kind):
                    gallery.build(self.root)
                self.rows[idx][field] = before

    def test_secondary_gallery(self):
        import shutil
        (self.root / "xyz").mkdir()
        shutil.copytree(self.root / "views", self.root / "xyz" / "views")
        shutil.copyfile(self.root / "summary.csv", self.root / "xyz" / "summary.csv")
        page = gallery.build(self.root, compare_xyz=True)
        data = json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>',
                                    page.read_text())[1])
        self.assertEqual(data["xyz"]["4_img"]["w1"]["source"], "xyz/views/4_img-w1.png")
        self.assertEqual(data["results"]["4_img"]["w1"]["source"], "views/4_img-w1.png")

    def add_orbits(self):
        atlas = self.root / "orbit"
        atlas.mkdir()
        for s in gallery.SAMPLES:
            camera = dict(sample=s, center=[0.,0.,0.], extent=1., elevation=13)
            data = dict(**camera, side=8, sheets={}, angles=gallery.ORBIT)
            main = dict(**camera, renders={})
            for j, m in enumerate(gallery.MODES):
                im = Image.new("RGB", (48,48))
                for k in range(36):
                    x, y = 8*(k%6), 8*(k//6)
                    im.paste((j,k*6,150), (x,y,x+8,y+8))
                path = atlas / f"{s}-{m}.webp"
                im.save(path,lossless=True)
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                main["renders"][m] = dict(mesh_sha256=f"{j:064x}")
                data["sheets"][m] = dict(mesh_sha256=f"{j:064x}", webp_sha256=digest)
            (atlas/f"{s}.json").write_text(json.dumps(data))
            (self.root/"views"/f"{s}.json").write_text(json.dumps(main))

    def test_orbit_bindings(self):
        self.add_orbits()
        data = gallery.read_results(self.root)
        self.assertEqual(data["results"]["1_img"]["w6"]["orbit"], "orbit/1_img-w6.webp")
        source=self.root/"orbit"/"4_img-w2.webp"
        source.write_bytes((self.root/"orbit"/"4_img-w5.webp").read_bytes())
        with self.assertRaisesRegex(ValueError, "4_img/w2"):
            gallery.read_results(self.root)

    def test_offline_package_only_contains_viewer_files(self):
        from pack_gallery import pack
        from zipfile import ZipFile
        self.add_orbits()
        (self.root/'run.log').write_text('not part of the viewer')
        gallery.build(self.root)
        archive=self.root/'viewer.zip'
        pack(self.root,archive)
        with ZipFile(archive) as z:
            self.assertNotIn('run.log',z.namelist())
            self.assertEqual(z.read('views/10_img-w9.png'),self.sheet.read_bytes())
            self.assertIn('orbit/1_img-w5.webp',z.namelist())
            self.assertIsNone(z.testzip())
        self.rows[0][2]+=1
        self.write_csv()
        with self.assertRaisesRegex(ValueError,'out of sync'):
            pack(self.root,archive)

    def test_subpixel_angles_must_match_the_atlas(self):
        self.add_orbits()
        # One truly background-only tile at 15 degrees. Normal image checks
        # cannot establish why it is blank, so require the raster record too.
        cam=self.root/'views/4_img.json'
        camera=json.loads(cam.read_text())
        camera['background']=[243,246,249]
        cam.write_text(json.dumps(camera))
        meta=self.root/'orbit/4_img.json'
        record=json.loads(meta.read_text())
        path=self.root/'orbit/4_img-w6.webp'
        with Image.open(path) as sheet:
            image=sheet.copy()
        image.paste(tuple(camera['background']),(8,0,16,8))
        image.save(path,lossless=True)
        spec=record['sheets']['w6']
        spec['webp_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        meta.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError,'15°'):
            gallery.read_results(self.root)
        spec['subpixel_misses']={'15':.019}
        meta.write_text(json.dumps(record))
        self.assertEqual(gallery.read_results(self.root)['results']['4_img']['w6']['orbitMisses'],[15])
        spec['subpixel_misses']={'15':1.5}
        meta.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError,'亚像素'):
            gallery.read_results(self.root)


if __name__ == "__main__":
    unittest.main()
