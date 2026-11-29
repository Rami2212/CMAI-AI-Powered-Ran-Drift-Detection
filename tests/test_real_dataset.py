import io
from pathlib import Path
import tempfile
import unittest
import zipfile

import pandas as pd

from cmai.real_dataset import aggregate_member, MAPPING


class RealDatasetTests(unittest.TestCase):
    def source(self):
        times = pd.date_range("2025-01-01", periods=8, freq="15min")
        data = pd.DataFrame({"Base station": "Site 001", "Sector": "1", "Timestamp": times})
        for column in MAPPING.values():
            data[column] = [1., 2., 3., 4., 5., 6., 7., 8.]
        return data

    def aggregate(self, data, root):
        buffer = io.BytesIO()
        member = "Dataset_03/Baseband_02/Dataset_03_LTE_700.csv"
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr(member, data.to_csv(index=False))
        buffer.seek(0)
        with zipfile.ZipFile(buffer) as archive:
            report = aggregate_member(archive, member, root / "hourly.csv")
        return pd.read_csv(root / "hourly.csv"), report

    def test_real_schema_aggregation_and_missingness(self):
        with tempfile.TemporaryDirectory(dir="data") as tmp:
            data = self.source()
            data.loc[4, "4G data volume DL"] = None
            hourly, report = self.aggregate(data, Path(tmp))
            self.assertEqual(len(hourly), 2)
            self.assertEqual(hourly.iloc[0].cell_id, "Baseband_02|LTE_700|Site 001|sector=1")
            self.assertEqual(hourly.iloc[0].dl_data_volume, 10)
            self.assertEqual(hourly.iloc[0].cqi_rank1, 2.5)
            self.assertTrue(pd.isna(hourly.iloc[1].dl_data_volume))
            self.assertEqual(report["raw_rows"], 8)

    def test_duplicate_source_slots_rejected(self):
        with tempfile.TemporaryDirectory(dir="data") as tmp:
            data = self.source()
            data = pd.concat([data, data.iloc[:1]])
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                self.aggregate(data, Path(tmp))
