from pathlib import Path
import tempfile
import unittest
import pandas as pd
from cmai.prepare import demo, prepare, read_config

class PreparationTests(unittest.TestCase):
    def test_pipeline_and_no_future_leakage(self):
        cfg = read_config('configs/preparation.json')
        with tempfile.TemporaryDirectory(dir="data") as tmp:
            root = Path(tmp)
            source = root / 'raw.csv'
            demo(source)
            raw = pd.read_csv(source)
            mask = raw.cell_id.eq('cell_000') & raw.timestamp.str.startswith('2026-02-19 00:')
            raw.loc[mask, 'cqi'] = None
            raw = raw.loc[~(raw.cell_id.eq('cell_000') & raw.timestamp.str.startswith('2026-01-02 00:'))]
            raw = pd.concat([raw, raw.iloc[:1]])
            raw.to_csv(source, index=False)
            report = prepare([source], cfg, root / 'prepared')
            self.assertEqual(report['splits'], {'baseline': 3528, 'validation': 1008, 'test': 1512})
            self.assertEqual(report['exact_duplicates'], 1)
            val = pd.read_parquet(root / 'prepared/validation.parquet')
            self.assertTrue(pd.isna(val.loc[val.cell_id.eq('cell_000')].iloc[0].cqi))
            baseline = pd.read_parquet(root / 'prepared/baseline.parquet')
            row = baseline.loc[baseline.cell_id.eq('cell_000') & baseline.timestamp.eq(pd.Timestamp('2026-01-02', tz='UTC'))].iloc[0]
            self.assertTrue(row.cqi__imputed)
            expected = raw.loc[raw.cell_id.eq('cell_001')].iloc[:4].dl_data_volume.sum()
            self.assertAlmostEqual(baseline.loc[baseline.cell_id.eq('cell_001')].iloc[0].dl_data_volume, expected)
            raw.loc[raw.timestamp.ge('2026-02-19'), 'cqi'] = -999
            raw.to_csv(source, index=False)
            second = prepare([source], cfg, root / 'second')
            self.assertEqual(report['selected_cells'], second['selected_cells'])
            pd.testing.assert_frame_equal(baseline, pd.read_parquet(root / 'second/baseline.parquet'))
            with self.assertRaisesRegex(ValueError, 'empty'):
                prepare([source], cfg, root / 'prepared')

    def test_conflicting_duplicates(self):
        cfg = read_config('configs/preparation.json')
        with tempfile.TemporaryDirectory(dir="data") as tmp:
            source = Path(tmp) / 'raw.csv'
            demo(source)
            raw = pd.read_csv(source)
            extra = raw.iloc[:1].copy()
            extra['cqi'] = 1
            pd.concat([raw, extra]).to_csv(source, index=False)
            with self.assertRaisesRegex(ValueError, 'Conflicting'):
                prepare([source], cfg, Path(tmp) / 'out')

if __name__ == '__main__':
    unittest.main()

