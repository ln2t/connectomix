import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pandas as pd

from connectomix.config.defaults import ConditionMaskingConfig
from connectomix.io.bids import create_bids_layout, query_participant_files
from connectomix.preprocessing.censoring import TemporalCensor, load_sample_mask
from connectomix.utils.exceptions import PreprocessingError

KEEP = np.array([1, 1, 0, 1, 0, 1, 1, 1], dtype=bool)
PREFIX = "sub-01_task-rest_space-MNI_denoise-scrubbing5"


class CensoredInputTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.func = self.root / "sub-01" / "func"
        self.func.mkdir(parents=True)
        (self.root / "dataset_description.json").write_text(json.dumps({
            "Name": "test", "BIDSVersion": "1.9.0", "DatasetType": "derivative",
            "GeneratedBy": [{"Name": "fmridenoiser"}],
        }))

    def write(self, name: str, n_volumes: int, **metadata) -> Path:
        path = self.func / f"{name}_bold.nii.gz"
        data = np.tile(np.arange(n_volumes, dtype="f4"), (2, 2, 2, 1))
        nib.save(nib.Nifti1Image(data, np.eye(4)), path)
        path.with_name(f"{name}_bold.json").write_text(json.dumps({"RepetitionTime": 2.0, **metadata}))
        return path

    def found(self):
        layout = create_bids_layout(self.root)
        return sorted(Path(p).name for p in query_participant_files(layout, {"subject": "01"})["func"])

    def test_censored_file_alone_is_found(self) -> None:
        path = self.write(f"{PREFIX}_censoring-fd05_desc-censored", 6)
        self.assertEqual(self.found(), [path.name])

    def test_full_series_of_old_fmridenoiser_is_ignored(self) -> None:
        censored = self.write(f"{PREFIX}_censoring-fd05_desc-censored", 6)
        self.write(f"{PREFIX}_desc-denoised", 8)
        other = self.write("sub-01_task-rest_space-MNI_denoise-simpleGSR_desc-denoised", 8)
        self.assertEqual(self.found(), sorted([censored.name, other.name]))

    def test_separate_uncensored_run_is_kept(self) -> None:
        censored = self.write(f"{PREFIX}_censoring-fd05_desc-censored", 6)
        full = self.write(f"{PREFIX}_desc-denoised", 8, Representation="full_length")
        self.assertEqual(self.found(), sorted([censored.name, full.name]))

    def test_conditions_use_original_timing(self) -> None:
        name = f"{PREFIX}_censoring-fd05_desc-censored"
        path = self.write(name, int(KEEP.sum()), SampleMask="mask.tsv")
        img = nib.Nifti1Image(np.flatnonzero(KEEP).astype("f4")[None, None, None], np.eye(4))
        nib.save(img, path)
        pd.DataFrame({"original_index": range(8), "keep": KEEP.astype(int)}).to_csv(
            self.func / "mask.tsv", sep="\t", index=False)
        events = pd.DataFrame({"onset": [6.0], "duration": [6.0], "trial_type": ["face"]})
        censor = TemporalCensor(SimpleNamespace(), 8, 2.0, sample_mask=load_sample_mask(path))
        censor.apply_condition_selection(events, ["face"], ConditionMaskingConfig())
        # Volumes 3, 4 and 5 belong to the condition, and volume 4 was censored
        kept = censor.apply_to_image(img, condition="face").get_fdata().ravel()
        self.assertEqual(kept.tolist(), [3, 5])

    def test_missing_or_wrong_sample_mask_is_refused(self) -> None:
        path = self.write(f"{PREFIX}_censoring-fd05_desc-censored", 6)
        with self.assertRaises(PreprocessingError):
            load_sample_mask(path)
        path = self.write(f"{PREFIX}_censoring-fd05_desc-censored", 7, SampleMask="mask.tsv")
        pd.DataFrame({"keep": KEEP.astype(int)}).to_csv(self.func / "mask.tsv", sep="\t", index=False)
        with self.assertRaises(PreprocessingError):
            load_sample_mask(path)


if __name__ == "__main__":
    unittest.main()
