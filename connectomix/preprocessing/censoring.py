"""Temporal censoring for motion artifacts and condition selection."""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import pandas as pd

from connectomix.utils.exceptions import PreprocessingError
from connectomix.preprocessing.condition_masking import ConditionMasker, load_events_file


def find_events_file(
    func_path: Path,
    layout,
    logger: Optional[logging.Logger] = None,
) -> Optional[Path]:
    """Find BIDS events file matching a functional file.
    
    Args:
        func_path: Path to functional file
        layout: BIDSLayout object
        logger: Optional logger instance
    
    Returns:
        Path to events file or None if not found
    """
    _logger = logger or logging.getLogger(__name__)
    
    func_path = Path(func_path)
    
    try:
        # Parse entities from functional filename
        from connectomix.core.participant import _extract_entities_from_path
        entities = _extract_entities_from_path(func_path)
        
        # Query for events file matching this task
        query = {
            'extension': 'tsv',
            'suffix': 'events',
            'scope': 'raw',
        }
        
        if 'task' in entities:
            query['task'] = entities['task']
        
        # Try with subject first
        if 'sub' in entities:
            query['subject'] = entities['sub']
            events_list = layout.get(**query)
            if events_list:
                return Path(events_list[0].path)
        
        # Try without subject (dataset-wide events file)
        query.pop('subject', None)
        events_list = layout.get(**query)
        if events_list:
            return Path(events_list[0].path)
        
        if _logger:
            _logger.debug(f"No events file found for {func_path.name}")
        return None
    
    except Exception as e:
        if _logger:
            _logger.warning(f"Error finding events file: {e}")
        return None


def load_sample_mask(func_path: Path) -> np.ndarray:
    """Load the original-time mask of a desc-censored BOLD file.
    
    A censored series contains only the retained volumes. The mask written by
    fmridenoiser gives their position in the original acquisition.
    
    Args:
        func_path: Path to a desc-censored BOLD file
    
    Returns:
        Boolean array, one value per original volume (True: retained)
    
    Raises:
        PreprocessingError: If the mask is missing or does not match the image
    """
    func_path = Path(func_path)
    sidecar = func_path.with_name(func_path.name.replace(".nii.gz", ".json"))
    metadata = json.loads(sidecar.read_text()) if sidecar.exists() else {}
    mask_path = func_path.parent / metadata["SampleMask"] if metadata.get("SampleMask") else None
    
    if mask_path is None or not mask_path.exists():
        raise PreprocessingError(
            f"No sample mask found for {func_path.name}. Selecting conditions or volumes in a "
            f"censored series requires the original timing of its volumes. Run a recent version "
            f"of fmridenoiser (1.1.0 or later) again to get it."
        )
    
    keep = pd.read_csv(mask_path, sep="\t")["keep"].to_numpy().astype(bool)
    n_volumes = nib.load(func_path).shape[-1]
    if keep.sum() != n_volumes:
        raise PreprocessingError(
            f"Sample mask {mask_path.name} retains {keep.sum()} volumes, "
            f"but {func_path.name} has {n_volumes}."
        )
    return keep


class TemporalCensor:
    """Manage temporal censoring for motion artifacts and condition selection.
    
    Creates boolean masks that select volumes to include/exclude in connectivity
    computation based on motion thresholds, condition selection, or custom masks.
    
    Attributes:
        mask: Boolean array indicating which volumes to keep
        condition_masks: Dict of condition-specific masks
        censoring_log: Log of censoring decisions per volume
    """
    
    def __init__(
        self,
        config,
        n_volumes: int,
        tr: float,
        logger: Optional[logging.Logger] = None,
        sample_mask: Optional[np.ndarray] = None,
    ):
        """Initialize temporal censor.
        
        Args:
            config: Temporal censoring configuration
            n_volumes: Number of volumes in the original acquisition
            tr: Repetition time in seconds
            logger: Optional logger instance
            sample_mask: For an already censored image, boolean array of length
                n_volumes telling which original volumes it contains
        """
        self.config = config
        self.n_volumes = n_volumes
        self.tr = tr
        self._logger = logger or logging.getLogger(__name__)
        
        self.sample_mask = sample_mask
        self.mask = np.ones(n_volumes, dtype=bool) if sample_mask is None else sample_mask.copy()
        self.condition_masks: Dict[str, np.ndarray] = {}
        self.censoring_log: Dict[int, List[str]] = {}
        
        # Initialize censoring log
        for i in range(n_volumes):
            self.censoring_log[i] = []
    
    def apply_initial_drop(self, n_volumes: Optional[int] = None) -> None:
        """Drop initial volumes (dummy scans).
        
        Args:
            n_volumes: Number of volumes to drop (from config if None)
        """
        if n_volumes is None:
            n_volumes = self.config.drop_initial_volumes
        
        if n_volumes <= 0:
            return
        
        if n_volumes >= self.n_volumes:
            self._logger.warning(
                f"Requested to drop {n_volumes} volumes but only have {self.n_volumes}"
            )
            n_volumes = self.n_volumes - 1
        
        # Mark first n_volumes as censored
        self.mask[:n_volumes] = False
        for i in range(min(n_volumes, self.n_volumes)):
            self.censoring_log[i].append("initial_drop")
        
        self._logger.info(f"Dropped {n_volumes} initial volumes")
    
    def apply_condition_selection(
        self,
        events_df: pd.DataFrame,
        conditions: Optional[List[str]] = None,
        masking_config: Optional[object] = None,
    ) -> None:
        """Select volumes belonging to specific experimental conditions.
        
        Args:
            events_df: BIDS events DataFrame
            conditions: List of condition names to select (all if None)
            masking_config: ConditionMaskingConfig instance (optional, for transition_buffer)
        """
        if conditions is None or len(conditions) == 0:
            return
        
        # Use ConditionMasker to create condition-specific masks
        # masking_config should be used if provided, otherwise fall back to self.config
        config_for_masker = masking_config if masking_config is not None else self.config
        masker = ConditionMasker(config_for_masker, self.n_volumes, self.tr, self._logger)
        masker.apply_condition_selection(events_df, conditions)
        
        self.condition_masks = masker.condition_masks
        if self.sample_mask is not None:
            self.condition_masks = {
                name: mask & self.sample_mask for name, mask in self.condition_masks.items()
            }
        self._logger.info(f"Created condition masks for: {list(self.condition_masks.keys())}")
    
    def get_censoring_entity(self) -> Optional[str]:
        """Get BIDS entity string representing censoring applied.
        
        Returns:
            None (motion censoring not applicable in connectomix)
        """
        # Motion censoring is handled upstream by fmridenoiser
        return None
    
    def apply_custom_mask(self, mask_file: Optional[Path]) -> None:
        """Apply custom censoring mask from file.
        
        Args:
            mask_file: Path to numpy or nifti mask file (optional)
        """
        if not mask_file:
            return
        
        mask_file = Path(mask_file)
        if not mask_file.exists():
            self._logger.warning(f"Custom mask file not found: {mask_file}")
            return
        
        try:
            if mask_file.suffix == '.npy':
                custom_mask = np.load(mask_file)
            else:
                # Assume nifti
                import nibabel as nib
                custom_img = nib.load(mask_file)
                custom_mask = custom_img.get_fdata() > 0
            
            if len(custom_mask) != self.n_volumes:
                self._logger.warning(
                    f"Custom mask has {len(custom_mask)} volumes but data has "
                    f"{self.n_volumes} volumes. Skipping."
                )
                return
            
            self.mask &= custom_mask
            self._logger.info(f"Applied custom mask from: {mask_file.name}")
        except Exception as e:
            self._logger.warning(f"Failed to load custom mask: {e}")
    
    def validate(self) -> None:
        """Validate that enough volumes remain after censoring."""
        n_kept = np.sum(self.mask)
        min_required = 10  # Arbitrary minimum for connectivity estimation
        
        if n_kept < min_required:
            self._logger.warning(
                f"Only {n_kept} volume(s) remain after censoring "
                f"(minimum recommended: {min_required})"
            )
    
    def apply_to_image(
        self,
        img: nib.Nifti1Image,
        condition: Optional[str] = None,
    ) -> nib.Nifti1Image:
        """Apply censoring mask to functional image data.
        
        Args:
            img: Functional image
            condition: Specific condition to apply (uses condition_masks if provided)
        
        Returns:
            Masked image with censored volumes removed
        """
        data = img.get_fdata()
        
        # Get appropriate mask
        if condition and condition in self.condition_masks:
            mask = self.condition_masks[condition]
        else:
            mask = self.mask
        
        # Masks are in original time: keep only the volumes present in the image
        if self.sample_mask is not None:
            mask = mask[self.sample_mask]
        
        # Apply mask to 4D data
        if len(data.shape) == 4:
            masked_data = data[..., mask]
        else:
            masked_data = data
        
        # Create new image with masked data
        masked_img = nib.Nifti1Image(masked_data, img.affine, img.header)
        return masked_img
    
    def get_summary(self) -> Dict[str, any]:
        """Get summary of censoring applied.
        
        Returns:
            Dictionary with censoring statistics and condition information
        """
        # If conditions are selected, use the UNION of condition masks for visualization
        # Otherwise use the global mask
        if self.condition_masks:
            # Calculate combined mask (union of all condition masks)
            display_mask = np.zeros(self.n_volumes, dtype=bool)
            for cond_mask in self.condition_masks.values():
                display_mask |= cond_mask
        else:
            # Use global mask (no conditions selected)
            display_mask = self.mask.copy()
        
        n_kept = np.sum(display_mask)
        n_censored = self.n_volumes - n_kept
        fraction_kept = n_kept / self.n_volumes if self.n_volumes > 0 else 0.0
        
        summary = {
            'enabled': True,
            'mask': display_mask.tolist(),  # Mask for visualization (union of conditions or global)
            'n_original': self.n_volumes,
            'n_retained': int(n_kept),
            'n_censored': int(n_censored),
            'fraction_retained': float(fraction_kept),
            'duration_retained_sec': float(n_kept * self.tr),
            'duration_censored_sec': float(n_censored * self.tr),
        }
        
        # Add condition information if present
        if self.condition_masks:
            summary['conditions'] = {
                condition: {
                    'n_volumes': int(np.sum(mask)),
                    'duration_sec': float(np.sum(mask) * self.tr),
                    'mask': mask.tolist(),  # Include per-condition mask for reports
                }
                for condition, mask in self.condition_masks.items()
            }
        
        return summary
