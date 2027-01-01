"""Participant-level pipeline orchestration.

This module orchestrates the complete participant-level analysis workflow,
coordinating file discovery, preprocessing, and connectivity computation.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
import os
import json
import glob

from connectomix.config.defaults import ParticipantConfig
from connectomix.config.loader import save_config
from connectomix.io.bids import create_bids_layout, build_bids_path, query_participant_files
from connectomix.io.paths import create_dataset_description
from connectomix.io.readers import load_seeds_file, parse_inline_seeds, get_repetition_time
from connectomix.preprocessing.canica import run_canica_atlas
from connectomix.preprocessing.censoring import (
    TemporalCensor,
    load_sample_mask,
    load_events_file,
    find_events_file,
)
from connectomix.connectivity.seed_to_voxel import compute_seed_to_voxel
from connectomix.connectivity.roi_to_voxel import compute_roi_to_voxel
from connectomix.connectivity.seed_to_seed import compute_seed_to_seed
from connectomix.connectivity.roi_to_roi import compute_roi_to_roi, compute_roi_to_roi_all_measures
from connectomix.utils.exceptions import BIDSError, ConnectomixError, PreprocessingError
from connectomix.utils.logging import timer, log_section
from connectomix.utils.reports import ParticipantReportGenerator
from connectomix.utils.matrix import CONNECTIVITY_KINDS
from connectomix.core.version import __version__


def run_participant_pipeline(
    bids_dir: Path,
    output_dir: Path,
    config: ParticipantConfig,
    derivatives: Optional[Dict[str, Path]] = None,
    logger: Optional[logging.Logger] = None,
) -> Dict[str, List[Path]]:
    """Run the complete participant-level analysis pipeline.
    
    This function orchestrates:
    1. BIDS layout creation and file discovery
    2. Temporal censoring (if enabled)
    3. CanICA atlas generation (if method=roiToRoi and atlas=canica)
    4. Connectivity computation (one of four methods)
    5. Output saving with BIDS-compliant names and JSON sidecars
    
    Note: Geometric consistency checking and resampling are now handled
    by the upstream denoising tool (fmridenoiser), not by connectomix.
    
    Args:
        bids_dir: Path to BIDS dataset root.
        output_dir: Path for output derivatives.
        config: ParticipantConfig instance with analysis parameters.
        derivatives: Optional dict mapping derivative names to paths.
            If None, looks for fmridenoiser or fmriprep in standard location.
        logger: Logger instance. If None, creates one.
    
    Returns:
        Dictionary with keys mapping to lists of output file paths:
            - 'connectivity': List of connectivity output files
            - 'denoised': List of denoised functional images
    
    Raises:
        BIDSError: If BIDS dataset or derivatives are invalid.
        ConnectomixError: If pipeline fails.
    
    Example:
        >>> from connectomix.config.defaults import ParticipantConfig
        >>> config = ParticipantConfig(
        ...     subject=["01", "02"],
        ...     tasks=["rest"],
        ...     method="roiToRoi",
        ...     atlas="schaefer2018n100"
        ... )
        >>> outputs = run_participant_pipeline(
        ...     Path("/data/bids"),
        ...     Path("/data/output"),
        ...     config
        ... )
    """
    if logger is None:
        logger = logging.getLogger(__name__)
    
    # Validate configuration
    config.validate()
    
    outputs = {
        'connectivity': [],
        'denoised': [],
    }
    
    with timer(logger, "Participant-level analysis"):
        # === Step 1: Setup ===
        log_section(logger, "Setup")
        
        # Create output directory and dataset description
        output_dir.mkdir(parents=True, exist_ok=True)
        create_dataset_description(output_dir, __version__)
        
        # Backup configuration
        config_backup_dir = output_dir / "config" / "backups"
        save_config(config, config_backup_dir)
        
        # Create BIDS layout
        layout = create_bids_layout(bids_dir, derivatives, logger)
        
        # Validate condition masking requirements
        _validate_condition_masking_setup(
            config=config,
            bids_dir=bids_dir,
            layout=layout,
            logger=logger,
        )
        
        # Validate requested participant labels exist in dataset
        available_subjects = set(layout.get_subjects())
        if config.subject:
            requested_subjects = config.subject if isinstance(config.subject, list) else [config.subject]
            missing_subjects = [s for s in requested_subjects if s not in available_subjects]
            if missing_subjects:
                # Provide helpful suggestions for similar subject IDs
                suggestions = []
                for missing in missing_subjects:
                    similar = [s for s in available_subjects if missing.lower() in s.lower() or s.lower() in missing.lower()]
                    if similar:
                        suggestions.append(f"  '{missing}' - did you mean: {', '.join(sorted(similar)[:5])}?")
                    else:
                        suggestions.append(f"  '{missing}' - no similar IDs found")
                
                raise BIDSError(
                    f"Requested participant(s) not found in dataset:\n"
                    + "\n".join(suggestions) + "\n\n"
                    f"Available subjects ({len(available_subjects)} total): "
                    f"{', '.join(sorted(available_subjects)[:10])}"
                    + (f"... and {len(available_subjects) - 10} more" if len(available_subjects) > 10 else "")
                    + "\n\nNote: Specify participant labels WITHOUT the 'sub-' prefix."
                )
        
        # === Step 2: Query files ===
        log_section(logger, "File Discovery")
        
        # Build entity filter from config
        entities = _build_entity_filter(config)
        
        # Query denoised files (from fmridenoiser or fMRIPrep)
        files = query_participant_files(layout, entities, logger)
        
        n_files = len(files['func'])
        logger.info(f"Found {n_files} functional file(s) to process")
        
        if n_files == 0:
            raise BIDSError(
                "No functional files found matching the specified criteria.\n"
                "Connectomix requires either:\n"
                "  (1) fmridenoiser denoised outputs (desc-denoised_bold or desc-censored_bold), or\n"
                "  (2) fMRIPrep preprocessed outputs (desc-preproc_bold)\n"
                "Please check your BIDS entities and ensure preprocessing outputs exist."
            )
        
        # Note: Geometric consistency checking and resampling are now handled
        # by the upstream denoising tool (fmridenoiser), not by connectomix
        
        # === Step 3: Generate CanICA atlas if needed ===
        atlas_img = None
        atlas_labels = None
        atlas_coords = None
        
        if config.method == "roiToRoi" and config.atlas == "canica":
            log_section(logger, "CanICA Atlas Generation")
            
            # Use denoised images for ICA
            canica_output = output_dir / "atlas" / "canica_atlas.nii.gz"
            
            atlas_img, atlas_labels = run_canica_atlas(
                func_imgs=[nib.load(f) for f in files['func']],
                output_path=canica_output,
                n_components=config.n_components,
                threshold=config.canica_threshold,
                min_region_size=config.canica_min_region_size,
                logger=logger,
            )
            
            logger.info(f"Generated CanICA atlas with {len(atlas_labels)} regions")
            # For CanICA, compute coordinates from the generated atlas
            from nilearn.plotting import find_parcellation_cut_coords
            atlas_coords = find_parcellation_cut_coords(atlas_img)
        
        elif config.method == "roiToRoi":
            # Load standard atlas with coordinates
            atlas_img, atlas_labels, atlas_coords = _load_standard_atlas(config.atlas, logger)
        
        # === Step 4: Load seeds if needed ===
        seeds_coords = None
        seeds_names = None
        
        if config.method in ["seedToVoxel", "seedToSeed"]:
            if config.seeds_file is not None:
                # Load seeds from file
                seeds_names, seeds_coords = load_seeds_file(config.seeds_file)
                logger.info(f"Loaded {len(seeds_names)} seed(s) from {config.seeds_file}")
            elif config.seeds is not None:
                # Parse inline seeds from configuration
                seeds_names, seeds_coords = parse_inline_seeds(config.seeds)
                logger.info(f"Loaded {len(seeds_names)} seed(s) from configuration")
            else:
                raise ConnectomixError(
                    f"Either 'seeds_file' or 'seeds' is required for method '{config.method}'"
                )
        
        # === Step 5: Process each functional file ===
        log_section(logger, "Processing")
        
        for i, func_path in enumerate(files['func']):
            func_path = Path(func_path)
            denoised_func_path = func_path
            
            logger.info(f"Processing file {i+1}/{n_files}: {func_path.name}")
            
            # Extract entities from filename
            file_entities = _extract_entities_from_path(func_path)
            
            # Track all connectivity outputs for this file
            connectivity_paths = []
            
            with timer(logger, f"  Subject {file_entities.get('sub', 'unknown')}"):
                # Load the already-processed functional image from denoising tool
                denoised_img = nib.load(func_path)
                
                # Denoising histogram data is not needed since input is already denoised
                denoising_histogram_data = None
                
                # --- Apply temporal censoring if enabled ---
                censor = None
                censoring_summary = None
                
                # Extract TR from metadata (needed for GLM-based methods)
                t_r = _get_tr(func_path, denoised_img, logger)
                
                if config.temporal_censoring.enabled:
                    censor, censoring_summary = _apply_temporal_censoring(
                        denoised_img=denoised_img,
                        func_path=func_path,
                        layout=layout,
                        config=config,
                        logger=logger,
                    )
                    
                    # Add censoring entity to filenames if motion censoring is used
                    censoring_entity = censor.get_censoring_entity()
                    if censoring_entity:
                        file_entities['censoring'] = censoring_entity
                
                # --- Compute connectivity ---
                # If condition selection is enabled, compute connectivity for each condition
                connectivity_matrices_for_report = {}  # Store all matrices for report
                roi_names_for_report = None
                
                if censor and censor.condition_masks:
                    # Compute connectivity for each condition separately
                    for condition_name, condition_mask in censor.condition_masks.items():
                        n_vols = np.sum(condition_mask)
                        
                        # Warn if very few volumes, but still compute connectivity
                        # (validation warnings are already issued in censoring.py)
                        if n_vols < config.temporal_censoring.min_volumes_retained:
                            logger.warning(
                                f"⚠️ Condition '{condition_name}' has only {n_vols} volumes "
                                f"(recommended minimum: {config.temporal_censoring.min_volumes_retained}). "
                                f"Connectivity will be computed but results may be unreliable."
                            )
                        
                        # Skip only if no volumes at all
                        if n_vols == 0:
                            logger.warning(f"Skipping condition '{condition_name}': no volumes to analyze")
                            continue
                        
                        logger.info(f"Computing connectivity for condition '{condition_name}' ({n_vols} volumes)")
                        
                        # Apply censoring to get condition-specific image
                        condition_img = censor.apply_to_image(denoised_img, condition=condition_name)
                        
                        # Add condition to entities for output naming
                        condition_entities = dict(file_entities)
                        condition_entities['condition'] = condition_name
                        
                        connectivity_paths_cond, conn_matrices, roi_names = _compute_connectivity(
                            denoised_img=condition_img,
                            method=config.method,
                            output_dir=output_dir,
                            file_entities=condition_entities,
                            config=config,
                            seeds_coords=seeds_coords,
                            seeds_names=seeds_names,
                            atlas_img=atlas_img,
                            atlas_labels=atlas_labels,
                            atlas_coords=atlas_coords,
                            logger=logger,
                            t_r=t_r,
                            denoised_func_path=denoised_func_path,
                        )
                        outputs['connectivity'].extend(connectivity_paths_cond)
                        connectivity_paths.extend(connectivity_paths_cond)
                        
                        # Store matrices for report (per condition)
                        if conn_matrices:
                            for kind, matrix in conn_matrices.items():
                                connectivity_matrices_for_report[f"{condition_name}_{kind}"] = matrix
                            roi_names_for_report = roi_names
                else:
                    # No condition selection - compute connectivity on full (possibly censored) data
                    if censor:
                        # Apply global censoring (motion, initial drop)
                        denoised_img = censor.apply_to_image(denoised_img)
                    
                    connectivity_paths_single, conn_matrices, roi_names = _compute_connectivity(
                        denoised_img=denoised_img,
                        method=config.method,
                        output_dir=output_dir,
                        file_entities=file_entities,
                        config=config,
                        seeds_coords=seeds_coords,
                        seeds_names=seeds_names,
                        atlas_img=atlas_img,
                        atlas_labels=atlas_labels,
                        atlas_coords=atlas_coords,
                        logger=logger,
                        t_r=t_r,
                        denoised_func_path=denoised_func_path,
                    )
                    outputs['connectivity'].extend(connectivity_paths_single)
                    connectivity_paths = connectivity_paths_single
                    
                    # Store matrices for report
                    if conn_matrices:
                        connectivity_matrices_for_report = conn_matrices
                        roi_names_for_report = roi_names
                
                # --- Generate HTML Report ---
                # Extract condition name(s) from censoring summary for report filename
                condition_for_report = None
                if censoring_summary and censoring_summary.get('conditions'):
                    condition_names = list(censoring_summary['conditions'].keys())
                    if len(condition_names) == 1:
                        condition_for_report = condition_names[0]
                    elif len(condition_names) > 1:
                        # Multiple conditions - join with "+"
                        condition_for_report = '+'.join(sorted(condition_names))
                
                # Get censoring entity from file_entities (set earlier if FD threshold used)
                censoring_for_report = file_entities.get('censoring')
                
                _generate_participant_report(
                    file_entities=file_entities,
                    config=config,
                    output_dir=output_dir,
                    connectivity_paths=connectivity_paths,
                    atlas_labels=atlas_labels,
                    logger=logger,
                    censoring_summary=censoring_summary,
                    condition=condition_for_report,
                    censoring=censoring_for_report,
                    connectivity_matrices=connectivity_matrices_for_report,
                    roi_names=roi_names_for_report,
                    denoising_histogram_data=denoising_histogram_data,
                    seeds_names=seeds_names,
                    seeds_coords=seeds_coords,
                )
        
        # === Summary ===
        log_section(logger, "Summary")
        
        logger.info(f"Processed {n_files} functional file(s)")
        logger.info(f"Generated {len(outputs['connectivity'])} connectivity output(s)")
        logger.info(f"Outputs saved to: {output_dir}")
    
    return outputs


def _build_cli_command(
    config: ParticipantConfig,
    file_entities: Dict[str, str],
) -> str:
    """Build a complete, reproducible CLI command from the configuration.
    
    Reconstructs the exact command-line arguments needed to reproduce this
    analysis. Paths are replaced with generic placeholders to avoid exposing
    user-specific directory structures.
    
    Parameters
    ----------
    config : ParticipantConfig
        Configuration object with all analysis parameters.
    file_entities : dict
        BIDS entities (subject, session, task, run, etc.) for the current file.
    
    Returns
    -------
    str
        Complete CLI command with placeholders for paths, formatted for easy copying.
    """
    parts = ["connectomix /path/to/rawdata /path/to/derivatives participant"]
    
    # ========================================================================
    # BIDS Data Filters
    # ========================================================================
    
    # Add participant label (check both 'subject' and 'sub' keys)
    subject = file_entities.get('subject') or file_entities.get('sub')
    if subject:
        parts.append(f"--participant-label {subject}")
    
    # Add task
    task = file_entities.get('task')
    if task:
        parts.append(f"--task {task}")
    
    # Add session if present
    session = file_entities.get('session') or file_entities.get('ses')
    if session:
        parts.append(f"--session {session}")
    
    # Add run if present
    run = file_entities.get('run')
    if run:
        parts.append(f"--run {run}")
    
    # ========================================================================
    # Analysis Method and Method-Specific Arguments
    # ========================================================================
    
    # Add method
    parts.append(f"--method {config.method}")
    
    # Add method-specific parameters
    if config.method in ["seedToVoxel", "seedToSeed"]:
        # Seed-based methods
        if config.seeds_file:
            parts.append(f"--seeds-file /path/to/seeds.tsv")
        
        if config.radius != 5.0:  # Only add if non-default
            parts.append(f"--radius {config.radius}")
        
        if config.method == "seedToSeed" and config.atlas:
            parts.append(f"--atlas {config.atlas}")
    
    elif config.method == "roiToVoxel":
        # ROI-to-voxel method
        if config.roi_atlas:
            parts.append(f"--roi-atlas {config.roi_atlas}")
        
        if config.roi_masks:
            # Replace actual paths with generic placeholder
            parts.append(f"--roi-mask /path/to/roi1.nii.gz /path/to/roi2.nii.gz")
        
        if config.roi_label:
            label_str = " ".join(config.roi_label)
            parts.append(f"--roi-label {label_str}")
    
    elif config.method == "roiToRoi":
        # ROI-to-ROI method
        if config.atlas:
            parts.append(f"--atlas {config.atlas}")
    
    # ========================================================================
    # Connectivity Options
    # ========================================================================
    
    if config.connectivity_kind and config.connectivity_kind != "correlation":
        parts.append(f"--connectivity-kind {config.connectivity_kind}")
    
    # ========================================================================
    # CanICA Parameters (if using CanICA)
    # ========================================================================
    
    if config.method == "roiToRoi" and config.atlas and config.atlas.lower() == "canica":
        parts.append(f"--n-components {config.n_components}")
        
        if config.canica_threshold != 1.0:
            parts.append(f"--canica-threshold {config.canica_threshold}")
        
        if config.canica_min_region_size != 50:
            parts.append(f"--canica-min-region-size {config.canica_min_region_size}")
    
    # ========================================================================
    # Temporal Processing Options
    # ========================================================================
    
    # Temporal censoring (deprecated but kept for backward compatibility)
    if config.temporal_censoring.enabled:
        tc = config.temporal_censoring
        
        if tc.drop_initial_volumes > 0:
            parts.append(f"--drop-initial {tc.drop_initial_volumes}")
    
    # ========================================================================
    # Condition Masking (Task fMRI)
    # ========================================================================
    
    if config.condition_masking.enabled:
        cm = config.condition_masking
        
        if cm.conditions:
            conditions_str = " ".join(cm.conditions)
            parts.append(f"--conditions {conditions_str}")
        
        if cm.transition_buffer > 0:
            parts.append(f"--transition-buffer {cm.transition_buffer}")
    
    # ========================================================================
    # Output Options
    # ========================================================================
    
    if config.label:
        parts.append(f"--label {config.label}")
    
    # ========================================================================
    # Derivatives Path
    # ========================================================================
    
    if config.denoised_derivatives:
        parts.append(f"--derivatives fmridenoiser=/path/to/fmridenoiser")
    
    # Join with spaces for clean, readable display
    return " ".join(parts)


def _generate_participant_report(
    file_entities: Dict[str, str],
    config: ParticipantConfig,
    output_dir: Path,
    connectivity_paths: List[Path],
    atlas_labels: Optional[List[str]],
    logger: logging.Logger,
    censoring_summary: Optional[Dict] = None,
    condition: Optional[str] = None,
    censoring: Optional[str] = None,
    connectivity_matrices: Optional[Dict[str, np.ndarray]] = None,
    roi_names: Optional[List[str]] = None,
    denoising_histogram_data: Optional[Dict] = None,
    seeds_names: Optional[List[str]] = None,
    seeds_coords: Optional[np.ndarray] = None,
) -> Optional[Path]:
    """Generate HTML report for a participant analysis.
    
    Parameters
    ----------
    file_entities : dict
        BIDS entities for the file.
    config : ParticipantConfig
        Configuration object.
    output_dir : Path
        Output directory.
    connectivity_paths : list
        List of connectivity output paths.
    atlas_labels : list or None
        Atlas labels for ROI-based methods.
    logger : Logger
        Logger instance.
    censoring_summary : dict or None
        Summary of temporal censoring applied.
    condition : str or None
        Condition name for output filename (when --conditions is used).
    censoring : str or None
        Censoring method entity for output filename (e.g., 'fd05').
    connectivity_matrices : dict or None
        Dictionary mapping connectivity kind to matrix (for roiToRoi method).
    roi_names : list or None
        List of ROI names for connectivity matrices.
    denoising_histogram_data : dict or None
        Denoising histogram data (not used since connectomix consumes denoised data).
    seeds_names : list or None
        List of seed names (for seedToVoxel/seedToSeed methods).
    seeds_coords : ndarray or None
        Seed coordinates array, shape (n_seeds, 3) in mm (for seedToVoxel/seedToSeed methods).
    
    Returns
    -------
    Path or None
        Path to generated report, or None if generation failed.
    """
    try:
        log_section(logger, "Generating HTML Report")
        
        # No confounds metadata since connectomix uses pre-denoised data from fmridenoiser
        selected_confounds = []
        
        # Use provided connectivity matrices, or load from file for backward compatibility
        if connectivity_matrices is None:
            connectivity_matrix = None
            if config.method in ["seedToSeed", "roiToRoi"]:
                # Find matrix files
                matrix_files = [p for p in connectivity_paths if p.suffix == '.npy']
                if matrix_files:
                    connectivity_matrix = np.load(matrix_files[0])
                    
                    # Set ROI names from atlas labels
                    if config.method == "roiToRoi" and atlas_labels:
                        roi_names = atlas_labels
                    elif config.method == "seedToSeed":
                        # Load seeds file to get names
                        if config.seeds_file:
                            _, roi_names = load_seeds_file(Path(config.seeds_file))
            
            # Convert single matrix to dict format
            if connectivity_matrix is not None:
                connectivity_matrices = {'correlation': connectivity_matrix}
        
        # Build subject identifier
        subject_id = file_entities.get('sub', 'unknown')
        session = file_entities.get('ses', '')
        task = file_entities.get('task', '')
        run = file_entities.get('run', '')
        
        subject_label = f"sub-{subject_id}"
        if session:
            subject_label += f"_ses-{session}"
        if task:
            subject_label += f"_task-{task}"
        if run:
            subject_label += f"_run-{run}"
        
        # Build desc entity based on method and atlas/seeds
        if config.method == "roiToRoi":
            desc = config.atlas if config.atlas else config.method
        elif config.method == "roiToVoxel":
            # For roiToVoxel, use the first ROI label as desc
            if config.roi_label and len(config.roi_label) > 0:
                desc = config.roi_label[0]
            elif config.roi_atlas:
                # Fallback to atlas name if no label somehow
                desc = config.roi_atlas
            else:
                desc = config.method
        elif config.method in ["seedToSeed", "seedToVoxel"]:
            # Use seeds file name without extension
            if config.seeds_file:
                desc = Path(config.seeds_file).stem
            else:
                desc = config.method
        else:
            desc = config.method
        
        # Get the primary connectivity matrix for the old interface (use correlation)
        primary_matrix = None
        if connectivity_matrices:
            primary_matrix = connectivity_matrices.get('correlation')
        
        # Add denoising strategy to desc if available (to differentiate reports)
        # The denoise entity is extracted from file_entities (e.g., 'scrubbing5' or 'simpleGSR')
        if file_entities.get('denoise'):
            desc_for_report = f"{file_entities['denoise']}_desc-{desc}" if desc else f"{file_entities['denoise']}"
        else:
            desc_for_report = desc
        
        # Create report generator
        report = ParticipantReportGenerator(
            subject_id=subject_label,
            config=config,
            output_dir=output_dir,
            connectivity_matrix=primary_matrix,
            roi_names=roi_names,
            connectivity_paths=connectivity_paths,
            logger=logger,
            desc=desc_for_report,
            label=config.label,
            censoring_summary=censoring_summary,
            condition=condition,
            censoring=censoring,
            denoising_strategy=file_entities.get('denoise'),
        )
        
        # Add denoising histogram data if available
        if denoising_histogram_data is not None:
            report.add_denoising_histogram_data(denoising_histogram_data)
        
        # Build and set the command line for reproducibility
        cli_command = _build_cli_command(config, file_entities)
        report.set_command_line(cli_command)
        
        # Add all connectivity matrices to the report
        if connectivity_matrices and roi_names:
            for kind, matrix in connectivity_matrices.items():
                # Skip if this is already the primary matrix (correlation)
                if kind == 'correlation':
                    continue
                report.add_connectivity_matrix(matrix, roi_names, f"{config.atlas}_{kind}")
        
        # Add brain maps for seedToVoxel and roiToVoxel methods
        if config.method in ["seedToVoxel", "roiToVoxel"]:
            # Find NIfTI files (brain maps) in connectivity_paths
            nifti_files = [p for p in connectivity_paths if p.suffix in ['.gz', '.nii']]
            
            logger.debug(f"Found {len(nifti_files)} NIfTI files for {config.method}")
            
            # Load seeds or ROIs to get labels and coordinates for each brain map
            labels = []
            seed_coords_list = []
            seed_radius_list = []
            seed_name_to_coords = {}  # Map seed name to coordinates
            
            if config.method == "seedToVoxel" and seeds_names is not None and seeds_coords is not None:
                # Use the seeds that were already loaded earlier in this function
                logger.debug(f"Using {len(seeds_names)} seeds already loaded for seedToVoxel")
                seed_name_to_coords = {name: list(coord) for name, coord in zip(seeds_names, seeds_coords)}
                logger.debug(f"Seeds available: {list(seed_name_to_coords.keys())}")
            elif config.method == "roiToVoxel" and (config.roi_masks or config.roi_atlas):
                logger.debug(f"Using ROI masks for roiToVoxel")
            else:
                logger.debug(f"No seeds/ROIs available - will use file names as labels")
            
            # Extract seed name from each brain map filename and match to coordinates
            for nifti_file in nifti_files:
                filename = nifti_file.name
                logger.debug(f"Processing brain map: {filename}")
                
                # Try to extract seed name from filename (look for 'seed-SEEDNAME' pattern)
                if config.method == "seedToVoxel":
                    # Extract seed name from filename like "seed-PCC_desc-..."
                    import re
                    seed_match = re.search(r'seed-([^_]+)', filename)
                    if seed_match:
                        seed_name = seed_match.group(1)
                        logger.debug(f"  Extracted seed name: {seed_name}")
                        label = seed_name
                        seed_coords = seed_name_to_coords.get(seed_name)
                        logger.debug(f"  Coordinates for {seed_name}: {seed_coords}")
                        seed_radius = config.radius  # Get radius from config
                    else:
                        logger.warning(f"  Could not extract seed name from filename: {filename}")
                        label = nifti_file.stem
                        seed_coords = None
                        seed_radius = None
                elif config.method == "roiToVoxel" and (config.roi_masks or config.roi_atlas):
                    # For roiToVoxel, use ROI mask or atlas label
                    if config.roi_masks:
                        label = Path(config.roi_masks[0]).stem if config.roi_masks else nifti_file.stem
                    else:
                        # Extract ROI name from filename (roi-ROINAME pattern)
                        import re
                        roi_match = re.search(r'roi-([^_]+)', filename)
                        label = roi_match.group(1) if roi_match else nifti_file.stem
                    seed_coords = None
                    seed_radius = None
                else:
                    # Fallback: use filename
                    label = nifti_file.stem
                    seed_coords = None
                    seed_radius = None
                
                labels.append(label)
                seed_coords_list.append(seed_coords)
                seed_radius_list.append(seed_radius)
            
            # Add each brain map to the report
            for nifti_file, label, seed_coords, seed_radius in zip(nifti_files, labels, seed_coords_list, seed_radius_list):
                try:
                    if config.method == "seedToVoxel":
                        logger.debug(f"Adding brain map: label={label}, seed_coords={seed_coords}, seed_radius={seed_radius}")
                    else:  # roiToVoxel
                        logger.debug(f"Adding brain map: label={label}")
                    report.add_brain_map(nifti_file, label, seed_coords, seed_radius)
                    logger.debug(f"Added brain map to report: {label} ({nifti_file.name})")
                except Exception as e:
                    logger.warning(f"Failed to add brain map {nifti_file.name}: {e}")
        
        # Generate report
        report_path = report.generate()
        
        logger.info(f"HTML report generated: {report_path}")
        
        return report_path
        
    except Exception as e:
        logger.warning(f"Failed to generate HTML report: {e}")
        logger.debug("Report generation error details:", exc_info=True)
        return None


def _get_tr(func_path: Path, img: nib.Nifti1Image, logger: logging.Logger) -> float:
    """Get the repetition time from the JSON sidecar, or else from the NIfTI header.
    
    The desc-censored sidecars of fmridenoiser 1.0.0 have no RepetitionTime.
    """
    json_path = func_path.with_suffix('').with_suffix('.json')
    if json_path.exists():
        try:
            return get_repetition_time(json_path)
        except ValueError as e:
            logger.warning(f"{e}: using the NIfTI header")
    
    zooms = img.header.get_zooms()
    if len(zooms) > 3 and zooms[3] > 0:
        return float(zooms[3])
    
    logger.warning("Could not determine TR, assuming 2.0s")
    return 2.0


def _apply_temporal_censoring(
    denoised_img: nib.Nifti1Image,
    func_path: Path,
    layout: "BIDSLayout",
    config: ParticipantConfig,
    logger: logging.Logger,
) -> Tuple[TemporalCensor, Dict]:
    """Apply temporal censoring to functional data.
    
    Parameters
    ----------
    denoised_img : Nifti1Image
        Denoised functional image.
    func_path : Path
        Original functional file path (for finding events file).
    layout : BIDSLayout
        BIDS layout for finding events file.
    config : ParticipantConfig
        Configuration object.
    logger : Logger
        Logger instance.
    
    Returns
    -------
    censor : TemporalCensor
        Configured temporal censor object.
    summary : dict
        Censoring summary for reporting.
    """
    log_section(logger, "Temporal Censoring")
    
    # Get data dimensions
    n_volumes = denoised_img.shape[-1]
    sample_mask = None
    if "_desc-censored_" in func_path.name:
        # Events and masks refer to the original acquisition, not to retained volumes
        sample_mask = load_sample_mask(func_path)
        n_volumes = len(sample_mask)
    
    # Get TR
    tr = _get_tr(func_path, denoised_img, logger)
    
    logger.info(f"Functional data: {n_volumes} volumes, TR={tr}s")
    
    # Create temporal censor
    censor = TemporalCensor(
        config=config.temporal_censoring,
        n_volumes=n_volumes,
        tr=tr,
        logger=logger,
        sample_mask=sample_mask,
    )
    
    # Apply initial drop
    if config.temporal_censoring.drop_initial_volumes > 0:
        censor.apply_initial_drop()
    
    # Apply condition selection
    # Check both condition_masking (new) and temporal_censoring.condition_selection (legacy)
    conditions_to_apply = None
    events_file_path = None
    
    if config.condition_masking.enabled and config.condition_masking.conditions:
        # New condition_masking config (from CLI)
        conditions_to_apply = config.condition_masking.conditions
        events_file_path = config.condition_masking.events_file
    elif config.temporal_censoring.condition_selection.get('enabled', False):
        # Legacy temporal_censoring config
        cs = config.temporal_censoring.condition_selection
        conditions_to_apply = cs.get('conditions', [])
        events_file_path = cs.get('events_file', 'auto')
    
    if conditions_to_apply:
        # Find events file using BIDSLayout
        if events_file_path == "auto" or events_file_path is None:
            events_path = find_events_file(func_path, layout, logger)
            if events_path is None:
                raise PreprocessingError(
                    f"Could not find events.tsv file for {func_path.name}. "
                    f"Please specify --events-file or place events.tsv in BIDS structure."
                )
        else:
            events_path = Path(events_file_path)
        
        # Load events
        events_df = load_events_file(events_path, logger)
        logger.info(f"Loaded events file: {events_path.name}")
        
        # Apply condition selection with masking config for transition_buffer
        censor.apply_condition_selection(events_df, conditions_to_apply, config.condition_masking)
    # Apply custom mask if provided
    if config.temporal_censoring.custom_mask_file:
        censor.apply_custom_mask(config.temporal_censoring.custom_mask_file)
    
    # Validate enough volumes remain
    censor.validate()
    
    # Get summary for reporting
    summary = censor.get_summary()
    
    logger.info(
        f"Censoring result: {summary['n_retained']}/{summary['n_original']} volumes retained "
        f"({summary['fraction_retained']:.1%})"
    )
    
    return censor, summary


def _build_entity_filter(config: ParticipantConfig) -> Dict[str, any]:
    """Build BIDS entity filter from config."""
    entities = {}
    
    if config.subject:
        entities['subject'] = config.subject
    if config.tasks:
        entities['task'] = config.tasks[0] if len(config.tasks) == 1 else config.tasks
    if config.sessions:
        entities['session'] = config.sessions[0] if len(config.sessions) == 1 else config.sessions
    if config.runs:
        entities['run'] = config.runs[0] if len(config.runs) == 1 else config.runs
    if config.spaces:
        entities['space'] = config.spaces[0] if len(config.spaces) == 1 else config.spaces
    
    return entities


def _extract_entities_from_path(path: Path) -> Dict[str, str]:
    """Extract BIDS entities from filename."""
    entities = {}
    
    # Get filename without extension
    name = path.name
    for ext in ['.nii.gz', '.nii', '.json', '.tsv']:
        if name.endswith(ext):
            name = name[:-len(ext)]
            break
    
    # Parse entity-value pairs
    parts = name.split('_')
    for part in parts[:-1]:  # Last part is suffix
        if '-' in part:
            key, value = part.split('-', 1)
            entities[key] = value
    
    return entities


def _get_output_path(
    output_dir: Path,
    entities: Dict[str, str],
    desc: str,
    suffix: str,
    extension: str,
    label: Optional[str] = None,
    subfolder: Optional[str] = None,
) -> Path:
    """Build output path with BIDS naming.
    
    Args:
        output_dir: Base output directory
        entities: BIDS entities dict
        desc: Description for desc- entity
        suffix: BIDS suffix (e.g., bold, correlation)
        extension: File extension (e.g., .nii.gz, .npy)
        label: Optional custom label
        subfolder: Optional subfolder within subject dir (e.g., 'func', 'connectivity_data')
    """
    # Start with subject directory
    sub_dir = output_dir / f"sub-{entities.get('sub', 'unknown')}"
    
    if entities.get('ses'):
        sub_dir = sub_dir / f"ses-{entities['ses']}"
    
    # Add subfolder if specified
    if subfolder:
        sub_dir = sub_dir / subfolder
    
    sub_dir.mkdir(parents=True, exist_ok=True)
    
    # Build filename
    parts = []
    
    entity_order = ['sub', 'ses', 'task', 'run', 'space', 'denoise', 'censoring', 'condition', 'method', 'atlas', 'seed', 'roi']
    for key in entity_order:
        if key in entities and entities[key]:
            parts.append(f"{key}-{entities[key]}")
    
    # Add custom label if provided
    if label:
        parts.append(f"label-{label}")
    
    parts.append(f"desc-{desc}")
    parts.append(suffix)
    
    filename = "_".join(parts) + extension
    
    return sub_dir / filename


def _load_custom_atlas_labels(
    nifti_path: Path,
    logger: logging.Logger,
    search_folder: Optional[Path] = None,
) -> Tuple[Optional[List[str]], Optional[np.ndarray]]:
    """Load labels and optionally coordinates from a custom atlas labels file.
    
    Searches for labels files in the following order:
    1. Same basename as NIfTI file (e.g., my_atlas.csv for my_atlas.nii.gz)
    2. Generic labels.* files in the search folder
    
    Supported formats:
    - CSV with columns: x, y, z, name (and optionally network)
    - TSV with columns: index, name (second column is used as label)
    - TXT with one label per line
    - JSON array of label strings
    - NPY numpy array of strings
    
    Args:
        nifti_path: Path to the NIfTI atlas file
        logger: Logger instance
        search_folder: Optional folder to search for labels.* files
    
    Returns:
        Tuple of (labels, coordinates) where:
            - labels: List of ROI names, or None if not found
            - coordinates: Array of shape (N, 3) with MNI coordinates, or None
    """
    import csv
    
    nifti_path = Path(nifti_path)
    
    # Build list of candidate label files
    # Priority 1: Same basename as NIfTI (e.g., atlas.csv for atlas.nii.gz)
    basename = nifti_path.name
    # Remove .nii.gz or .nii extension
    if basename.endswith('.nii.gz'):
        stem = basename[:-7]
    elif basename.endswith('.nii'):
        stem = basename[:-4]
    else:
        stem = nifti_path.stem
    
    parent = nifti_path.parent
    
    candidates = []
    # Check for basename.{csv,tsv,txt,json,npy}
    for ext in ['.csv', '.tsv', '.txt', '.json', '.npy']:
        candidates.append(parent / f"{stem}{ext}")
    
    # Priority 2: Generic labels.* in same folder
    for ext in ['.csv', '.tsv', '.txt', '.json', '.npy']:
        candidates.append(parent / f"labels{ext}")
    
    # Priority 3: Generic labels.* in search_folder (if different from parent)
    if search_folder and search_folder != parent:
        for ext in ['.csv', '.tsv', '.txt', '.json', '.npy']:
            candidates.append(search_folder / f"labels{ext}")
        # Also check for basename-style in search folder
        for ext in ['.csv', '.tsv', '.txt', '.json', '.npy']:
            candidates.append(search_folder / f"{stem}{ext}")
    
    labels = None
    coords = None
    
    for labels_file in candidates:
        if not labels_file.exists():
            continue
        
        logger.debug(f"  Found labels file: {labels_file}")
        
        try:
            suffix = labels_file.suffix.lower()
            
            if suffix == '.csv':
                # CSV format - check for x,y,z,name columns (like MSDL)
                df = pd.read_csv(labels_file)
                cols_lower = [c.lower().strip() for c in df.columns]
                
                # Check for coordinate columns
                has_coords = all(c in cols_lower for c in ['x', 'y', 'z'])
                
                # Find name column
                name_col = None
                for col in df.columns:
                    if col.lower().strip() == 'name':
                        name_col = col
                        break
                
                if name_col:
                    labels = df[name_col].astype(str).str.strip().tolist()
                    
                    if has_coords:
                        # Extract coordinates
                        x_col = [c for c in df.columns if c.lower().strip() == 'x'][0]
                        y_col = [c for c in df.columns if c.lower().strip() == 'y'][0]
                        z_col = [c for c in df.columns if c.lower().strip() == 'z'][0]
                        coords = np.array([
                            df[x_col].values,
                            df[y_col].values,
                            df[z_col].values
                        ]).T
                        logger.debug(f"    Loaded {len(labels)} labels with coordinates from CSV")
                    else:
                        logger.debug(f"    Loaded {len(labels)} labels from CSV (no coordinates)")
                else:
                    # Fallback: use first column as labels
                    labels = df.iloc[:, 0].astype(str).str.strip().tolist()
                    logger.debug(f"    Loaded {len(labels)} labels from first CSV column")
                break
                    
            elif suffix == '.tsv':
                # TSV format - like Schaefer: index, name, r, g, b, a
                df = pd.read_csv(labels_file, sep='\t', header=None)
                if df.shape[1] >= 2:
                    # Second column is typically the label name
                    labels = df.iloc[:, 1].astype(str).str.strip().tolist()
                else:
                    labels = df.iloc[:, 0].astype(str).str.strip().tolist()
                logger.debug(f"    Loaded {len(labels)} labels from TSV")
                break
                
            elif suffix == '.txt':
                # Plain text - one label per line, or TSV-like format
                with open(labels_file, 'r') as f:
                    lines = [l.strip() for l in f if l.strip()]
                
                # Check if it's tab-separated (like Schaefer)
                if lines and '\t' in lines[0]:
                    # Parse as TSV - second column is label
                    labels = []
                    for line in lines:
                        parts = line.split('\t')
                        if len(parts) >= 2:
                            labels.append(parts[1].strip())
                        else:
                            labels.append(parts[0].strip())
                else:
                    # Simple one-label-per-line
                    labels = lines
                logger.debug(f"    Loaded {len(labels)} labels from TXT")
                break
                
            elif suffix == '.json':
                with open(labels_file, 'r') as f:
                    data = json.load(f)
                
                if isinstance(data, list):
                    labels = [str(l).strip() for l in data]
                elif isinstance(data, dict):
                    # Check for labels key
                    if 'labels' in data:
                        labels = [str(l).strip() for l in data['labels']]
                    if 'coordinates' in data or 'coords' in data:
                        coord_key = 'coordinates' if 'coordinates' in data else 'coords'
                        coords = np.array(data[coord_key])
                logger.debug(f"    Loaded {len(labels) if labels else 0} labels from JSON")
                break
                
            elif suffix == '.npy':
                arr = np.load(labels_file, allow_pickle=True)
                labels = [str(l).strip() for l in arr.tolist()]
                logger.debug(f"    Loaded {len(labels)} labels from NPY")
                break
                
        except Exception as e:
            logger.warning(f"    Failed to parse labels file {labels_file}: {e}")
            continue
    
    return labels, coords


def _load_standard_atlas(
    atlas_name: str,
    logger: logging.Logger,
) -> Tuple[nib.Nifti1Image, List[str], np.ndarray]:
    """Load a standard atlas with ROI coordinates.
    
    Args:
        atlas_name: Name of the atlas to load.
        logger: Logger instance.
    
    Returns:
        Tuple of (atlas_img, labels, coordinates) where:
            - atlas_img: NIfTI image with parcellation
            - labels: List of region names
            - coordinates: Array of shape (N, 3) with MNI coordinates for each ROI centroid
    """
    from nilearn.plotting import find_parcellation_cut_coords
    
    logger.info(f"Loading atlas: {atlas_name}")
    
    if atlas_name.startswith("schaefer2018"):
        from nilearn.datasets import fetch_atlas_schaefer_2018
        
        # Extract number of parcels (format: schaefer2018n100 or schaefer2018n200)
        if "n" in atlas_name:
            n_rois = int(atlas_name.split("n")[1])
        else:
            n_rois = 100
        
        atlas = fetch_atlas_schaefer_2018(n_rois=n_rois, resolution_mm=2)
        atlas_img = nib.load(atlas['maps'])
        labels = atlas['labels']
        
        # Decode labels if bytes
        if isinstance(labels[0], bytes):
            labels = [l.decode('utf-8') for l in labels]
        
        # Remove 'Background' label (index 0) as it's not extracted as an ROI
        labels = [l for l in labels if l != 'Background']
        
    elif atlas_name == "aal":
        from nilearn.datasets import fetch_atlas_aal
        
        atlas = fetch_atlas_aal()
        atlas_img = nib.load(atlas['maps'])
        labels = atlas['labels']
        # Remove 'Background' label (index 0) as it's not extracted as an ROI
        labels = [l for l in labels if l != 'Background']
        
    elif atlas_name == "harvardoxford":
        from nilearn.datasets import fetch_atlas_harvard_oxford
        
        atlas = fetch_atlas_harvard_oxford('cort-maxprob-thr25-2mm')
        atlas_img = atlas['maps']
        if isinstance(atlas_img, str):
            atlas_img = nib.load(atlas_img)
        labels = atlas['labels']
        # Remove 'Background' label (index 0) as it's not extracted as an ROI
        labels = [l for l in labels if l != 'Background']
        
    else:
        # Attempt to load a custom atlas. The user may provide either:
        #  - a path to a NIfTI file
        #  - the name of a folder placed inside Nilearn's data directory
        #
        # Try loading as a direct path first
        atlas_path = Path(atlas_name)
        if atlas_path.exists():
            try:
                atlas_img = nib.load(str(atlas_path))
                # Try to load labels and coordinates from accompanying file
                labels, custom_coords = _load_custom_atlas_labels(atlas_path, logger)
                if labels is None:
                    # Derive labels from unique integer values in the atlas image
                    data = np.asarray(atlas_img.dataobj)
                    unique_vals = np.unique(data.astype(int))
                    unique_vals = unique_vals[unique_vals != 0]
                    labels = [f"ROI_{int(v)}" for v in sorted(unique_vals.tolist())]
                logger.info(f"Loaded custom atlas from path: {atlas_path}")
            except Exception as e:
                raise ConnectomixError(f"Failed to load atlas from path '{atlas_path}': {e}")
        else:
            # Search Nilearn data directory for a folder matching atlas_name
            custom_coords = None
            nilearn_data = os.environ.get('NILEARN_DATA')
            if nilearn_data:
                search_dirs = [Path(nilearn_data)]
            else:
                search_dirs = [Path.home() / 'nilearn_data']

            found_file = None
            found_folder = None
            for base in search_dirs:
                if not base.exists():
                    continue
                # Look for folders that start with atlas_name (case-insensitive)
                for entry in base.glob(f"**/{atlas_name}*"):
                    if entry.is_dir():
                        # Find plausible nifti files inside
                        nifti_candidates = list(entry.rglob('*.nii')) + list(entry.rglob('*.nii.gz'))
                        if nifti_candidates:
                            found_file = nifti_candidates[0]
                            found_folder = entry
                            break
                if found_file:
                    break

            if found_file:
                try:
                    atlas_img = nib.load(str(found_file))
                    # Try to load labels and coordinates
                    labels, custom_coords = _load_custom_atlas_labels(found_file, logger, search_folder=found_folder)
                    
                    if labels is None:
                        data = np.asarray(atlas_img.dataobj)
                        unique_vals = np.unique(data.astype(int))
                        unique_vals = unique_vals[unique_vals != 0]
                        labels = [f"ROI_{int(v)}" for v in sorted(unique_vals.tolist())]

                    logger.info(f"Loaded custom atlas from Nilearn data dir: {found_file}")
                except Exception as e:
                    raise ConnectomixError(f"Failed to load atlas from Nilearn data dir '{found_file}': {e}")
            else:
                raise ConnectomixError(
                    f"Unknown atlas: {atlas_name}\n"
                    f"Available atlases: schaefer2018n100, schaefer2018n200, aal, harvardoxford\n"
                    f"If you want to use a custom atlas, either pass a path to a NIfTI file or place the atlas\n"
                    f"in your Nilearn data directory (see NILEARN_DATA or ~/nilearn_data).\n"
                    f"See README for details on creating custom atlases with labels and coordinates."
                )
    
    # Final sanity check: remove any 'Background' entries
    labels = [l for l in labels if l.lower() != 'background']
    
    # Compute ROI centroid coordinates using nilearn (or use custom coords if provided)
    if 'custom_coords' in dir() and custom_coords is not None:
        coords = custom_coords
        logger.info(f"  Using coordinates from labels file ({len(coords)} ROIs)")
    else:
        coords = find_parcellation_cut_coords(atlas_img)
        logger.debug(f"  Computed ROI coordinates from parcellation")
    
    logger.info(f"Loaded {atlas_name} atlas with {len(labels)} regions")
    logger.debug(f"  ROI coordinates shape: {coords.shape}")
    
    return atlas_img, list(labels), coords


def _compute_connectivity(
    denoised_img: nib.Nifti1Image,
    method: str,
    output_dir: Path,
    file_entities: Dict[str, str],
    config: ParticipantConfig,
    seeds_coords: Optional[np.ndarray],
    seeds_names: Optional[List[str]],
    atlas_img: Optional[nib.Nifti1Image],
    atlas_labels: Optional[List[str]],
    atlas_coords: Optional[np.ndarray],
    logger: logging.Logger,
    t_r: Optional[float] = None,
    denoised_func_path: Optional[Path] = None,
) -> Tuple[List[Path], Optional[Dict[str, np.ndarray]], Optional[List[str]]]:
    """Compute connectivity using the specified method.
    
    Returns:
        Tuple of:
            - output_paths: List of output file paths
            - connectivity_matrices: Dict of connectivity matrices (for roiToRoi) or None
            - roi_names: List of ROI names (for roiToRoi) or None
    """
    output_paths = []
    connectivity_matrices = None
    roi_names = None
    
    # Add method to entities
    file_entities = dict(file_entities)
    file_entities['method'] = method
    
    if method == "seedToVoxel":
        # Compute for each seed
        for i, (coord, name) in enumerate(zip(seeds_coords, seeds_names)):
            file_entities['seed'] = name
            
            output_path = _get_output_path(
                output_dir, file_entities, name, "effectSize", ".nii.gz",
                label=config.label, subfolder="connectivity_data"
            )
            
            compute_seed_to_voxel(
                func_img=denoised_img,
                seed_coords=coord,
                seed_name=name,
                output_path=output_path,
                logger=logger,
                radius=config.radius,
                denoised_func_path=denoised_func_path,
                file_entities=file_entities,
            )
            output_paths.append(output_path)
    
    elif method == "roiToVoxel":
        # Handle two approaches: file-based masks or atlas-based labels
        from connectomix.connectivity.roi_to_voxel import load_roi_mask
        from connectomix.connectivity.seed_to_voxel import find_masks_directory, load_brain_mask
        
        # Load brain mask to restrict GLM analysis to brain voxels
        brain_mask_img = None
        try:
            masks_dir = find_masks_directory(denoised_func_path)
            brain_mask_img = load_brain_mask(masks_dir, file_entities, logger)
        except Exception as e:
            if logger:
                logger.warning(f"Could not load brain mask: {e}")
            # Continue without brain mask - GLM will analyze all voxels
        
        if config.roi_masks:
            # File-based ROIs - use provided roi_label for each mask
            for i, roi_path in enumerate(config.roi_masks):
                # Use the corresponding roi_label for this mask
                roi_label = config.roi_label[i] if config.roi_label and i < len(config.roi_label) else Path(roi_path).stem
                
                # Use load_roi_mask to handle resampling to functional image space
                # Pass None for roi_label since we're loading from file
                roi_img, _ = load_roi_mask(
                    roi_definition=roi_path,
                    atlas_name=None,  # File-based, not atlas-based
                    roi_label=None,
                    target_img=denoised_img,  # Resample to match functional image
                    logger=logger
                )
                
                # Use user-provided label instead of filename
                roi_name = roi_label
                file_entities['roi'] = roi_name
                
                output_path = _get_output_path(
                    output_dir, file_entities, roi_name, "effectSize", ".nii.gz",
                    label=config.label, subfolder="connectivity_data"
                )
                
                compute_roi_to_voxel(
                    func_img=denoised_img,
                    roi_mask=roi_img,
                    roi_name=roi_name,
                    output_path=output_path,
                    brain_mask=brain_mask_img,
                    logger=logger,
                    t_r=t_r,
                )
                output_paths.append(output_path)
        
        elif config.roi_atlas and config.roi_label:
            # Atlas-based ROIs
            from connectomix.connectivity.roi_to_voxel import load_roi_mask
            
            for roi_label in config.roi_label:
                # Load ROI mask from atlas
                roi_img, roi_name = load_roi_mask(
                    roi_definition=config.roi_atlas,
                    atlas_name=config.roi_atlas,
                    roi_label=roi_label,
                    target_img=denoised_img,
                    logger=logger,
                )
                
                file_entities['roi'] = roi_name
                
                output_path = _get_output_path(
                    output_dir, file_entities, roi_name, "effectSize", ".nii.gz",
                    label=config.label, subfolder="connectivity_data"
                )
                
                compute_roi_to_voxel(
                    func_img=denoised_img,
                    roi_mask=roi_img,
                    roi_name=roi_name,
                    output_path=output_path,
                    brain_mask=brain_mask_img,
                    logger=logger,
                    t_r=t_r,
                )
                output_paths.append(output_path)
    
    elif method == "seedToSeed":
        output_path = _get_output_path(
            output_dir, file_entities, "seeds", "correlation", ".npy",
            label=config.label, subfolder="connectivity_data"
        )
        
        compute_seed_to_seed(
            func_img=denoised_img,
            seed_coords=seeds_coords,
            seed_names=seeds_names,
            output_path=output_path,
            logger=logger,
            radius=config.radius,
        )
        output_paths.append(output_path)
        
        # Load the computed matrix for the report
        connectivity_matrix = np.load(output_path)
        roi_names = seeds_names
        connectivity_matrices = {'correlation': connectivity_matrix}
    
    elif method == "roiToRoi":
        file_entities['atlas'] = config.atlas
        
        # Build base filename for all outputs
        base_parts = []
        entity_order = ['sub', 'ses', 'task', 'run', 'space', 'denoise', 'censoring', 'condition', 'method', 'atlas']
        for key in entity_order:
            if key in file_entities and file_entities[key]:
                base_parts.append(f"{key}-{file_entities[key]}")
        if config.label:
            base_parts.append(f"label-{config.label}")
        base_filename = "_".join(base_parts)
        
        # Determine output subdirectory
        sub_dir = output_dir / f"sub-{file_entities.get('sub', 'unknown')}"
        if file_entities.get('ses'):
            sub_dir = sub_dir / f"ses-{file_entities['ses']}"
        connectivity_data_dir = sub_dir / "connectivity_data"
        
        # Determine coordinate space from file entities
        coordinate_space = file_entities.get('space', 'MNI152NLin2009cAsym')
        
        # Compute all connectivity measures and save timeseries
        time_series, matrices, matrix_paths, ts_path, roi_names = compute_roi_to_roi_all_measures(
            func_img=denoised_img,
            atlas_img=atlas_img,
            atlas_name=config.atlas,
            output_dir=connectivity_data_dir,
            base_filename=base_filename,
            logger=logger,
            roi_names=atlas_labels,
            roi_coords=atlas_coords,
            coordinate_space=coordinate_space,
            save_timeseries=True,
        )
        
        output_paths.extend(matrix_paths.values())
        if ts_path:
            output_paths.append(ts_path)
        
        connectivity_matrices = matrices
    
    else:
        raise ConnectomixError(f"Unknown method: {method}")
    
    return output_paths, connectivity_matrices, roi_names


def _validate_condition_masking_setup(
    config: ParticipantConfig,
    bids_dir: Path,
    layout: "BIDSLayout",
    logger: logging.Logger,
) -> None:
    """Validate that condition masking can be performed if requested.
    
    If --conditions is used, ensures that:
    1. The bids_dir contains the raw BIDS data (with events files), OR
    2. An explicit events file path is provided via config
    
    Args:
        config: Participant configuration
        bids_dir: Path to BIDS directory (should be raw BIDS, not derivatives)
        layout: BIDSLayout instance
        logger: Logger instance
    
    Raises:
        ConnectomixError: If conditions requested but events files cannot be found
    """
    # Check if condition masking is requested
    has_conditions = (
        config.condition_masking.enabled and 
        config.condition_masking.conditions
    )
    
    if not has_conditions:
        return  # No condition masking needed
    
    logger.info("Validating condition masking setup...")
    
    # If explicit events file is provided, just validate it exists
    if config.condition_masking.events_file and config.condition_masking.events_file != "auto":
        events_path = Path(config.condition_masking.events_file)
        if not events_path.exists():
            raise ConnectomixError(
                f"Specified events file not found: {events_path}\n"
                f"Please check that the path is correct."
            )
        logger.info(f"Using explicit events file: {events_path}")
        return
    
    # Try to find events files in the BIDS directory
    bids_path = Path(bids_dir)
    raw_events_files = sorted(bids_path.glob("**/task-*_events.tsv"))
    
    if raw_events_files:
        logger.info(
            f"Found {len(raw_events_files)} events file(s) in {bids_dir}. "
            f"Will auto-detect matching events file for each functional scan."
        )
        return
    
    # No events files found - try to detect if they passed a derivatives directory
    is_likely_derivative = (
        (bids_path.name == "fmridenoiser" or "fmridenoiser" in str(bids_path)) or
        (bids_path.name == "fmriprep" or "fmriprep" in str(bids_path)) or
        ("derivatives" in str(bids_path))
    )
    
    error_msg = (
        f"Condition-based masking requested (--conditions {' '.join(config.condition_masking.conditions)}), "
        f"but no events.tsv files found in {bids_dir}.\n\n"
    )
    
    if is_likely_derivative:
        error_msg += (
            f"⚠️  It looks like you passed a DERIVATIVES directory instead of the RAW BIDS directory.\n\n"
            f"To use condition-based masking, you must:\n"
            f"  1. Use the RAW BIDS directory as the first argument (the one containing sub-*, task-*_events.tsv, etc.), OR\n"
            f"  2. Use --events-file to explicitly specify the events.tsv file path\n\n"
            f"Example with RAW BIDS:\n"
            f"  connectomix /path/to/raw/bids /path/to/derivatives participant --conditions language\n\n"
            f"Example with explicit events file:\n"
            f"  connectomix {bids_dir} /path/to/derivatives participant \\\n"
            f"      --conditions language --events-file /path/to/sub-021_task-language_events.tsv\n\n"
        )
    else:
        error_msg += (
            f"To use condition-based masking, you must:\n"
            f"  1. Provide the RAW BIDS directory as the first argument (containing *_events.tsv files), OR\n"
            f"  2. Use --events-file to explicitly specify the events file path\n\n"
            f"(Note: The current directory does not appear to contain BIDS events files.)\n\n"
            f"Your current bids_dir: {bids_dir}\n"
            f"Searched pattern: {bids_dir}/**/task-*_events.tsv\n\n"
        )
    
    error_msg += (
        f"For more information on BIDS structure, see:\n"
        f"  https://bids-specification.readthedocs.io/en/stable/99-appendices/03-bnf.html"
    )
    
    raise ConnectomixError(error_msg)
