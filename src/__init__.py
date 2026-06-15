"""WiSense AI - Wi-Fi CSI based occupancy detection and indoor localization.

This package contains the core library:
    - config:        central configuration / hyper-parameters
    - data_ingestion: load CSI from CSIKit-readable files or synthetic generator
    - preprocessing:  denoising, calibration, normalisation of CSI streams
    - feature_extraction: statistical / spectral features from CSI windows
    - occupancy_model: people-counting model (classification)
    - localization_model: approximate (x, y) location estimation (regression)
    - pipeline:       real-time inference pipeline tying everything together
    - train:          training & evaluation entry points
"""

__version__ = "1.0.0"
