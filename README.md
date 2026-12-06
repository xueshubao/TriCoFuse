# TriCoFuse

TriCoFuse is a complementarity-guided tri-stream network designed for PET-CT lung tumor segmentation. It aims to effectively exploit complementary information from PET and CT modalities, addressing the challenges of spatially diffuse PET responses and low-contrast tumor boundaries in CT images.

The network employs a shared-parameter VMamba encoder to extract hierarchical features from PET and CT images through separate forward paths, followed by three parallel prediction branches: PET-specific, CT-specific, and multimodal fusion branches. By jointly learning modality-specific and cross-modal representations, TriCoFuse preserves modality-specific predictive evidence while enhancing cross-modal feature interactions, leading to more accurate and robust tumor segmentation.
