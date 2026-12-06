#TriCoFuse

TriCoFuse is a complementarity-guided tri-stream network designed for PET-CT lung tumor segmentation. It aims to effectively exploit the complementary information between PET and CT modalities, addressing the challenges of spatially diffuse PET responses and low-contrast tumor boundaries in CT images.

The network adopts a shared VMamba encoder to extract modality-specific features from PET and CT images through separate forward paths, followed by three parallel prediction streams: PET-specific, CT-specific, and multimodal fusion streams. By jointly learning modality-specific and cross-modal representations, TriCoFuse preserves individual modality evidence while enhancing multimodal feature interactions.
