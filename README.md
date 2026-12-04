# DualMemAD

Project repository for **DualMemAD: dual-memory-guided query adaptation for few-shot anomaly detection**.

## Overview

DualMemAD detects anomalous images and localizes abnormal regions using a small set of normal reference images.

The method combines two category-level memories with current-image context:
- **Vision Bank** summarizes the appearance of normal references.
- **Prompt Bank** combines reference features with text semantics.
- **Query adaptation** integrates these memories and image context to refine normal and abnormal queries.

The visual and text backbones remain frozen during adaptation. The method is evaluated on industrial inspection and medical imaging benchmarks.

## Code availability

Selected core components of DualMemAD are now available in this repository.
