# 03. Visual Prompting (Virtual Tags), Spatial Reasoning & 6-DoF Grounding

While physical fiducial tags anchor known fixtures, open-world objects rarely carry printed barcodes. To manipulate arbitrary objects, 2024–2026 research introduced **virtual visual tags**—overlaying numbered masks, grids, and keypoints onto camera images—combined with open-vocabulary segmentation and zero-shot 6-DoF pose/grasp foundation models.

---

## 1. Visual Prompting & Keypoint Frameworks

Instead of asking a VLM to regress raw floating-point coordinates `(x, y)` (which degrades rapidly across camera viewpoints), **visual prompting** turns spatial reasoning into discrete tag selection:

```mermaid
flowchart LR
    RGB["RGB + Depth Frame"] --> Seg["Proposal Generator<br/>SAM 2 / Grounded-SAM-2 / DINOv2 / Grid"]
    Seg --> Overlay["Visual Tag Overlay<br/>Numbered Masks [1..N] &<br/>Candidate Keypoints [K1..KM]"]
    Overlay --> VLM["VLM Spatial Reasoner<br/>Selects Target Tag ID + Grasp/Place Keypoints"]
    VLM --> Lift["Depth Unprojection (RGB-D)<br/>2D Pixel (u, v) + Depth Z -> 3D Point (X, Y, Z)"]
    Lift --> Exec["Constraint Solver / IK / Grasp Planner"]
```

### Landmark Papers & Codebases

| Method | Year | Visual Tag / Grounding Mechanism | Key Contribution | Paper / Code |
| :--- | :--- | :--- | :--- | :--- |
| **Set-of-Mark (SoM)** | 2023–2024 | Overlays alphanumeric tags (`1, 2, 3...`) onto segmented regions produced by SAM/SEEM. | Foundational prompting technique showing off-the-shelf VLMs achieve dramatically stronger fine-grained visual grounding when referencing discrete overlaid marks. | [arXiv:2310.11441](https://arxiv.org/abs/2310.11441) · [microsoft/SoM](https://github.com/microsoft/SoM) |
| **PIVOT** | 2024 | Iterative visual prompting with annotated action candidates/arrows overlaid on images. | Casts robotic control as iterative Visual Question Answering (VQA): the VLM picks promising annotated proposals, which are iteratively resampled and refined. | [arXiv:2402.07872](https://arxiv.org/abs/2402.07872) · [Project Page](https://pivot-prompt.github.io/) |
| **MOKA** | 2024 | Hierarchical mark-based visual prompting (candidate grasp points, motion grids, contact keypoints). | Enables zero-shot open-world manipulation (tool use, rearrangement, deformables) by translating VLM mark selections into point-based affordance motions. | [arXiv:2403.03174](https://arxiv.org/abs/2403.03174) · [MOKA-Manipulation/moka](https://github.com/MOKA-Manipulation/moka) |
| **CoPa** | 2024 | Coarse-to-fine part-level SoM grounding + geometric spatial constraints. | Grounds fine object *parts* (e.g., mug handle vs. rim) via VLMs and derives 6-DoF grasp + post-grasp spatial constraints for general manipulation. | [arXiv:2403.08248](https://arxiv.org/abs/2403.08248) · [CoPa-manipulation/CoPa](https://github.com/CoPa-manipulation/CoPa) |
| **ReKep** | 2024–2025 | Dense semantic keypoints (DINOv2 + VLM) tagged on the scene + Python constraint functions. | Represents multi-stage manipulation as **Relational Keypoint Constraints** solved continuously in real time (~10 Hz) via hierarchical optimization—supporting closed-loop reactivity and bimanual tasks. | [arXiv:2409.01652](https://arxiv.org/abs/2409.01652) · [huangwl18/ReKep](https://github.com/huangwl18/ReKep) |
| **VoxPoser** | 2023–2024 | VLM/LLM synthesizes 3D voxel affordance & obstacle value maps directly from language. | Composable 3D value maps act as zero-shot cost functions for motion planners without task-specific training data. | [arXiv:2307.05973](https://arxiv.org/abs/2307.05973) · [huangwl18/VoxPoser](https://github.com/huangwl18/VoxPoser) |
| **SpatialVLM** | 2024 | Metric 3D spatial VQA pretraining on internet-scale depth-lifted synthetic datasets. | Endows VLMs with quantitative 3D reasoning (*"30 cm left of the valve"*, *"height of the box"*), enabling chain-of-thought spatial reward/constraint generation. | [arXiv:2401.12168](https://arxiv.org/abs/2401.12168) |
| **RoboPoint** | 2024–2025 | Instruction-tuned open-weight VLM predicting exact 2D spatial affordance keypoints directly. | Eliminates fragile prompt-only heuristics by training on procedurally generated 3D simulation data to predict precise free-space placement and grasp points. | [arXiv:2406.10721](https://arxiv.org/abs/2406.10721) · [wentaoyuan/RoboPoint](https://github.com/wentaoyuan/RoboPoint) |

---

## 2. Open-Vocabulary Segmentation, 6-DoF Pose & Grasp Synthesis

In industrial cells, visual prompting identifies **what** to manipulate, while specialized geometric foundation models compute the **exact 6-DoF object pose and collision-free grasp**:

### 2.1 Segmentation & Tracking
- **SAM 2 & Grounded-SAM-2** ([`IDEA-Research/Grounded-SAM-2`](https://github.com/IDEA-Research/Grounded-SAM-2)): Combines open-vocabulary detectors (Grounding DINO / Florence-2 / Qwen-VL) with Meta's SAM 2 to produce clean pixel masks and maintain object identity across real-time video streams—even through temporary gripper occlusion.

### 2.2 Zero-Shot 6-DoF Object Pose Estimation
- **FoundationPose** ([arXiv:2312.08344](https://arxiv.org/abs/2312.08344) · [`NVlabs/FoundationPose`](https://github.com/NVlabs/FoundationPose)): Unified framework for **model-based** (when industrial CAD `.obj`/`.stl` meshes exist) and **model-free** (from a few reference views) 6-DoF pose estimation and real-time tracking of novel objects from RGB-D.
  - *Why it shines in factories:* Almost every manufactured part already has a CAD file. Pairing VLM/Grounded-SAM-2 target masks with CAD-backed FoundationPose yields accurate $SE(3)$ object poses without per-part training.

### 2.3 Generative 6-DoF Grasp Synthesis
- **GraspGen & GraspGen-X** (NVIDIA Research):
  - **GraspGen** ([arXiv:2507.13097](https://arxiv.org/abs/2507.13097) · [`NVlabs/GraspGen`](https://github.com/NVlabs/GraspGen)): Diffusion-Transformer (DiT) architecture + discriminator for fast, object-centric 6-DoF grasp generation from partial point clouds.
  - **GraspGen-X** ([arXiv:2606.00998](https://arxiv.org/abs/2606.00998)): Extends diffusion grasping to **cross-embodiment** zero-shot generalization across parallel-jaw grippers, suction cups, and multi-fingered dexterous hands.
- **AnyGrasp**: Widely used dense 6-DoF grasp detector for cluttered bin-picking from partial depth point clouds with high real-world throughput.

---

## 3. Combining Set-of-Mark (Virtual Tags) + Physical Tags

A practical best practice for real robotic cells is **Dual-Tag Scene Annotation**:

1. Run your **physical fiducial detector** (AprilTag / ArUco) first to locate fixtures, pallets, and bins (`F1`, `F2`, ...).
2. Run **open-vocabulary detection + SAM 2** on the remaining workspace to segment manipulable parts (`O1`, `O2`, ...).
3. Render both tag families onto a single annotated RGB frame with distinct visual coding:
   - **Blue square badges (`F1`, `F2`)**: Calibrated physical fiducial fixtures (known exact 6-DoF pose).
   - **High-contrast orange/green pill badges (`O1`, `O2`)**: Detected manipulable objects (linked to masks + depth point clouds).
4. Ask the VLM to return strict JSON (`{"pick_tag": "O3", "place_tag": "F2", "grasp_hint": "top-down parallel to long axis"}`) rather than raw pixel numbers.

See [`examples/som_visual_prompt_overlay.py`](../examples/som_visual_prompt_overlay.py) and [`templates/vlm_manipulation_prompt.md`](../templates/vlm_manipulation_prompt.md) for a ready-to-adapt reference implementation.
