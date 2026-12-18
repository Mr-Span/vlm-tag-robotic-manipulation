# VLM & Tag-Grounded Visual Manipulation for Robotic Arms and Industrial Robots

> A curated, engineering-oriented research hub tracking state-of-the-art **visual understanding**, **visual manipulation**, **fiducial & visual-prompting tags**, and **Vision-Language / Vision-Language-Action (VLM / VLA) models** for robotic arms and industrial workcells (2024–2026).

[![Topic: Robotics](https://img.shields.io/badge/Domain-Industrial%20%26%20Arm%20Robotics-0A66C2)](#)
[![Topic: VLM/VLA](https://img.shields.io/badge/AI-VLM%20%2F%20VLA%20%26%206DoF-6F42C1)](#)
[![Topic: Tags](https://img.shields.io/badge/Grounding-AprilTag%20%7C%20ArUco%20%7C%20SoM-2EA44F)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

## Why Tags + VLMs Matter for Robotic Arms

Vision-Language Models (VLMs) and Vision-Language-Action (VLA) models have unlocked open-world semantic reasoning (*"pick the scratched bracket from tray A and align it on fixture B"*), yet industrial manipulators require **sub-millimeter metric accuracy, deterministic safety envelopes, and repeatable pose grounding**.

Modern state-of-the-art manipulation stacks solve this gap by combining **two complementary classes of tags** with VLMs and 6-DoF geometric perception:

1. **Physical Fiducial Tags (Metric Anchors):** AprilTag 3, ArUco/ChArUco boards, and invisible markers (*iMarkers*) provide sub-millimeter camera-to-robot **hand-eye calibration** ($AX = XB$), fixture/pallet localization, drift-free frame anchoring, and handheld human demonstration tracking (e.g., UMI).
2. **Virtual Visual Tags (Visual Prompting):** Set-of-Mark (SoM) IDs, numbered candidate keypoints, masks, and spatial grids (MOKA, PIVOT, ReKep, RoboPoint) convert continuous 2D/3D spatial queries into discrete visual-tag selection problems that off-the-shelf and fine-tuned VLMs solve reliably.

```mermaid
flowchart LR
    Cam["RGB-D / Stereo Camera<br/>(Eye-in-Hand or Eye-to-Base)"] --> PhysTags["Physical Fiducial Layer<br/>AprilTag 3 / ArUco / ChArUco / iMarkers<br/>Hand-Eye Calibration (AX=XB) & Fixture Frames"]
    Cam --> OpenVocab["Open-Vocabulary Perception<br/>Grounded-SAM-2 / YOLO / Depth"]

    OpenVocab --> VisualTags["Virtual Visual Tags (SoM)<br/>Numbered Masks, Grids & Keypoints<br/>(SoM / MOKA / ReKep / RoboPoint)"]
    Prompt["Operator Task Prompt<br/>(Natural Language + Constraints)"] --> VLM["VLM / Embodied Reasoner<br/>Gemini Robotics-ER / Qwen2.5-3-VL / MolmoAct"]
    VisualTags --> VLM

    VLM -->|"Target Tag ID + Semantic Plan"| Pose6D["Metric 6-DoF Pose & Grasp Layer<br/>FoundationPose + GraspGen / AnyGrasp<br/>or Flow-Matching VLA (pi0.5 / GR00T / SmolVLA)"]
    PhysTags -->|"Calibrated T_base_cam & Fixture TFs"| Pose6D

    Pose6D --> Safety["Deterministic Safety & Motion Planning<br/>MoveIt 2 + cuMotion / RoboDK / Force Guard"]
    Safety --> Arm["Industrial Robot Arm / Cobot<br/>(6-7 DoF + Gripper / F/T Sensor)"]
```

---

## Repository Map

| Section | File | What You Will Find |
| :--- | :--- | :--- |
| **1. VLM & VLA Models** | [`docs/01-vlm-and-vla-models.md`](docs/01-vlm-and-vla-models.md) | 2024–2026 landscape: Gemini Robotics / ER, $\pi_0$ & $\pi_{0.5}$, NVIDIA GR00T N1, OpenVLA / OFT / FAST, SmolVLA, MolmoAct, Microsoft VITRA, Qwen2.5/3-VL, plus architectural comparison tables. |
| **2. Physical Tags & Calibration** | [`docs/02-tags-fiducials-and-calibration.md`](docs/02-tags-fiducials-and-calibration.md) | AprilTag 3 vs. ArUco/ChArUco vs. iMarkers, eye-in-hand vs. eye-to-base hand-eye calibration (`easy_handeye2`, `moveit_calibration`, `isaac_ros_apriltag`), and UMI tag-tracked demonstration pipelines. |
| **3. Visual Prompting & 6-DoF Grounding** | [`docs/03-visual-prompting-and-grounding.md`](docs/03-visual-prompting-and-grounding.md) | Set-of-Mark (SoM), MOKA, PIVOT, ReKep, RoboPoint, CoPa, VoxPoser, SpatialVLM, Grounded-SAM-2, FoundationPose, and GraspGen / GraspGen-X. |
| **4. Industrial Arm Architectures** | [`docs/04-industrial-arm-architectures.md`](docs/04-industrial-arm-architectures.md) | Production patterns for 6-DoF/7-DoF arms: System-2 (VLM) + System-1 (deterministic planner/policy), ROS 2 + MoveIt 2 + cuMotion, NVIDIA Isaac Lab, LeRobot, RoboDK, and safety boundaries. |
| **5. Datasets, Simulators & Benchmarks** | [`docs/05-datasets-benchmarks-and-sim.md`](docs/05-datasets-benchmarks-and-sim.md) | DROID, AgiBot World, ManiSkill3, SIMPLER, RoboCasa, LIBERO (-Dynamic/-Industry), IndustReal, Factory, FORGE, RUABench, and RoboWM-Bench. |
| **Curated Paper Index** | [`papers/curated-papers.csv`](papers/curated-papers.csv) | Machine-readable CSV catalog of verified arXiv papers, publication years, categories, and official repositories. |
| **Engineering Templates** | [`templates/`](templates/) | JSON-grounded VLM manipulation prompt contract ([`vlm_manipulation_prompt.md`](templates/vlm_manipulation_prompt.md)) and declarative cell pipeline config ([`hybrid_pipeline_spec.yaml`](templates/hybrid_pipeline_spec.yaml)). |
| **Reference Prototypes** | [`examples/`](examples/) | Lightweight Python scripts for ArUco/ChArUco 6-DoF tag pose extraction ([`detect_fiducial_tags.py`](examples/detect_fiducial_tags.py)) and Set-of-Mark visual tag overlays ([`som_visual_prompt_overlay.py`](examples/som_visual_prompt_overlay.py)). |

---

## Key Research Shifts (2025–2026)

- **Dual-System Control (System 2 + System 1):** High-level VLMs reason at 0.5–5 Hz over camera frames and visual tags, while fast flow-matching / diffusion action heads or classical motion planners (MoveIt 2 + cuMotion) execute smooth, collision-free trajectories at 30–500 Hz.
- **Continuous Flow-Matching & Action Compression:** Tokenized discrete actions (early RT-2 / OpenVLA) have shifted toward **flow matching** ($\pi_0$, $\pi_{0.5}$, GR00T N1, SmolVLA), **FAST** frequency-space tokenization, and **OpenVLA-OFT** parallel continuous decoding.
- **Visual Prompting Beats Raw Coordinate Regression:** Overlaying explicit discrete tags (SoM mask IDs, keypoint indices, or workspace grids) onto RGB images significantly improves spatial grounding accuracy on general VLMs without retraining.
- **Hybrid Metric Anchoring in Factories:** Pure end-to-end VLAs remain hard to certify for sub-millimeter industrial assembly; industrial cells pair VLMs with **calibrated fiducial markers**, **zero-shot 6-DoF pose estimators** (FoundationPose), **cross-embodiment grasp generators** (GraspGen-X), and **force-guided compliance** (FORGE).
- **Edge & Affordable Robotics:** Open-weight compact models (SmolVLA, VLA-Adapter, Qwen2.5-VL 3B/7B) combined with Hugging Face LeRobot and GPU simulation (Isaac Lab, ManiSkill3) enable reproducible research on single-GPU setups.

---

## Quick Start with Reference Examples

```bash
cd examples
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Generate a Set-of-Mark (SoM) tagged image + tag registry JSON for a VLM prompt
python3 som_visual_prompt_overlay.py --demo --output-dir outputs/som_demo

# 2. Detect ArUco fiducial tags and export 6-DoF poses (in camera frame) for metric grounding
python3 detect_fiducial_tags.py --demo --output-dir outputs/aruco_demo
```

See [`examples/README.md`](examples/README.md) for camera calibration inputs, ROS 2 frame conventions, and integration with VLM APIs.

---

## Contributing & Maintenance

This repository is actively maintained as a structured research reference. Contributions adding verified 2025–2026 papers, reproducible benchmarks, industrial calibration notes, or ROS 2 / MoveIt 2 / RoboDK adapters are welcome—please include direct arXiv or official repository links and update [`papers/curated-papers.csv`](papers/curated-papers.csv).
