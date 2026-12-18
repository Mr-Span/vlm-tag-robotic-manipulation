# 01. Vision-Language (VLM) & Vision-Language-Action (VLA) Models for Robotic Manipulation (2024–2026)

Vision-Language Models (VLMs) and Vision-Language-Action (VLA) models have rapidly evolved from slow, discretized action-token predictors into **dual-system embodied reasoners** and **continuous flow-matching motor policies**.

---

## 1. Architectural Taxonomy

Modern manipulation architectures cluster into three operational paradigms:

| Paradigm | How It Works | Typical Frequency | Best Fit for Robotic Arms |
| :--- | :--- | :--- | :--- |
| **Modular VLM + Classical Planner** | Pretrained VLM interprets RGB (+ visual tags) and outputs target IDs, keypoints, or task plans; 6-DoF pose estimator + MoveIt 2 / RoboDK executes. | VLM: 0.2–2 Hz<br/>Planner/Control: 100–500 Hz | Industrial workcells requiring deterministic safety, CAD/fixture compliance, and sub-millimeter tolerances. |
| **Hierarchical Dual-System (System 2 + System 1)** | Slow VLM backbone reasons about semantics, task state, and subgoals; fast diffusion or flow-matching expert outputs continuous action chunks. | System 2: 1–5 Hz<br/>System 1: 20–50 Hz | Generalist multi-step manipulation, dexterous grasping, and mixed open-world + structured cells. |
| **Monolithic End-to-End VLA** | Single multimodal backbone directly maps `(RGB, proprioception, language)` to tokenized or continuous motor actions. | 5–50 Hz (with FAST/OFT) | Research platforms, imitation learning from teleoperation/UMI, rapid fine-tuning on new skills. |

---

## 2. Flagship Models & Papers (2024–2026)

### 2.1 Generalist & Enterprise VLA Systems

| Model | Organization | Year | Core Architecture / Innovation | Paper / Code |
| :--- | :--- | :--- | :--- | :--- |
| **Gemini Robotics / Gemini Robotics-ER** | Google DeepMind | 2025–2026 | Embodied Reasoning (ER) VLM for spatial understanding, 2D/3D pointing, grasp prediction, and zero-shot trajectory/code generation; paired with cross-embodiment motor policies and Gemini Robotics 1.5 motion transfer. | [arXiv:2503.20020](https://arxiv.org/abs/2503.20020) |
| **$\pi_0$ (pi0)** | Physical Intelligence | 2024–2025 | Flow-matching action expert attached to a PaliGemma 3B VLM backbone; produces smooth 50 Hz continuous multi-DoF trajectories across diverse embodiments. | [arXiv:2410.24164](https://arxiv.org/abs/2410.24164) · [openpi](https://github.com/Physical-Intelligence/openpi) |
| **$\pi_{0.5}$ (pi0.5)** | Physical Intelligence | 2025 | Co-trained on heterogeneous web, verbal subtask, and cross-robot data for open-world generalization in unseen environments via hierarchical reasoning + flow matching. | [arXiv:2504.16054](https://arxiv.org/abs/2504.16054) · [openpi](https://github.com/Physical-Intelligence/openpi) |
| **Isaac GR00T N1** | NVIDIA | 2025–2026 | Open dual-system foundation model (System 2 VLM reasoning + System 1 diffusion transformer action head) trained on real robot data, synthetic Isaac trajectories, and human video. | [arXiv:2503.14734](https://arxiv.org/abs/2503.14734) · [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) |
| **MolmoAct** | Allen Institute for AI (Ai2) | 2025–2026 | Open-science Action Reasoning Model built on Molmo; reasons explicitly in 3D/image space (depth-aware visual reasoning tokens + visual trajectory traces) before generating actions. | [arXiv:2508.07917](https://arxiv.org/abs/2508.07917) |
| **Microsoft VITRA** | Microsoft Research | 2025–2026 | Pretrains a 3B VLA (PaliGemma 2 base) on 1M+ in-the-wild human hand interaction episodes, treating human hands as dexterous end-effectors for zero-shot transfer. | [microsoft/VITRA](https://github.com/microsoft/VITRA) |

### 2.2 Open-Source, Fast & Edge-Friendly VLAs

| Model / Method | Year | Key Contribution | Paper / Code |
| :--- | :--- | :--- | :--- |
| **OpenVLA** | 2024 | Open-weight 7B VLA trained on 970k Open X-Embodiment episodes; became the baseline open-source VLA ecosystem. | [arXiv:2406.09246](https://arxiv.org/abs/2406.09246) · [openvla/openvla](https://github.com/openvla/openvla) |
| **FAST** | 2025 | Frequency-space Action Sequence Tokenization (DCT + BPE compression) enabling high-frequency dexterous tasks with autoregressive VLAs and major inference speedups. | [arXiv:2501.09747](https://arxiv.org/abs/2501.09747) · [HF Tokenizer](https://huggingface.co/lerobot/fast-action-tokenizer) |
| **OpenVLA-OFT** | 2025 | Optimized Fine-Tuning recipe replacing autoregressive token decoding with parallel decoding + continuous L1 action heads + action chunking (25–50x faster inference & higher success). | [arXiv:2502.19645](https://arxiv.org/abs/2502.19645) · [moojink/openvla-oft](https://github.com/moojink/openvla-oft) |
| **SmolVLA** | 2025 | Compact, community-accessible VLA integrated with Hugging Face LeRobot; supports asynchronous inference and runs on single consumer GPUs or edge robotics computers. | [arXiv:2506.01844](https://arxiv.org/abs/2506.01844) · [LeRobot](https://github.com/huggingface/lerobot) |
| **VLA-Adapter** | 2025–2026 | Parameter-efficient bridge paradigm targeting tiny-scale edge-deployable VLAs without heavy pretraining cost. | [OpenHelix-Team/VLA-Adapter](https://github.com/OpenHelix-Team/VLA-Adapter) |
| **OptimusVLA** | 2025–2026 | Dual-memory augmented VLA combining global priors with local temporal consistency for long-horizon manipulation. | [iLearn-Lab/CVPR-OptimusVLA](https://github.com/iLearn-Lab/CVPR-OptimusVLA) |
| **StarVLA** | 2025–2026 | Modular "Lego-like" engineering codebase for training and comparing VLA, SmolVLA, and World-Action variants. | [starVLA/starVLA](https://github.com/starVLA/starVLA) |

### 2.3 General-Purpose VLMs Used as Manipulation "Brains"

When an industrial cell uses a **modular** pipeline (VLM + visual tags + FoundationPose + MoveIt 2), general-purpose VLMs with strong **native 2D grounding** (bounding boxes and point coordinates) are often preferred over end-to-end VLAs:

- **Qwen2.5-VL / Qwen3-VL:** Strong open-weight native coordinate/point grounding, structured JSON output, and multi-image/video reasoning; widely deployed locally on RTX-class or Jetson Orin workstations.
- **Gemini 2.5 / Gemini Robotics-ER:** Native pointing, 3D bounding-box estimation, spatial affordance queries, and visual task verification via API.
- **Molmo / RoboPoint:** Open-weight pointing-first VLMs explicitly designed to output accurate 2D affordance points from language instructions.

---

## 3. Action Representation Evolution

```mermaid
flowchart LR
    A["Discrete Action Bins<br/>(RT-2, OpenVLA 2024)<br/>Slow AR decoding, quantization jitter"] --> B["Compressed Frequency Tokens<br/>(FAST 2025)<br/>DCT + BPE for high-Hz trajectories"]
    A --> C["Parallel Continuous Heads<br/>(OpenVLA-OFT 2025)<br/>Action chunking + L1/MSE regression"]
    A --> D["Flow Matching / Diffusion Experts<br/>(pi0, pi0.5, GR00T N1, SmolVLA)<br/>Multimodal continuous distributions"]
```

### Practical Selection Guide for Robotic Arms

1. **Need sub-millimeter precision on rigid industrial parts (assembly, bin picking, CNC tending)?**
   Do **not** rely on an end-to-end VLA to regress millimeter poses directly from RGB. Use a **VLM for semantic intent + visual-tag selection**, paired with **AprilTag/ChArUco calibration + FoundationPose + MoveIt 2 / cuMotion**.
2. **Need compliant, contact-rich, or deformable manipulation (cables, packaging, cloth, variable-friction insertion)?**
   Use a **flow-matching VLA** (`openpi`, `SmolVLA`, `GR00T N1`) fine-tuned on domain demonstrations (teleop or UMI), or RL force-guided policies (**FORGE / IndustReal**).
3. **Constrained to on-premise edge hardware (no cloud latency or data egress)?**
   Combine local **Qwen2.5-VL (3B/7B)** or **SmolVLA / OpenVLA-OFT** with hardware-accelerated perception (`isaac_ros_apriltag`, TensorRT FoundationPose).

---

## 4. Recommended Survey & Tracking Hubs

- [`ai4s-research/awesome-vision-language-action`](https://github.com/ai4s-research/awesome-vision-language-action) — Active 2025–2026 VLA tracker covering flow-matching, world-action models, and real-time inference.
- [`Muhayyuddin/VLAs`](https://github.com/Muhayyuddin/VLAs) — Structured catalog of 100+ VLA models, datasets, and simulators.
