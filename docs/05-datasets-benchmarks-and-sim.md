# 05. Datasets, Simulators & Evaluation Benchmarks (2024–2026)

Reproducible evaluation of visual manipulation systems requires testing across **static semantic benchmarks**, **sim-to-real visual fidelity suites**, **dynamic latency-aware tasks**, and **contact-rich industrial assembly**.

---

## 1. Large-Scale Real-World Manipulation Datasets

| Dataset | Scale & Hardware | Highlights | Links |
| :--- | :--- | :--- | :--- |
| **DROID** (Distributed Robot Interaction Dataset) | ~76k trajectories (~350 hrs), 564 scenes, 86 tasks; standardized Franka Panda 7-DoF + ZED 2 rigs. | Gold-standard real-world dataset for fine-tuning and evaluating generalist VLAs across diverse lighting and camera viewpoints. | [arXiv:2403.12945](https://arxiv.org/abs/2403.12945) · [Project Site](https://droid-dataset.github.io) |
| **AgiBot World (Colosseo)** | 1M+ trajectories across industrial, commercial, domestic, and lab tasks; dual-arm robots with RGB-D, LiDAR, IMU, and force/tactile telemetry. | Industrial-scale multi-modal dataset and platform designed for high-reliability bimanual manipulation and generalist embodied agents. | [arXiv:2503.06669](https://arxiv.org/abs/2503.06669) · [AgiBot-World](https://github.com/AgiBot-World/AgiBot-World) |
| **Open X-Embodiment (OXE)** | 1M+ trajectories spanning 22+ robot embodiments from global robotics labs. | Foundational cross-embodiment pretraining corpus used by OpenVLA, Octo, and modern VLA backbones. | [Project Site](https://robotics-transformer-x.github.io/) |
| **Microsoft VITRA Human Video Corpus** | 1M+ unscripted in-the-wild human hand interaction episodes. | Treats human hands as dexterous end-effectors for scalable pretraining of zero-shot manipulation VLAs. | [microsoft/VITRA](https://github.com/microsoft/VITRA) |

---

## 2. Simulation Platforms & Manipulation Benchmarks

| Benchmark / Simulator | Core Focus | Why It Matters for Robotic Arms | Links |
| :--- | :--- | :--- | :--- |
| **ManiSkill3** | GPU-parallelized SAPIEN simulation & rendering (tens of thousands of RGB-D FPS on one GPU). | Supports heterogeneous robot arms, mobile manipulators, and rapid synthetic data generation for visual policies. | [maniskill.ai](https://maniskill.ai) · [mani-skill/ManiSkill](https://github.com/mani-skill/ManiSkill) |
| **NVIDIA Isaac Lab** | Modular GPU physics + RTX ray-traced simulation built on Isaac Sim. | Industry standard for sim-to-real robotic arm RL, synthetic vision datasets, and LeRobot / GR00T integration. | [NVIDIA Isaac Lab](https://github.com/isaac-sim/IsaacLab) |
| **SIMPLER** | Real-to-sim visual matching for evaluating policies trained on real robot distributions. | High correlation between simulated and physical robot success rates; catches visual domain-shift failures before hardware runs. | [simpler-env.github.io](https://simpler-env.github.io) · [simpler-env/SIMPLER](https://github.com/simpler-env/SIMPLER) |
| **LIBERO** (+ *LIBERO-Dynamic* / *LIBERO-Industry*) | Lifelong multi-task robot learning; newer 2025–2026 extensions add moving targets, inference latency effects, and manufacturing process constraints. | Standard benchmark for comparing OpenVLA, OpenVLA-OFT, $\pi_0$, SmolVLA, and MolmoAct. | [Lifelong-Robot-Learning/LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) |
| **RoboCasa** | Large-scale interactive household scenes built on `robosuite`. | Evaluates long-horizon, multi-step semantic manipulation across diverse object assets. | [robocasa.github.io](https://robocasa.github.io) · [robocasa/robocasa](https://github.com/robocasa/robocasa) |
| **Factory / IndustReal / FORGE** | Contact-rich, tight-tolerance industrial assembly (peg-in-hole, gear meshing, nut threading, snap-fits). | Directly measures sub-millimeter assembly robustness under pose estimation uncertainty and force limits. | [FORGE arXiv:2408.04587](https://arxiv.org/abs/2408.04587) |

---

## 3. Emerging 2025–2026 Evaluation Trends

Traditional tabletop success rates hide failure modes that matter in industrial deployment. Recent 2025–2026 evaluation suites explicitly measure:

- **Real-Time Inference Latency & Moving Targets (`RUABench`, `LIBERO-Dynamic`):** Quantifies how VLM latency (300 ms–2 s) degrades manipulation when conveyors or target parts move during reasoning.
- **Perturbation Resilience & Cluttered Safety (`RoboPRO`):** Evaluates obstacle-aware planning, unexpected human/object perturbations, and collision avoidance metrics.
- **World-Model Physical Executability (`RoboWM-Bench`, CVPR 2026):** Tests whether predicted future video rollouts from video world models correspond to physically feasible robot arm trajectories.
- **VLA Safety & Robustness Reviews (2026):** Systematic red-teaming of prompt injection, visual spoofing/occlusion, and out-of-distribution kinematic commands in physical deployments.

---

## 4. Recommended Evaluation Protocol for Your Own Robot Cell

When benchmarking a Tag + VLM manipulation stack on an industrial arm, report **five metrics**, not just binary task success:

1. **Calibration Residual Error (mm / deg):** Measured via physical TCP touch-test on a verification AprilTag/ChArUco target.
2. **Semantic Grounding Precision (%):** Percentage of trials where the VLM selects the exact intended object/fixture tag (`O#` / `F#`) without hallucination.
3. **6-DoF Pose & Grasp Execution Success (%):** Percentage of valid grasps executed without slip, collision, or IK failure.
4. **End-to-End Cycle Time & Latency Breakdown (ms):** Separate perception, VLM inference, motion planning, and physical execution times.
5. **Recovery Rate (%):** Ability to detect a missed grasp via visual/gripper feedback and successfully re-attempt within safety bounds.
