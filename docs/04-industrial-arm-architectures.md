# 04. Industrial Robotic Arm & Workcell Integration Architectures

Deploying VLMs and visual manipulation on real 6-DoF / 7-DoF robotic arms (Universal Robots, ABB, FANUC, KUKA, Franka, xArm, Kinova) requires separating **probabilistic AI reasoning** from **deterministic motion planning and safety control**.

---

## 1. The Production Hybrid Architecture (System 2 + Deterministic Core)

```mermaid
flowchart TB
    subgraph S2["System 2: Semantic & Visual Reasoning (0.5 - 2 Hz)"]
        Operator["Operator / MES Order"] --> VLM["VLM Reasoner<br/>(Qwen2.5-3-VL / Gemini Robotics-ER)"]
        SoM["Dual-Tag Scene Annotator<br/>Physical Fiducials (F#) + SoM Objects (O#)"] --> VLM
        VLM -->|"Structured JSON Plan<br/>(pick_tag, place_tag, constraints)"| Validator["Schema & Precondition Validator"]
    end

    subgraph Metric["Metric 3D Perception (15 - 60 Hz)"]
        RGBD["Calibrated RGB-D / Stereo<br/>(Eye-in-Hand + Eye-to-Base)"] --> TagDet["AprilTag 3 / ArUco / ChArUco<br/>(isaac_ros_apriltag)"]
        RGBD --> Pose["FoundationPose (CAD / Model-Free)<br/>+ GraspGen / GraspGen-X"]
        TagDet -->|"T_base_cam & T_base_fixture"| Pose
    end

    subgraph S1["System 1: Deterministic Motion & Safety (100 - 1000 Hz)"]
        Validator --> Planner["MoveIt 2 + NVIDIA cuMotion<br/>or RoboDK Offline/Online Cell"]
        Pose -->|"Verified SE(3) Grasp & Place Poses"| Planner
        Planner -->|"Collision-Free Joint Trajectory"| Guard["Safety Envelope & F/T Monitor<br/>ISO 10218 / ISO/TS 15066"]
        Guard --> Controller["Robot Controller & Gripper<br/>(ros2_control / RTDE / EGM / RDK)"]
    end

    Controller -.->|"Post-Action Image + Gripper Width / F/T"| VLM
```

### Why This Split Works on the Factory Floor
1. **Zero Hallucinated Coordinates:** The VLM never sends raw joint angles or arbitrary XYZ coordinates directly to the robot controller. It selects verified tag IDs (`O#` / `F#`) and high-level skill parameters.
2. **Hard Collision & Workspace Guarantees:** Every trajectory passes through a deterministic collision-aware motion planner (MoveIt 2 + cuMotion, or RoboDK virtual cell checks) with static cell geometry and live depth/nvblox obstacle maps.
3. **Closed-Loop Visual Verification:** After pick/place execution, the camera captures a verification frame + gripper width / force-torque reading so the VLM (or a lightweight verifier) confirms task success or triggers structured recovery.

---

## 2. Core Software Ecosystems for Robotic Arms

### 2.1 ROS 2 + MoveIt 2 + NVIDIA cuMotion
- **MoveIt 2:** De-facto open-source kinematics, collision checking, and motion-planning framework for ROS 2 manipulators.
- **NVIDIA `isaac_ros_cumotion`** ([`NVIDIA-ISAAC-ROS/isaac_ros_cumotion`](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_cumotion)): Drop-in CUDA-accelerated motion planner (evolved from `cuRobo`) that replaces slow CPU sampling planners (OMPL) inside MoveIt 2, generating smooth, collision-free trajectories in milliseconds while incorporating live 3D obstacle ESDFs (via `nvblox`) and attached workpiece geometry.
- **Isaac ROS Perception Stack:** Hardware-accelerated `isaac_ros_apriltag`, `isaac_ros_foundationpose`, and `isaac_ros_nvblox` run natively on NVIDIA Jetson Orin / RTX industrial PCs.

### 2.2 NVIDIA Isaac Lab (Sim-to-Real & Contact-Rich Assembly)
- **Isaac Lab:** Modular GPU-parallelized framework built on NVIDIA Isaac Sim for reinforcement learning, imitation learning, and synthetic data generation (SDG) across thousands of parallel workcells.
- **Contact-Rich Industrial Assembly:**
  - **Factory** & **IndustReal:** High-fidelity SDF contact simulation and RL sim-to-real transfer for tight-tolerance peg-in-hole and gear assembly.
  - **FORGE** ([arXiv:2408.04587](https://arxiv.org/abs/2408.04587) · [Project Page](https://noseworm.github.io/forge/)): Force-guided exploration under high pose uncertainty for nut threading, gear meshing, and snap-fit connectors—bridging vision inaccuracy with compliant force control.

### 2.3 Hugging Face LeRobot (Affordable Arms & Imitation Learning)
- **[`huggingface/lerobot`](https://github.com/huggingface/lerobot):** Standardized PyTorch dataset format, hardware drivers (including low-cost arms like SO-101 / SO-ARM101 alongside industrial bridges), and policy training for **ACT**, **Diffusion Policy**, **SmolVLA**, and **$\pi_0$** via `openpi`.
- Enables rapid collection of 50–200 real demonstrations for messy sub-tasks (e.g., kitting soft pouches or cable routing) where CAD-based geometric planning struggles.

### 2.4 RoboDK & Offline Programming (OLP) Bridges
- For legacy industrial arms (ABB, FANUC, KUKA, Yaskawa, Stäubli) where native ROS 2 real-time drivers are restricted or plant IT requires vendor-certified post-processors:
  - Use **RoboDK** as the digital twin, kinematic validator, collision checker, and vendor post-processor generator.
  - Couple an **MCP / FastAPI AI tool server** + VLM visual perception node to query scene state, detect fiducial tags, validate reachability/singularities in simulation, and dispatch verified pick-and-place programs to the real controller.

---

## 3. Camera Placement Trade-Offs

| Configuration | Advantages | Limitations | Typical Pairing |
| :--- | :--- | :--- | :--- |
| **Eye-to-Base (Overhead / Static)** | Sees the entire workcell simultaneously; stable calibration; ideal for VLM global scene understanding and Set-of-Mark tagging. | Occluded by the robot arm itself during grasp; lower pixel resolution on small parts. | Overhead RGB-D for VLM + SoM + workspace AprilTags. |
| **Eye-in-Hand (Wrist-Mounted)** | Moves around occlusions; high resolution close-up on target part/connector; active viewpoint inspection. | Cable routing / inertia on wrist; loses global context when close to workpiece; needs motion-free capture windows. | Wrist RGB-D for close-range AprilTag lock, FoundationPose, and post-grasp verification. |
| **Dual-Camera Hybrid (Recommended)** | Global VLM reasoning from static overhead view + sub-millimeter local refinement from wrist camera. | Requires calibrating two cameras into `robot_base` (and keeping both synchronized). | **Gold standard for industrial VLM + Tag cells.** |

---

## 4. Industrial Safety & Verification Checklist

Before allowing any VLM/VLA-driven command to execute on physical hardware:

- [ ] **Deterministic Workspace Geofence:** Clamp every target pose $(x, y, z, R)$ inside a hard-coded safe bounding box and orientation cone independent of the AI model.
- [ ] **Approach / Retreat Waypoints:** Never command direct point-to-point motion into a bin; enforce pre-grasp approach vectors ($+80\text{–}150\text{ mm}$ along tool $-Z$) and vertical retreat paths.
- [ ] **Confidence & Depth Sanity Gate:** Reject poses if fiducial reprojection error exceeds threshold, depth patch has $>30\%$ invalid NaN pixels, or FoundationPose / GraspGen score falls below minimum threshold.
- [ ] **Force/Torque & Collision Guard:** Enforce hard F/T stop thresholds on contact-rich moves; comply with **ISO 10218** (industrial robots) and **ISO/TS 15066** (collaborative robot force/speed limits).
- [ ] **Human-in-the-Loop Escalation:** When the VLM reports ambiguity (`confidence < threshold` or missing target tag), pause cleanly and request operator confirmation rather than guessing.
