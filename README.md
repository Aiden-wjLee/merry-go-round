# Merry-Go-Round: Safe Control of Decentralized Multi-Robot Systems with Deadlock Prevention

This repository contains the official implementation of **Merry-Go-Round (MGR)**, a framework for the safe and deadlock-free control of decentralized multi-robot systems.

This work has been published in the **IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS) 2025**.

## 🔗 Links
- **Project Page:** [https://wjlee.kr/MGR](https://wjlee.kr/MGR)
- **Paper:** [Arxiv](https://arxiv.org/abs/2503.05848), [IEEE](https://ieeexplore.ieee.org/document/11245826)

---

## 📝 Todo
- [ ] The detailed information and contents related to the [arXiv:2503.05848](https://arxiv.org/abs/2503.05848) paper will be **updated soon**. Please stay tuned for further updates regarding the full manuscript and supplementary materials.

---

## ⚙️ Installation

Requires Python 3.11+ and a display (the simulator opens a PyQt5 window).

```bash
conda create -n mgr python=3.11 -y
conda activate mgr
pip install -r requirements.txt
```

---

## 🚀 Usage

```bash
python main.py --instance <path-to-yaml>
```

Examples, one per environment type (60 robots each):

```bash
# Circular obstacles
python main.py --instance ./instances/circle_maps/CircleEnv15/agents60/CircleEnv_15_60_0.yaml

# Rectangular obstacles
python main.py --instance ./instances/rect_maps/RectEnv15/agents60/RectEnv_15_60_0.yaml

# Obstacle-free
python main.py --instance ./instances/Free_maps/agents60/Free_0_60_0.yaml

# Position swap
python main.py --instance ./instances/swap_maps/agents60/Free_Swap_18_60_0.yaml
```

Sweep a whole family:

```bash
for f in ./instances/rect_maps/RectEnv15/agents60/*.yaml; do
  python main.py --instance "$f"
done
```

A run ends when all robots reach their goals or after 120 simulated seconds. Press `Esc` or `Q` to stop early. Metrics and a video recording are written to `experiment_result/` and `Video_MGR/`.

---

## 📂 Instances

| Environment | Path | Robots (N) | Instances per N |
|---|---|---|---|
| Circle | `instances/circle_maps/CircleEnv15/agents<N>/` | 20, 40, 60, 80, 100 | 20 |
| Rect | `instances/rect_maps/RectEnv15/agents<N>/` | 20, 40, 60, 80 | 20 |
| Free | `instances/Free_maps/agents<N>/` | 20, 40, 60, 80, 100, 120 | 20 |
| Swap | `instances/swap_maps/agents<N>/` | 20, 40, 60 | 1 |

Each instance specifies `agentNum`, `startPoints`, `goalPoints`, and `obstacles` on a 40 × 40 grid, rescaled to a 16 m world at load time.

> The environment type is inferred from the instance **path** (`Rect` / `Circle` substrings). Keep the `RectEnv15` / `CircleEnv15` directory names when reorganizing instances, otherwise obstacles are silently ignored.

---

## 📌 Note on the Implementation

The algorithm in this repository is the same as the one described in the paper. The code itself has been cleaned up and refined since the paper was submitted.

---

## 📖 Citation

```bibtex
@INPROCEEDINGS{11245826,
  author={Lee, Wonjong and Sim, Joonyeol and Kim, Joonkyung and Jo, Siwon and Luo, Wenhao and Nam, Changjoo},
  booktitle={2025 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)}, 
  title={Merry-Go-Round: Safe Control of Decentralized Multi-Robot Systems with Deadlock Prevention}, 
  year={2025},
  volume={},
  number={},
  pages={4589-4595},
  keywords={Uncertainty;Robot kinematics;Prevention and mitigation;System recovery;Robot sensing systems;Safety;Peer-to-peer computing;Collision avoidance;Robots;Standards},
  doi={10.1109/IROS60139.2025.11245826}
}
```

---

## 📄 License

Released under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attribution.
