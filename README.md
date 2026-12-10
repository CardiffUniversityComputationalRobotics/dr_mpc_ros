# DR-MPC Local Planner for ROS 2

This is a ROS 2 adaptation of DR-MPC, a social navigation method presented in the paper [DR-MPC: Deep Residual Model Predictive Control for Real-World Social Navigation](https://arxiv.org/abs/2410.10646) (IEEE RA-L 2025). The method and the MPC and policy code belong to its authors, whose [original implementation](https://github.com/James-R-Han/DR-MPC) trains and evaluates DR-MPC in its own simulator. This package wraps it as a ROS 2 Humble node so that it can be run and benchmarked in [`social_nav_benchmark`](https://github.com/CardiffUniversityComputationalRobotics/social_nav_benchmark). Check the [Cite the Original Paper](#cite-the-original-paper) section in case you use this planner for your research or work.

DR-MPC blends a path-tracking Model Predictive Controller (MPC) with a human-avoidance action learned by deep reinforcement learning. The robot starts from the MPC behaviour and gradually learns to interact with the people around it, which makes training safer and faster than learning from scratch. To understand more about how the method works, you are highly encouraged to take a look at the paper.

The package is composed of:

- `dr_mpc_node`: feeds the MPC and the policy from the robot topics and sends the resulting velocities to the robot.
- `observation.py`: rebuilds the inputs that the original simulator provided, that is, the evenly spaced reference path, the robot location on it, and the rolling histories of the robot and the people. It is kept free of ROS and torch so that it can be checked on its own.

DR-MPC is a local planner, so it runs behind the [`esc_move_base`](https://github.com/CardiffUniversityComputationalRobotics/esc-nav-stack) framework in the same way as the other local planners of the benchmark: `esc_move_base_mapping` builds the map, `esc_move_base_planning` finds the global path, and `dr_mpc_node` tracks that path while avoiding the people around the robot.

The MPC and the policy are not copied into this package. The node imports them from the DR-MPC checkout set in `dr_mpc_path`.

```mermaid
flowchart LR
    benchmark[social_nav_benchmark]
    sim[Simulation / robot]
    pedsim[pedsim_simulator]
    mapper[esc_move_base_mapper]
    planner[esc_move_base_planner]
    drmpc[dr_mpc_node]

    benchmark -->|"/goal_pose"| planner
    benchmark -->|"/goal_pose, /stop_motion"| drmpc
    mapper -.->|"grid map service"| planner
    planner -->|"/esc_move_base_planner/solution_path"| drmpc
    sim -->|"/odom_groundtruth"| drmpc
    pedsim -->|"/pedsim_simulator/simulated_agents"| drmpc
    drmpc -->|"/cmd_vel"| sim
    drmpc -->|"/goal_reached"| benchmark
```

- [DR-MPC Local Planner for ROS 2](#dr-mpc-local-planner-for-ros-2)
  - [Requirements](#requirements)
  - [Installation](#installation)
  - [Usage](#usage)
  - [DR-MPC Local Planner (`dr_mpc_node`)](#dr-mpc-local-planner-dr_mpc_node)
    - [Parameters](#parameters)
    - [Subscribers](#subscribers)
    - [Publishers](#publishers)
  - [Training a Policy](#training-a-policy)
  - [Differences From the Original Implementation](#differences-from-the-original-implementation)
  - [Cite the Original Paper](#cite-the-original-paper)

## Requirements

- ROS 2 Humble on Ubuntu 22.04 (Python 3.10).
- The [DR-MPC repository](https://github.com/James-R-Han/DR-MPC).
- [pysteam](https://github.com/utiasASRL/pysteam), cloned inside the DR-MPC checkout, and `pylgmath` (`asrl-pylgmath` on PyPI). The MPC is an SE(3) least-squares problem solved with them.
- `esc_move_base_msgs`, from [`esc-nav-stack`](https://github.com/CardiffUniversityComputationalRobotics/esc-nav-stack) (`humble-devel` branch), and `pedsim_msgs`, from [`pedsim_ros`](https://github.com/CardiffUniversityComputationalRobotics/pedsim_ros), in the same workspace.
- Python packages: `torch`, `numpy`, `scipy` and `matplotlib`.
- A GPU is optional. It is only used by the policy, see `device`.

## Installation

**1. DR-MPC and pysteam.** pysteam has to be cloned inside the DR-MPC checkout, which is where the original implementation expects it, and the node refuses to start without it:

```bash
git clone https://github.com/James-R-Han/DR-MPC.git ~/DR-MPC
git clone https://github.com/utiasASRL/pysteam.git ~/DR-MPC/pysteam
```

**2. Python dependencies.** Install them in the Python environment that colcon builds with, since colcon writes that interpreter into the shebang of the node:

```bash
python3 -m pip install asrl-pylgmath
```

**3. This package.** With it, `esc_move_base_msgs` and `pedsim_msgs` in the `src` folder of the workspace:

```bash
cd ~/ros2_ws
colcon build --packages-up-to dr_mpc_ros
source install/setup.bash
```

If the checkout is not at `/home/steven/DR-MPC`, set `dr_mpc_path` in the parameters file.

**4. A policy, for the learned half.** The authors release no trained weights, since DR-MPC is trained online. With `model_checkpoint` empty the node runs the **path-tracking MPC alone**, which is DR-MPC with α = 0 and a usable baseline on its own. To benchmark the full method, train a policy as explained in [Training a Policy](#training-a-policy) and set `model_checkpoint`.

## Usage

The node is meant to be launched by `social_nav_benchmark`, which starts it together with the esc mapper and global planner, and configures it with `social_nav_benchmark/config/nav_stacks/dr_mpc_nav_stack/dr_mpc_params.yaml`:

```bash
ros2 launch social_nav_benchmark benchmark.launch.py \
  nav_stack:=dr_mpc version:=office robot:=stretch \
  max_n_runs:=125 max_run_time:=200.0 use_gazebo_gui:=false use_rviz:=true \
  enable_odom_tf:=false x_pose:=1.0 y_pose:=1.0
```

The metrics recorder appends its results to `social_nav_benchmark/results/dr_mpc_planner/` and does not create that folder, so it has to exist before the first run.

To run the node on its own, pass the parameters file explicitly:

```bash
ros2 run dr_mpc_ros dr_mpc_node --ros-args \
  --params-file /absolute/path/to/dr_mpc_params.yaml
```

At start-up the node logs whether it runs the `MPC only, no policy checkpoint` or the `MPC + learned policy`. The robot does not move without a global path on `goal_path_topic`.

The observation helpers have a self-check:

```bash
python3 dr_mpc_ros/observation.py
```

## DR-MPC Local Planner (`dr_mpc_node`)

This node is in charge of tracking the global path while avoiding the people around the robot. It works as follows:

1. Every global path is resampled into a reference path of nodes `node_separation` apart, each with a position and a heading, with the goal always as the last node. It is published on `reference_path_topic`.
2. At every control step (`planning_rate`), the robot is located on the reference path, and its pose, the last command, and the positions of the social agents are pushed into rolling histories of `lookback` steps.
3. The path-tracking MPC solves for `mpc_horizon` actions along the reference path.
4. Without a policy, the first MPC action is sent to the robot. With a policy, the policy takes the path state, the MPC actions and the robot and people histories in the robot frame (the `max_humans` closest people first), and blends the MPC action with its learned human-avoidance action.
5. The command is clipped to `[0, v_max]` and `[-w_max, w_max]`, so the robot never reverses.

The robot stops when it gets within `goal_tolerance` of the goal, when `True` is received on `stop_motion_topic`, while there is no global path for the current goal, and for one step whenever the MPC solve fails. Every new goal resets the histories and the MPC, since the benchmark respawns the robot between runs.

### Parameters

The defaults are the values in the node, and `dr_mpc_params.yaml` in the benchmark uses the same ones plus `use_sim_time: true`. ROS 2 does not convert parameter types, so the values in a parameters file must keep the types listed here: `4`, not `4.0`, for an int, and `4.0`, not `4`, for a double.

- dr_mpc_path (string, default: "/home/steven/DR-MPC")

  Path to the DR-MPC checkout, from which the MPC and the policy are imported. It must contain the `pysteam` clone.

- model_checkpoint (string, default: "")

  Policy saved by the original training script (`model_<step>.pt`). If empty, only the path-tracking MPC runs. The policy must have been trained with the same `v_max`, `w_max`, `lookback`, `max_humans`, `lookahead`, `lookbehind` and `mpc_horizon`, or the weights will not load.

- device (string, default: "cuda")

  Torch device for the policy, `cuda` or `cpu`.

- cmd_vel_topic (string, default: "/cmd_vel")

  Topic in which the velocities are published.

- goal_reached_topic (string, default: "/goal_reached")

- reference_path_topic (string, default: "/dr_mpc/reference_path")

  Topic in which the resampled reference path is published for RViz.

- odom_topic (string, default: "/odom_groundtruth")

- social_agents_topic (string, default: "/pedsim_simulator/simulated_agents")

  Topic with social agents states.

- goal_topic (string, default: "/goal_pose")

- goal_path_topic (string, default: "/esc_move_base_planner/solution_path")

  Topic with the global path to follow.

- stop_motion_topic (string, default: "/stop_motion")

- world_frame (string, default: "map")

  Frame of the published reference path.

- planning_rate (double, default: 4.0)

  Frequency in which the MPC and the policy run and velocities are sent. It is not only a loop rate: it is also the MPC discretisation and the sampling interval of the robot and people histories. The original implementation trains at 4 Hz (`env.time_step = 0.25`), so changing it puts a trained policy out of its training distribution.

- goal_tolerance (double, default: 1.0)

  Distance to the goal at which it is considered reached.

- v_max (double, default: 0.5)

  Maximum linear velocity of the robot. It bounds the MPC and defines the learned action bins. The original implementation trains at 1.0; 0.5 matches the other stacks of the benchmark and `robot_max_velocity` in `dr_mpc_metrics.yaml`.

- w_max (double, default: 1.0)

  Maximum angular velocity of the robot.

- deterministic (bool, default: True)

  Whether to take the mode of the policy instead of sampling from it. Leave it on for repeatable benchmark runs.

- node_separation (double, default: 0.2)

  Spacing of the resampled reference path. The MPC advances its reference by a fixed number of nodes per step, so together with `v_max` it sets how fast the reference runs ahead of the robot.

- mpc_horizon (int, default: 4)

  Number of steps of the MPC, all of which are given to the policy.

- lookahead (int, default: 20)

  Reference path nodes ahead of the robot given to the policy.

- lookbehind (int, default: 5)

  Reference path nodes behind the robot given to the policy.

- lookback (int, default: 6)

  Control steps of robot and people history.

- max_humans (int, default: 6)

  Maximum number of people the policy considers, the closest to the robot.

### Subscribers

The name of the subscribers' topics are just defined as an example, but they may be configured using the parameters defined before.

- /goal_pose ([geometry_msgs/PoseStamped](https://docs.ros.org/en/humble/p/geometry_msgs/msg/PoseStamped.html))

  Goal of the navigation query, in the map frame. A new goal also cancels a previous stop.

- /esc_move_base_planner/solution_path ([esc_move_base_msgs/Path2D](https://github.com/CardiffUniversityComputationalRobotics/esc-nav-stack/blob/humble-devel/esc_move_base_msgs/msg/Path2D.msg))

  Global path found by `esc_move_base_planner`, in the map frame.

- /odom_groundtruth ([nav_msgs/Odometry](https://docs.ros.org/en/humble/p/nav_msgs/msg/Odometry.html))

  Robot odometry. Its pose is taken as the robot pose in the map frame, so it has to be in the same frame as the goal, the global path and the social agents.

- /pedsim_simulator/simulated_agents ([pedsim_msgs/AgentStates](https://github.com/CardiffUniversityComputationalRobotics/pedsim_ros/blob/gz-humble-devel/pedsim_msgs/msg/AgentStates.msg))

  Position and id of the social agents, in the map frame. The id keeps each person's history together.

- /stop_motion ([std_msgs/Bool](https://docs.ros.org/en/humble/p/std_msgs/msg/Bool.html))

  `True` stops the robot and drops the current goal. `False` is ignored.

### Publishers

The name of the publishers' topics are just defined as an example, but they may be configured using the parameters defined before.

- /cmd_vel ([geometry_msgs/Twist](https://docs.ros.org/en/humble/p/geometry_msgs/msg/Twist.html))

  Velocities sent to the robot.

- /goal_reached ([std_msgs/Bool](https://docs.ros.org/en/humble/p/std_msgs/msg/Bool.html))

  `True`, once per goal, when the robot gets within `goal_tolerance` of it.

- /dr_mpc/reference_path ([nav_msgs/Path](https://docs.ros.org/en/humble/p/nav_msgs/msg/Path.html))

  Resampled reference path tracked by the MPC, in `world_frame`, to be seen in RViz.

## Training a Policy

Policies are trained with the original training script, from the DR-MPC checkout:

```bash
cd ~/DR-MPC
export PYTHONPATH="${PYTHONPATH}:${HOME}/DR-MPC"
python3 scripts/online_continuous_task.py
# -> HA_and_PT_results/online_continuous_task/<id>/run_0/trained_models/model_<step>.pt
```

Before training, make `scripts/configs/config_general.py` agree with the node parameters: `robot.v_max`, `robot.w_max`, `env.lookback`, `env.time_step` (`1 / planning_rate`), `config_HA.sim.max_allowable_humans` (`max_humans`), the MPC horizon and the path `lookahead` and `lookbehind` all change either the shape of the network or its action space. A mismatch either fails to load or silently gives the policy an action space it has never seen.

## Differences From the Original Implementation

The MPC and the policy are the original ones. The original simulator provided the reference path and the histories, so here they are rebuilt from the benchmark topics (`observation.py`), in the same shapes and frames. The following parts are not carried over:

- **The out-of-distribution (OOD) detector and its CVMM safety fallback.** Both are fitted online from the training replay buffer, which the saved policy does not include, so there is nothing to restore at deployment and the node runs the policy directly. This is the part of the paper that catches out-of-distribution states, so DR-MPC is expected to be less defensive here than in the paper.
- **Static obstacles.** DR-MPC only sees the reference path and the people, it has no laser or map input. Static obstacles are only avoided through the global path, so when the learned action takes the robot off that path, nothing is watching the walls. It is worth keeping this in mind when reading the object collisions of the benchmark.
- **The episode progress.** The policy observation includes the fraction of the episode elapsed. Benchmark runs have no fixed length, so it is always given as the start of an episode.
- **The reference path.** The original task tracks a closed loop path. Here it is the esc global path, an open path from start to goal, so the robot is located on it by projecting onto the nearest segment instead of the original closed-loop localization, which near the start of an open path would snap to its end.

## Cite the Original Paper

If this planner is used for research or any other work, please make sure to cite the original paper with the following bibtex:

```
@article{han2025drmpc,
  author={Han, James R. and Thomas, Hugues and Zhang, Jian and Rhinehart, Nicholas and Barfoot, Timothy D.},
  journal={IEEE Robotics and Automation Letters},
  title={{DR-MPC}: Deep Residual Model Predictive Control for Real-World Social Navigation},
  year={2025},
  volume={10},
  number={4},
  pages={4029-4036},
  doi={10.1109/LRA.2025.3546106},
}
```
