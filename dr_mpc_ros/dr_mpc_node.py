#!/usr/bin/env python3
"""DR-MPC as a ROS 2 local planner for social_nav_benchmark.

DR-MPC (https://arxiv.org/abs/2410.10646) is a path-tracking MPC blended with a
learned human-avoidance action, so it runs behind the esc global planner the
same way the cadrl, psmm and crowdsurfer stacks do: the plan on
`goal_path_topic` becomes the MPC's reference, and this node turns it into
velocity commands.

The MPC and the policy are the upstream code, imported from the checkout that
`dr_mpc_path` points at. Upstream ships no trained weights, so with
`model_checkpoint` empty this runs the bare path-tracking MPC, which is the
`alpha = 0` end of DR-MPC and a usable baseline on its own. Point
`model_checkpoint` at a policy saved by `scripts/online_continuous_task.py`
and the learned human avoidance switches on.
"""

import math
import os
import sys

import numpy as np
import rclpy
from esc_move_base_msgs.msg import Path2D
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
from pedsim_msgs.msg import AgentStates
from rclpy.node import Node
from std_msgs.msg import Bool

from dr_mpc_ros import observation

# the MPC module imports pyplot for its debug plots; never look for a display
os.environ.setdefault("MPLBACKEND", "Agg")


class DRMPCNode(Node):
    """Drive the robot with DR-MPC, fed from the benchmark's topics."""

    def __init__(self):
        super().__init__("dr_mpc_node")

        # ! PARAMETERS
        self.declare_parameter("dr_mpc_path", "/home/steven/DR-MPC")
        self.declare_parameter("model_checkpoint", "")
        self.declare_parameter("device", "cuda")

        self.declare_parameter("cmd_vel_topic", "/cmd_vel")
        self.declare_parameter("goal_reached_topic", "/goal_reached")
        self.declare_parameter("reference_path_topic", "/dr_mpc/reference_path")
        self.declare_parameter("odom_topic", "/odom_groundtruth")
        self.declare_parameter("social_agents_topic", "/pedsim_simulator/simulated_agents")
        self.declare_parameter("goal_topic", "/goal_pose")
        self.declare_parameter("goal_path_topic", "/esc_move_base_planner/solution_path")
        self.declare_parameter("stop_motion_topic", "/stop_motion")
        self.declare_parameter("world_frame", "map")

        self.declare_parameter("planning_rate", 4.0)
        self.declare_parameter("goal_tolerance", 1.0)
        self.declare_parameter("v_max", 0.5)
        self.declare_parameter("w_max", 1.0)
        self.declare_parameter("deterministic", True)

        self.declare_parameter("node_separation", 0.2)
        self.declare_parameter("mpc_horizon", 4)
        self.declare_parameter("lookahead", 20)
        self.declare_parameter("lookbehind", 5)
        self.declare_parameter("lookback", 6)
        self.declare_parameter("max_humans", 6)

        self.planning_rate = self.get_parameter("planning_rate").value
        self.goal_tolerance = self.get_parameter("goal_tolerance").value
        self.v_max = self.get_parameter("v_max").value
        self.w_max = self.get_parameter("w_max").value
        self.deterministic = self.get_parameter("deterministic").value
        self.node_separation = self.get_parameter("node_separation").value
        self.mpc_horizon = self.get_parameter("mpc_horizon").value
        self.max_humans = self.get_parameter("max_humans").value
        self.world_frame = self.get_parameter("world_frame").value

        # ! STATE
        self.pose = None
        self.goal = None
        self.path = None
        self.agents = {}
        self.stop_motion = False
        self.goal_reached_published = False
        self.last_command = (0.0, 0.0)
        self.history = observation.History(self.get_parameter("lookback").value)

        # ! PUBLISHERS
        self.velocity_publisher = self.create_publisher(
            Twist, self.get_parameter("cmd_vel_topic").value, 1
        )
        self.goal_reached_publisher = self.create_publisher(
            Bool, self.get_parameter("goal_reached_topic").value, 1
        )
        self.reference_path_publisher = self.create_publisher(
            Path, self.get_parameter("reference_path_topic").value, 1
        )

        # ! SUBSCRIBERS
        # Depth 1 everywhere: an MPC solve is long enough that a deeper queue
        # would only hand the planner data it has already missed.
        self.create_subscription(
            Odometry, self.get_parameter("odom_topic").value, self._odom_callback, 1
        )
        self.create_subscription(
            AgentStates,
            self.get_parameter("social_agents_topic").value,
            self._agents_callback,
            1,
        )
        self.create_subscription(
            PoseStamped, self.get_parameter("goal_topic").value, self._goal_callback, 1
        )
        self.create_subscription(
            Path2D, self.get_parameter("goal_path_topic").value, self._path_callback, 1
        )
        self.create_subscription(
            Bool,
            self.get_parameter("stop_motion_topic").value,
            self._stop_motion_callback,
            1,
        )

        # Subscriptions exist before the model loads, so a goal published while
        # torch warms up is queued rather than lost.
        self._build_planner()

        self.create_timer(1.0 / self.planning_rate, self._plan)
        self.get_logger().info(
            "DR-MPC planner ready ("
            + ("MPC only, no policy checkpoint" if self.policy is None else "MPC + learned policy")
            + ")"
        )

    # ------------------------------------------------------------------ setup

    def _build_planner(self):
        """Import DR-MPC from its checkout and build the MPC and the policy."""
        dr_mpc_path = self.get_parameter("dr_mpc_path").value
        if not os.path.isdir(dr_mpc_path):
            raise RuntimeError(
                f"dr_mpc_path '{dr_mpc_path}' is not a directory. Point it at the "
                "DR-MPC checkout."
            )
        if not os.path.isdir(os.path.join(dr_mpc_path, "pysteam")):
            raise RuntimeError(
                f"'{dr_mpc_path}/pysteam' is missing and the MPC cannot solve without "
                "it. Run: git clone https://github.com/utiasASRL/pysteam.git "
                f"{dr_mpc_path}/pysteam"
            )
        if dr_mpc_path not in sys.path:
            sys.path.insert(0, dr_mpc_path)

        import torch

        from environment.path_tracking.utils.mpc import MPC
        from environment.path_tracking.utils.path_tracking_core import PTEnvCore
        from scripts.configs import ConfigMaster
        from scripts.models.model import Policy
        from scripts.utils.misc import convert_to_tensor

        self.torch = torch
        self.state_gen = PTEnvCore.state_gen_MLP_local_format
        self.convert_to_tensor = convert_to_tensor

        config_master = self._configure(ConfigMaster(), torch)
        self.device = config_master.config_general.device
        self.path_model = config_master.config_PT.PT_model_params["MLP_local"]

        self.mpc = MPC(
            config_master,
            self.mpc_horizon,
            1.0 / self.planning_rate,
            config_master.config_general.env.continuous_task,
            self.v_max,
            self.w_max,
        )

        checkpoint = self.get_parameter("model_checkpoint").value
        if not checkpoint:
            self.policy = None
            self.get_logger().warn(
                "no model_checkpoint set: running the path-tracking MPC without the "
                "learned human avoidance. Train one with "
                "scripts/online_continuous_task.py to benchmark full DR-MPC."
            )
            return

        if not os.path.exists(checkpoint):
            raise RuntimeError(f"model_checkpoint '{checkpoint}' not found.")

        self.policy = Policy("DR-MPC", config_master)
        self.policy.load_state_dict(torch.load(checkpoint, map_location=self.device))
        self.policy.eval()
        self.get_logger().info(f"loaded DR-MPC policy from {checkpoint}")

    def _configure(self, config_master, torch):
        """Bend the upstream config tree to the ROS parameters.

        Several fields are copied out of config_general when the other configs
        are built, so the derived copies have to move too.
        """
        general = config_master.config_general
        general.device = torch.device(self.get_parameter("device").value)
        general.model.policy = "DR-MPC"
        # the OOD detector is fitted from the training replay buffer, which does
        # not exist at deployment, so neither does its safety fallback
        general.OOD.use_OOD = False

        time_step = 1.0 / self.planning_rate
        general.env.time_step = time_step
        config_master.config_HA.env.time_step = time_step

        lookback = self.get_parameter("lookback").value
        general.env.lookback = lookback
        general.model.lookback = lookback
        config_master.config_HA.sim.lookback = lookback

        for robot in (general.robot, config_master.config_HA.robot):
            robot.v_max, robot.v_min = self.v_max, 0.0
            robot.w_max, robot.w_min = self.w_max, -self.w_max

        config_master.config_HA.sim.max_allowable_humans = self.max_humans

        config_master.config_PT.MPC.planning_horizon = self.mpc_horizon
        config_master.config_PT.MPC.actions_in_input = self.mpc_horizon
        general.model.num_MPC_actions_to_use = self.mpc_horizon
        config_master.config_PT.env.node_separation = self.node_separation

        path_model = config_master.config_PT.PT_model_params["MLP_local"]
        path_model.lookahead = self.get_parameter("lookahead").value
        path_model.lookbehind = self.get_parameter("lookbehind").value
        path_model.input_size = path_model.node_dim * (
            path_model.lookahead + path_model.lookbehind
        )
        return config_master

    # -------------------------------------------------------------- callbacks

    def _odom_callback(self, msg: Odometry):
        orientation = msg.pose.pose.orientation
        self.pose = np.array(
            [
                msg.pose.pose.position.x,
                msg.pose.pose.position.y,
                math.atan2(
                    2.0 * (orientation.w * orientation.z + orientation.x * orientation.y),
                    1.0 - 2.0 * (orientation.y**2 + orientation.z**2),
                ),
            ]
        )

    def _agents_callback(self, msg: AgentStates):
        # pushed into the history at the control rate, not at this topic's rate
        self.agents = {
            agent.id: (agent.pose.position.x, agent.pose.position.y)
            for agent in msg.agent_states
        }

    def _goal_callback(self, msg: PoseStamped):
        self.goal = np.array([msg.pose.position.x, msg.pose.position.y])
        self.path = None
        self.goal_reached_published = False
        # a new goal means go, whatever order it arrived in relative to the
        # benchmark manager's stop_motion(False)
        self.stop_motion = False
        self._restart_run()
        self.get_logger().info(f"new goal: ({self.goal[0]:.2f}, {self.goal[1]:.2f})")

    def _path_callback(self, msg: Path2D):
        if self.goal is None or not msg.waypoints:
            return
        path = observation.resample_path(
            [[point.x, point.y] for point in msg.waypoints], self.node_separation
        )
        if path is None:
            return
        self.path = path
        self._publish_reference_path(path)

    def _stop_motion_callback(self, msg: Bool):
        if not msg.data:
            return
        self.stop_motion = True
        self.goal = None
        self.path = None
        self._publish_zero_velocity()

    def _restart_run(self):
        """Forget the previous run: the robot has been teleported."""
        self.last_command = (0.0, 0.0)
        self.history.reset(self.pose if self.pose is not None else (0.0, 0.0, 0.0))
        self.mpc.reset()

    # ---------------------------------------------------------------- control

    def _plan(self):
        if self.stop_motion or self.goal is None or self.pose is None:
            self._publish_zero_velocity()
            return

        if np.linalg.norm(self.goal - self.pose[:2]) <= self.goal_tolerance:
            self._publish_zero_velocity()
            if not self.goal_reached_published:
                self.goal_reached_published = True
                self.goal_reached_publisher.publish(Bool(data=True))
                self.get_logger().info("goal reached")
            return

        if self.path is None:
            # the MPC tracks the global plan; without one there is nothing to
            # track and driving at the goal would go through the walls
            self._publish_zero_velocity()
            return

        # upstream records the pose the last command produced, then acts
        self.history.push_robot(self.pose, self.last_command)
        self.history.push_people(self.agents)

        interp_pose, interp_index = observation.localize(self.path, self.pose[:2])
        state_gen_input = {
            "path": self.path,
            "pose": self.pose,
            "interp_pose": interp_pose,
            "interp_index": interp_index,
        }

        try:
            mpc_actions = np.asarray(self.mpc.act(state_gen_input))[: 2 * self.mpc_horizon]
        except Exception as error:  # pysteam raises a lot of different things
            self.get_logger().warn(f"MPC solve failed, holding still: {error}")
            self._publish_zero_velocity()
            return

        if self.policy is None:
            command = float(mpc_actions[0]), float(mpc_actions[1])
        else:
            command = self._run_policy(state_gen_input, mpc_actions)

        self.last_command = command
        velocity = Twist()
        velocity.linear.x = float(np.clip(command[0], 0.0, self.v_max))
        velocity.angular.z = float(np.clip(command[1], -self.w_max, self.w_max))
        self.velocity_publisher.publish(velocity)

    def _run_policy(self, state_gen_input, mpc_actions):
        """Blend the MPC action with the learned human-avoidance action."""
        path_state = self.state_gen(
            state_gen_input,
            self.path_model,
            config_object_dict=True,
            continuous_task=False,
        )
        inputs = {
            "PT": {
                "PT_state": path_state[None, :],
                "MPC_actions": mpc_actions[None, :],
            },
            "HA": observation.human_avoidance_observation(self.history, self.max_humans),
        }
        with self.torch.no_grad():
            _, action, _, _ = self.policy.run_actor(
                self.convert_to_tensor(inputs, self.device),
                deterministic=self.deterministic,
            )
        return float(action[0, 0]), float(action[0, 1])

    def _publish_reference_path(self, path):
        message = Path()
        message.header.frame_id = self.world_frame
        message.header.stamp = self.get_clock().now().to_msg()
        for x, y, theta in path.T:
            pose = PoseStamped()
            pose.header = message.header
            pose.pose.position.x = float(x)
            pose.pose.position.y = float(y)
            pose.pose.orientation.z = float(math.sin(theta / 2.0))
            pose.pose.orientation.w = float(math.cos(theta / 2.0))
            message.poses.append(pose)
        self.reference_path_publisher.publish(message)

    def _publish_zero_velocity(self):
        self.velocity_publisher.publish(Twist())
        self.last_command = (0.0, 0.0)


def main(args=None):
    rclpy.init(args=args)
    node = DRMPCNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node._publish_zero_velocity()
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    main()
