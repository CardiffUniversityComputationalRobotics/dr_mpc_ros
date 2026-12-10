#!/usr/bin/env python3
"""Observation plumbing for the DR-MPC local planner.

DR-MPC was trained in a simulator that hands it a uniformly sampled reference
path and fixed-length histories of the robot and every person. This module
rebuilds those inputs from what the benchmark publishes, in the shapes and
frames `environment/human_avoidance/human_avoidance_env.py` produces them.

No ROS and no torch here, so it can be checked on its own:
`python3 observation.py`.
"""

import numpy as np

# what upstream's generate_ob() fills unseen human slots with
FAR_AWAY = 15.0
NO_ONE_IN_SIGHT = -10.0


def to_robot_frame(points, pose):
    """Map-frame (N, 2) points in the frame of a robot at `pose` (x, y, theta)."""
    cos_th, sin_th = np.cos(pose[2]), np.sin(pose[2])
    rotation = np.array([[cos_th, sin_th], [-sin_th, cos_th]])
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    return (rotation @ (points.T - np.asarray(pose[:2], dtype=np.float64).reshape(2, 1))).T


def resample_path(waypoints, node_separation):
    """Evenly spaced (3, N) [x, y, theta] reference path from a sparse plan.

    The MPC advances its reference by a fixed number of node indices per step,
    so the nodes have to sit `node_separation` apart for the reference speed to
    come out right. Returns None for a plan too short to track.
    """
    waypoints = np.asarray(waypoints, dtype=np.float64).reshape(-1, 2)
    if len(waypoints) > 1:
        moved = np.linalg.norm(np.diff(waypoints, axis=0), axis=1) > 1e-9
        waypoints = waypoints[np.concatenate(([True], moved))]
    if len(waypoints) < 2:
        return None

    travelled = np.concatenate(
        ([0.0], np.cumsum(np.linalg.norm(np.diff(waypoints, axis=0), axis=1)))
    )
    # ponytail: linspace rather than arange, so the goal is always the last
    # node. Spacing is then node_separation to within one plan length in N.
    count = max(2, int(round(travelled[-1] / node_separation)) + 1)
    samples = np.linspace(0.0, travelled[-1], count)

    x = np.interp(samples, travelled, waypoints[:, 0])
    y = np.interp(samples, travelled, waypoints[:, 1])
    theta = np.arctan2(np.diff(y), np.diff(x))
    theta = np.append(theta, theta[-1])
    return np.stack((x, y, theta))


def localize(path, position):
    """Where `position` sits on an open path: (interpolated pose, fractional index).

    Upstream's localize_on_path disambiguates closed loops, which costs it a
    branch that snaps to the end of the path when the robot is near the start.
    A start-to-goal plan has no such ambiguity, so project onto every segment
    and take the nearest.
    """
    position = np.asarray(position, dtype=np.float64)[:2]
    if path.shape[1] == 1:
        return path[:, 0].copy(), 0.0

    starts, ends = path[:2, :-1].T, path[:2, 1:].T
    segments = ends - starts
    lengths_squared = np.einsum("ij,ij->i", segments, segments)
    projection = np.einsum("ij,ij->i", position - starts, segments)
    fraction = np.clip(
        np.divide(projection, lengths_squared, out=np.zeros_like(projection),
                  where=lengths_squared > 0),
        0.0,
        1.0,
    )
    closest = starts + fraction[:, None] * segments
    index = int(np.argmin(np.linalg.norm(closest - position, axis=1)))
    step = fraction[index]

    pose = np.empty(3)
    pose[:2] = closest[index]
    # interpolate the heading as a direction, not as an angle that can wrap
    heading = (1 - step) * np.array([np.cos(path[2, index]), np.sin(path[2, index])]) + step * np.array(
        [np.cos(path[2, index + 1]), np.sin(path[2, index + 1])]
    )
    pose[2] = np.arctan2(heading[1], heading[0])
    return pose, index + step


class History:
    """Rolling per-control-step buffers of the robot and the people around it.

    Slot 0 is the oldest, so `valid - 1` indexes the newest entry, which is how
    the human GRU is read in HumanAvoidanceNetwork.
    """

    def __init__(self, lookback):
        self.lookback = lookback
        self.reset((0.0, 0.0, 0.0))

    def reset(self, pose):
        self.robot_poses = np.tile(np.asarray(pose, dtype=np.float64), (self.lookback + 1, 1))
        self.robot_velocities = np.zeros((self.lookback, 2))
        self.robot_valid = 1
        self.people = {}

    @property
    def robot_pose(self):
        return self.robot_poses[self.robot_valid - 1]

    def push_robot(self, pose, velocity):
        """One control step: the new pose and the command that produced it."""
        if self.robot_valid == self.lookback + 1:
            self.robot_poses = np.roll(self.robot_poses, -1, axis=0)
            self.robot_poses[-1] = pose
            self.robot_velocities = np.roll(self.robot_velocities, -1, axis=0)
            self.robot_velocities[-1] = velocity
        else:
            self.robot_poses[self.robot_valid] = pose
            self.robot_velocities[self.robot_valid - 1] = velocity
            self.robot_valid += 1

    def push_people(self, positions):
        """`positions` maps a stable person id to their map-frame (x, y)."""
        for person_id, position in positions.items():
            track, valid = self.people.get(person_id, (np.zeros((self.lookback + 1, 2)), 0))
            if valid == self.lookback + 1:
                track = np.roll(track, -1, axis=0)
                track[-1] = position
            else:
                track[valid] = position
                valid += 1
            self.people[person_id] = (track, valid)

        for gone in set(self.people) - set(positions):
            del self.people[gone]


def human_avoidance_observation(history, max_humans, elapsed_fraction=0.0):
    """The obs['HA'] dict, batched to 1, as HAEnv.generate_ob() builds it."""
    lookback = history.lookback
    pose = history.robot_pose

    robot_track = to_robot_frame(history.robot_poses[:, :2], pose)
    observation = {
        # the newest entry is always (0, 0), so upstream drops the last row
        "robot_node": robot_track[:-1].flatten()[None, :],
        "past_robot_velocities": history.robot_velocities.flatten()[None, :],
        "percent_episode": np.array([[elapsed_fraction * 10 - 5]]),
    }

    spatial_edges = np.full((max_humans, 2 * (lookback + 1)), FAR_AWAY)
    valid_history = np.zeros(max_humans)

    # nearest first: the attention mask only keeps the first detected_human_num
    nearest = sorted(
        history.people.values(),
        key=lambda tracked: np.linalg.norm(tracked[0][tracked[1] - 1] - pose[:2]),
    )
    detected = min(len(nearest), max_humans)
    for row, (track, valid) in enumerate(nearest[:max_humans]):
        spatial_edges[row] = to_robot_frame(track, pose).flatten()
        valid_history[row] = valid

    if detected == 0:
        # upstream parks one imaginary person far away rather than hand the
        # attention an empty mask
        detected = 1
        spatial_edges[0, :] = NO_ONE_IN_SIGHT
        valid_history[:] = 1

    observation["spatial_edges"] = spatial_edges[None, :, :]
    observation["detected_human_num"] = np.array([detected])
    observation["human_valid_history"] = valid_history[None, :]
    return observation


def _self_check():
    half_pi = np.pi / 2

    # facing north at (1, 2): a point a metre north is a metre ahead
    assert np.allclose(to_robot_frame([1.0, 3.0], [1.0, 2.0, half_pi]), [[1.0, 0.0]])
    assert np.allclose(to_robot_frame([2.0, 2.0], [1.0, 2.0, half_pi]), [[0.0, -1.0]])

    straight = resample_path([[0.0, 0.0], [10.0, 0.0]], 0.2)
    assert straight.shape == (3, 51), straight.shape
    assert np.allclose(np.diff(straight[0]), 0.2)
    assert np.allclose(straight[2], 0.0)
    # the goal is always the last node, whatever the plan length
    odd = resample_path([[0.0, 0.0], [1.05, 0.0]], 0.2)
    assert np.isclose(odd[0, -1], 1.05)
    # a corner shows up in the headings
    corner = resample_path([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], 0.2)
    assert np.isclose(corner[2, 0], 0.0) and np.isclose(corner[2, -1], half_pi)
    assert resample_path([[1.0, 1.0]], 0.2) is None
    assert resample_path([[1.0, 1.0], [1.0, 1.0]], 0.2) is None

    pose, index = localize(straight, [3.1, 0.05])
    assert np.isclose(index, 15.5), index
    assert np.allclose(pose[:2], [3.1, 0.0]) and np.isclose(pose[2], 0.0)
    # off either end clamps instead of wrapping round to the far end
    assert np.isclose(localize(straight, [-5.0, 0.0])[1], 0.0)
    assert np.isclose(localize(straight, [50.0, 0.0])[1], 50.0)
    # near the start must not localize to the goal, which is what the closed
    # loop version of this does
    assert localize(straight, [0.3, 0.0])[1] < 2.0

    history = History(lookback=6)
    history.reset((0.0, 0.0, 0.0))
    for step in range(10):
        history.push_robot((float(step + 1), 0.0, 0.0), (0.5, 0.1 * step))
    assert history.robot_valid == 7
    assert np.allclose(history.robot_poses[:, 0], [4, 5, 6, 7, 8, 9, 10])
    assert np.allclose(history.robot_velocities[-1], [0.5, 0.9])
    assert np.allclose(history.robot_pose, [10.0, 0.0, 0.0])

    history.push_people({"a": (11.0, 0.0), "b": (10.0, 3.0)})
    history.push_people({"a": (11.5, 0.0), "b": (10.0, 2.5)})
    observation = human_avoidance_observation(history, max_humans=6)
    assert observation["robot_node"].shape == (1, 12)
    assert observation["past_robot_velocities"].shape == (1, 12)
    assert observation["spatial_edges"].shape == (1, 6, 14)
    assert observation["human_valid_history"].shape == (1, 6)
    assert observation["detected_human_num"].tolist() == [2]
    assert np.allclose(observation["human_valid_history"][0], [2, 2, 0, 0, 0, 0])
    # 'a' is 1.5 m ahead, 'b' is 2.5 m to the left, so 'a' takes the first row
    assert np.allclose(observation["spatial_edges"][0, 0, 2:4], [1.5, 0.0])
    assert np.allclose(observation["spatial_edges"][0, 2], FAR_AWAY)

    history.push_people({})
    empty = human_avoidance_observation(history, max_humans=6)
    assert empty["detected_human_num"].tolist() == [1]
    assert np.allclose(empty["spatial_edges"][0, 0], NO_ONE_IN_SIGHT)
    assert np.allclose(empty["human_valid_history"][0], 1.0)

    print("observation self-check passed")


if __name__ == "__main__":
    _self_check()
