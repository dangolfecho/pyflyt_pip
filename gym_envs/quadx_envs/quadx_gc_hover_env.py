"""QuadX Hover Environment."""

from __future__ import annotations

from typing import Any, Literal, Dict

import numpy as np

from PyFlyt.gym_envs.quadx_envs.quadx_gc_base_env import QuadXGCBaseEnv


class QuadXGCHoverEnv(QuadXGCBaseEnv):
    """Simple Hover Environment.

    Actions are vp, vq, vr, T, ie: angular rates and thrust.
    The target is to not crash for the longest time possible.

    Args:
        sparse_reward (bool): whether to use sparse rewards or not.
        flight_mode (int): the flight mode of the UAV
        flight_dome_size (float): size of the allowable flying area.
        max_duration_seconds (float): maximum simulation time of the environment.
        angle_representation (Literal["euler", "quaternion"]): can be "euler" or "quaternion".
        agent_hz (int): looprate of the agent to environment interaction.
        render_mode (None | Literal["human", "rgb_array"]): render_mode
        render_resolution (tuple[int, int]): render_resolution.

    """

    def __init__(
        self,
        active_rl_override: bool = False,
        sparse_reward: bool = False,
        flight_mode: int = 0,
        flight_dome_size: float = 3.0,
        max_duration_seconds: float = 10.0,
        angle_representation: Literal["euler", "quaternion"] = "quaternion",
        agent_hz: int = 40,
        render_mode: None | Literal["human", "rgb_array"] = None,
        render_resolution: tuple[int, int] = (480, 480),
        adaptive_train_flag: bool = False,
        mode: int = 0,
        pos_orn_flag: bool = True,#True for orn False for pos
        flag: int = 3,
        lower_bound: float = 0.0,
        upper_bound: float = 0.0,
        start_pos_dict: dict[str, float] = {"x": 0.0, "y": 0.0, "z": 1.0},
        start_orn_dict: dict[str, float] = {"r": 0.0, "p": 0.0, "y": 0.0},
        goal_state_dict: dict[str, float] = {"x": 0.0, "y": 0.0, "z": 1.0},
        reward_func: int = 0,
        start_lin_vel_dict: None | dict[str, float] = None,
        start_ang_vel_dict: None | dict[str, float] = None,
        goal_lower_bound: dict[str, float] = {"x": 0.0, "y": 0.0, "z": 1.0},
        goal_upper_bound: dict[str, float] = {"x": 0.0, "y": 0.0, "z": 1.0},
        start_pos_lower_bound: dict[str, float] = {"x": 0.0, "y": 0.0, "z": 1.0},
        start_pos_upper_bound: dict[str, float] = {"x": 0.0, "y": 0.0, "z": 1.0},
    ):
        """__init__.

        Args:
            sparse_reward (bool): whether to use sparse rewards or not.
            flight_mode (int): the flight mode of the UAV
            flight_dome_size (float): size of the allowable flying area.
            max_duration_seconds (float): maximum simulation time of the environment.
            angle_representation (Literal["euler", "quaternion"]): can be "euler" or "quaternion".
            agent_hz (int): looprate of the agent to environment interaction.
            render_mode (None | Literal["human", "rgb_array"]): render_mode
            render_resolution (tuple[int, int]): render_resolution.

        """
        self.reward_func = reward_func
        start_pos = np.array([[start_pos_dict["x"], start_pos_dict["y"], start_pos_dict["z"]]])
        if(active_rl_override):
            start_orn = np.array([[start_orn_dict["r"], start_orn_dict["p"],
            start_orn_dict["y"], start_orn_dict['a']]])
        else:
            start_orn = np.array([[start_orn_dict["r"], start_orn_dict["p"], start_orn_dict["y"]]])
        goal_state = np.array([goal_state_dict["x"], goal_state_dict["y"], goal_state_dict["z"]])
        if(start_lin_vel_dict is not None):
            start_lin_vel = np.array([start_lin_vel_dict["vx"], start_lin_vel_dict["vy"], start_lin_vel_dict["vz"]])
        else:
            start_lin_vel = None
        if(start_ang_vel_dict is not None):
            start_ang_vel = np.array([start_ang_vel_dict["wx"], start_ang_vel_dict["wy"], start_ang_vel_dict["wz"]])
        else:
            start_ang_vel = None
        self.goal_lower_bound = np.array([goal_lower_bound['x'],
                                          goal_lower_bound['y'],
                                          goal_lower_bound['z']])
        self.goal_upper_bound = np.array([goal_upper_bound['x'],
                                          goal_upper_bound['y'],
                                          goal_upper_bound['z']])
        self.start_pos_lower_bound = np.array([start_pos_lower_bound['x'],
                                          start_pos_lower_bound['y'],
                                          start_pos_lower_bound['z']])
        self.start_pos_upper_bound = np.array([start_pos_upper_bound['x'],
                                          start_pos_upper_bound['y'],
                                          start_pos_upper_bound['z']])
        super().__init__(
            active_rl_override=active_rl_override,
            flight_mode=flight_mode,
            flight_dome_size=flight_dome_size,
            max_duration_seconds=max_duration_seconds,
            angle_representation=angle_representation,
            agent_hz=agent_hz,
            render_mode=render_mode,
            render_resolution=render_resolution,
            start_pos=start_pos,
            start_orn=start_orn,
            goal_state=goal_state,
            start_lin_vel=start_lin_vel,
            start_ang_vel=start_ang_vel,
            goal_lower_bound=self.goal_lower_bound,
            goal_upper_bound=self.goal_upper_bound,
            start_pos_lower_bound=self.start_pos_lower_bound,
            start_pos_upper_bound=self.start_pos_upper_bound
        )

        """GYMNASIUM STUFF"""
        self.observation_space = self.combined_space

        """ ENVIRONMENT CONSTANTS """
        self.sparse_reward = sparse_reward
        self.adaptive_train_flag = adaptive_train_flag
        self.pos_orn_flag = pos_orn_flag
        self.flag = flag
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        self.mode = mode
        self.goal_state = goal_state
        self.active_rl_override = active_rl_override

    def reset(
        self, *, seed: None | int = None, options: None | dict[str, Any] = dict()
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """reset.

        Args:
            seed: seed to pass to the base environment.
            options: None

        """
        if(self.adaptive_train_flag):
            options = {
                    'pos_orn_flag': self.pos_orn_flag,
                    'flag': self.flag,
                    'lower_bound': self.lower_bound,
                    'upper_bound': self.upper_bound,
                    'mode': self.mode,
            }
        super().begin_reset(seed, options)
        super().end_reset(seed, options)

        return self.state, self.info

    def compute_state(self) -> None:
        """Computes the state of the current timestep.

        This returns the observation.
        - ang_vel (vector of 3 values)
        - ang_pos (vector of 3/4 values)
        - lin_vel (vector of 3 values)
        - lin_pos (vector of 3 values)
        - previous_action (vector of 4 values)
        - auxiliary information (vector of 4 values)
        """
        ang_vel, ang_pos, lin_vel, lin_pos, quaternion = super().compute_attitude()
        aux_state = super().compute_auxiliary()

        # combine everything
        if self.angle_representation == 0:
            self.state = np.concatenate(
                [
                    ang_vel,
                    ang_pos,
                    lin_vel,
                    lin_pos,
                    self.action,
                    aux_state,
                    self.goal_state,
                ],
                axis=-1,
            )
        elif self.angle_representation == 1:
            self.state = np.concatenate(
                [ang_vel, quaternion, lin_vel, lin_pos, self.action, aux_state,
                 self.goal_state,], axis=-1
            )
            #print(self.state)

    def compute_term_trunc_reward(self) -> None:
        """Computes the termination, truncation, and reward of the current timestep."""
        super().compute_base_term_trunc_reward()
        if(self.reward_func == 0):
            if not self.sparse_reward:
                linear_distance = np.linalg.norm(
                        self.env.state(0)[-1] - self.goal_state
                )
                # distance from 0, 0, 1 hover point
                #linear_distance = np.linalg.norm(
                #    self.env.state(0)[-1] - np.array([0.0, 0.0, 1.0])
                #)
                # Negative Reward For High Yaw rate, To prevent high yaw while training
                yaw_rate = abs(
                    self.env.state(0)[0][2]
                )  # Assuming z-axis is the last component
                yaw_rate_penalty = 0.01 * yaw_rate**2  # Add penalty for high yaw rate
                self.reward -= (
                    yaw_rate_penalty  # You can adjust the coefficient (0.01) as needed
                )

                # how far are we from 0 roll pitch
                angular_distance = np.linalg.norm(self.env.state(0)[1][:2])

                self.reward -= linear_distance + angular_distance
                self.reward += 1.0
        else:
            raw_state = self.env.state(0)

            # state breakdown
            ang_vel = raw_state[0]
            ang_pos = raw_state[1]
            lin_vel = raw_state[2]
            lin_pos = raw_state[3]

            if not self.sparse_reward:
                sigma_pos = 0.04 # metres
                num_1 = (np.linalg.norm(lin_pos - self.goal_state, 2))**2
                denom_1 = 2 * (sigma_pos ** 2)
                k_pos = 12.0 * np.exp(-(num_1/denom_1))

                sigma_att = 0.04 # rad
                theta = ang_pos[1] #pitch
                phi = ang_pos[0] # roll
                num_2 = phi**2 + theta**2
                denom_2 = 2 * (sigma_att ** 2)
                k_att = 5.0 * np.exp(-(num_2/denom_2))

                v_2 = np.linalg.norm(lin_vel, 2)
                w_2 = np.linalg.norm(ang_vel, 2)

                u_diff_norm_squared = np.linalg.norm((self.action-self.prev_action), 2) ** 2
                #print("Action:", self.action)
                #print("Previous action:", self.prev_action)
                #print(u_diff_norm_squared)

                self.reward += (1/25)*(k_pos + k_att - (2.0 * v_2) - (0.5 * w_2) \
                        - 1.5 * u_diff_norm_squared )
