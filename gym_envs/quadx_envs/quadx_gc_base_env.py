"""Base PyFlyt Environment for the QuadX model using the Gymnasim API."""

from __future__ import annotations

from typing import Any, Literal

import gymnasium
import numpy as np
#import pandas as pd
import pybullet as p
from gymnasium import spaces
import math

from PyFlyt.core.aviary import Aviary
from PyFlyt.core.utils.compile_helpers import check_numpy

class QuadXGCBaseEnv(gymnasium.Env):
    """Base PyFlyt Environment for the QuadX model using the Gymnasium API."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(
        self,
        active_rl_override: bool = False,
        start_pos: np.ndarray = np.array([[0.0, 0.0, 1.0]]),
        start_orn: np.ndarray = np.array([[0.0, 0.0, 0.0]]),
        start_lin_vel: None | np.ndarray = None,
        start_ang_vel: None | np.ndarray = None,
        flight_mode: int = 0,
        flight_dome_size: float = np.inf,
        max_duration_seconds: float = 10.0,
        angle_representation: Literal["euler", "quaternion"] = "quaternion",
        agent_hz: int = 30,
        render_mode: None | Literal["human", "rgb_array"] = None,
        render_resolution: tuple[int, int] = (480, 480),
        goal_state: np.ndarray = np.array([0.0, 0.0, 1.0]),
        goal_lower_bound: np.ndarray = np.array([0.0, 0.0, 1.0]),
        goal_upper_bound: np.ndarray = np.array([0.0, 0.0, 1.0]),
        start_pos_lower_bound: np.ndarray = np.array([0.0, 0.0, 1.0]),
        start_pos_upper_bound: np.ndarray = np.array([0.0, 0.0, 1.0]),
    ):
        """__init__.

        Args:
            start_pos (np.ndarray): start_pos
            start_orn (np.ndarray): start_orn
            flight_mode (int): flight_mode
            flight_dome_size (float): flight_dome_size
            max_duration_seconds (float): max_duration_seconds
            angle_representation (Literal["euler", "quaternion"]): angle_representation
            agent_hz (int): agent_hz
            render_mode (None | Literal["human", "rgb_array"]): render_mode
            render_resolution (tuple[int, int]): render_resolution

        """
        if 120 % agent_hz != 0:
            lowest = int(120 / (int(120 / agent_hz) + 1))
            highest = int(120 / int(120 / agent_hz))
            raise ValueError(
                f"`agent_hz` must be round denominator of 120, try {lowest} or {highest}."
            )

        if render_mode and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"Invalid render mode {render_mode}, only {self.metadata['render_modes']} allowed."
            )
        self.render_mode = render_mode
        self.render_resolution = render_resolution
        self.active_rl_override = active_rl_override
        #self.Z_vals = []

        """GYMNASIUM STUFF"""
        # attitude size increases by 1 for quaternion
        if angle_representation == "euler":
            attitude_shape = 12
        elif angle_representation == "quaternion":
            attitude_shape = 13
        else:
            raise ValueError(
                f"angle_representation must be either `euler` or `quaternion`, not {angle_representation}"
            )

        self.attitude_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(attitude_shape,), dtype=np.float64
        )
        self.auxiliary_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(4,), dtype=np.float64
        )

        # define the action space
        xyz_limit = np.pi
        thrust_limit = 0.8
        if flight_mode == -1:
            high = np.ones((4,)) * thrust_limit
            low = np.zeros((4,))
        else:
            high = np.array(
                [
                    xyz_limit,
                    xyz_limit,
                    xyz_limit,
                    thrust_limit,
                ]
            )
            low = np.array(
                [
                    -xyz_limit,
                    -xyz_limit,
                    -xyz_limit,
                    0.0,
                ]
            )
        self.action_space = spaces.Box(low=low, high=high, dtype=np.float64)

        # the whole implicit state space = attitude + previous action + auxiliary information
        goal_shape = 3

        self.combined_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(
                attitude_shape
                + self.action_space.shape[0]
                + self.auxiliary_space.shape[0]
                + goal_shape,
            ),
            dtype=np.float64,
        )

        """ ENVIRONMENT CONSTANTS """
        self.start_pos = start_pos
        self.start_orn = start_orn
        self.start_lin_vel = start_lin_vel
        self.start_ang_vel = start_ang_vel
        self.save_pos = start_pos.copy()
        self.save_orn = start_orn.copy()
        self.goal_state = goal_state
        self.goal_lower_bound = goal_lower_bound
        self.goal_upper_bound = goal_upper_bound
        self.start_pos_lower_bound = start_pos_lower_bound
        self.start_pos_upper_bound = start_pos_upper_bound
        self.flight_mode = flight_mode
        self.flight_dome_size = flight_dome_size
        self.max_steps = int(agent_hz * max_duration_seconds)
        self.env_step_ratio = int(120 / agent_hz)
        if angle_representation == "euler":
            self.angle_representation = 0
        elif angle_representation == "quaternion":
            self.angle_representation = 1

    def close(self) -> None:
        """Disconnects the internal Aviary."""
        # if we already have an env, disconnect from it
        #df = pd.DataFrame(self.Z_vals)
        #df.to_csv("height_vals.csv")
        if hasattr(self, "env"):
            self.env.disconnect()

    def reset(
        self, *, seed: None | int = None, options: dict[str, Any] | None = dict()
    ) -> tuple[Any, dict[str, Any]]:
        """reset.

        Args:
            seed (None | int): seed
            options (dict[str, Any]): options

        Returns:
            tuple[Any, dict[str, Any]]:

        """
        raise NotImplementedError

    def begin_reset(
        self,
        seed: None | int = None,
        options: None | dict[str, Any] = dict(),
        drone_options: None | dict[str, Any] = dict(),
    ) -> None:
        """The first half of the reset function."""
        super().reset(seed=seed)

        # if we already have an env, disconnect from it
        if hasattr(self, "env"):
            self.env.disconnect()

        self.step_count = 0
        self.termination = False
        self.truncation = False
        self.state = None
        self.action = np.zeros((4,))
        self.reward = 0.0
        self.info = {}
        self.info["out_of_bounds"] = False
        self.info["collision"] = False
        self.info["env_complete"] = False

        if options is not None:
            if(not(self.active_rl_override)):
                pos_orn_flag = options['pos_orn_flag']
                flag = options['flag']
                lower_bound = options['lower_bound']
                upper_bound = options['upper_bound']
                mode = options['mode']
                #print(f'{rpy_flag} {lower_bound} {upper_bound} {mode}')
                if(mode == 0):
                    lower_bound = (pos_orn_flag == 1 or flag != 2)*(lower_bound)
                    sample = self.np_random.uniform(low=lower_bound, high=upper_bound,
                            size=1)
                    if(pos_orn_flag):
                        self.start_orn[0][flag] += sample[0]
                    else:
                        self.start_pos[0][flag] += sample[0]
                else:
                    sample = self.np_random.uniform(low=lower_bound, high=upper_bound, size=1)
                    sample_var = self.np_random.random()
                    val = math.floor(sample_var+0.5)
                    adder = (-1)*(1-val)*(sample[0]) + (val)*(sample[0])
                    if(pos_orn_flag):
                        self.start_orn[0][flag] = 0
                        self.start_orn[0][flag] += adder
                    else:
                        self.start_pos[0][flag] = 0
                        self.start_pos[0][flag] += ((flag == 2)*(abs(adder)) + (flag
                            != 2)*adder)

        # need to handle Nones
        if options is None:
            options = dict()
        if drone_options is None:
            drone_options = dict()

        # camera handling
        drone_options["use_camera"] = drone_options.get("use_camera", False) or bool(
            self.render_mode
        )
        drone_options["camera_fps"] = int(120 / self.env_step_ratio)

        self.start_pos = [self.np_random.uniform(low=self.start_pos_lower_bound[0],
                                   high=self.start_pos_upper_bound[0],
                                            size=1)[0],
                 self.np_random.uniform(low=self.start_pos_lower_bound[1],
                                   high=self.start_pos_upper_bound[1],
                                   size=1)[0],
                 self.np_random.uniform(low=self.start_pos_lower_bound[2],
                                   high=self.start_pos_upper_bound[2],
                                   size=1)[0]]
        self.start_pos = np.array([self.start_pos])

        self.goal_state = [self.np_random.uniform(low=self.goal_lower_bound[0],
                                   high=self.goal_upper_bound[0], size=1)[0],
                 self.np_random.uniform(low=self.goal_lower_bound[1],
                                   high=self.goal_upper_bound[1], size=1)[0],
                 self.np_random.uniform(low=self.goal_lower_bound[2],
                                   high=self.goal_upper_bound[2], size=1)[0]]
        self.goal_state = np.array(self.goal_state)

        # init env
        self.env = Aviary(
            start_pos=self.start_pos,
            start_orn=self.start_orn,
            drone_type="quadx",
            render=self.render_mode == "human",
            drone_options=drone_options,
            np_random=self.np_random,
            goal_state=self.goal_state,
            active_rl_override=self.active_rl_override,
        )
        #print(self.goal_state)
        #print(self.start_pos)
        #print(self.start_orn)
        self.start_pos = (self.save_pos).copy()
        self.start_orn = (self.save_orn).copy()

        if self.render_mode == "human":
            self.camera_parameters = self.env.getDebugVisualizerCamera()

    def end_reset(
        self, seed: None | int = None, options: None | dict[str, Any] = dict()
    ) -> None:
        """The tailing half of the reset function."""
        # register all new collision bodies
        self.env.register_all_new_bodies()

        # set flight mode
        self.env.set_mode(self.flight_mode)

        # wait for env to stabilize
        for _ in range(10):
            self.env.step()

        if (self.start_ang_vel is not None) and (self.start_lin_vel is not
                                                 None):
            d = self.env.drones[0]
            self.env.resetBaseVelocity(d.Id,
                                       linearVelocity=self.start_lin_vel,
                                       angularVelocity=self.start_ang_vel,)
            d.update_state()
        self.compute_state()

    def compute_state(self) -> None:
        """Computes the state of the QuadX."""
        raise NotImplementedError

    def compute_auxiliary(self) -> np.ndarray:
        """This returns the auxiliary state form the drone."""
        return self.env.aux_state(0)

    def compute_attitude(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """state.

        This returns the base attitude for the drone.
        - ang_vel (vector of 3 values)
        - ang_pos (vector of 3 values)
        - lin_vel (vector of 3 values)
        - lin_pos (vector of 3 values)
        - quaternion (vector of 4 values)
        """
        raw_state = self.env.state(0)

        # state breakdown
        ang_vel = raw_state[0]
        ang_pos = raw_state[1]
        lin_vel = raw_state[2]
        lin_pos = raw_state[3]

        # quaternion angles
        quaternion = p.getQuaternionFromEuler(ang_pos)

        #self.Z_vals.append(lin_pos[2])

        return ang_vel, ang_pos, lin_vel, lin_pos, quaternion

    def compute_term_trunc_reward(self) -> None:
        """compute_term_trunc_reward."""
        raise NotImplementedError

    def compute_base_term_trunc_reward(self) -> None:
        """compute_base_term_trunc_reward."""
        # exceed step count
        if self.step_count > self.max_steps:
            self.truncation |= True

        # if anything hits the floor, basically game over
        if np.any(self.env.contact_array[self.env.planeId]):
            self.reward = -100.0
            self.info["collision"] = True
            self.termination |= True

        # exceed flight dome
        if np.linalg.norm(self.env.state(0)[-1]) > self.flight_dome_size:
            self.reward = -100.0
            self.info["out_of_bounds"] = True
            self.termination |= True

    def step(self, action: np.ndarray) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        """Steps the environment.

        Args:
            action (np.ndarray): action

        Returns:
            state, reward, termination, truncation, info

        """
        # unsqueeze the action to be usable in aviary
        self.prev_action = self.action
        self.action = action.copy()

        # reset the reward and set the action
        self.reward = -0.1
        self.env.set_setpoint(0, action)

        # step through env, the internal env updates a few steps before the outer env
        for _ in range(self.env_step_ratio):
            # if we've already ended, don't continue
            if self.termination or self.truncation:
                break

            self.env.step()

            # compute state and done
            self.compute_state()
            self.compute_term_trunc_reward()

        # increment step count
        self.step_count += 1

        return self.state, self.reward, self.termination, self.truncation, self.info

    def render(self) -> np.ndarray:
        """Render."""
        check_numpy()
        if self.render_mode is None:
            raise ValueError(
                "Please set `render_mode='human'` or `render_mode='rgb_array'` in init to use this function."
            )

        if self.render_mode == "human":
            _, _, rgbaImg, _, _ = self.env.getCameraImage(
                width=self.render_resolution[1],
                height=self.render_resolution[0],
                viewMatrix=self.camera_parameters[2],
                projectionMatrix=self.camera_parameters[3],
            )
        elif self.render_mode == "rgb_array":
            _, _, rgbaImg, _, _ = self.env.getCameraImage(
                width=self.render_resolution[1],
                height=self.render_resolution[0],
                viewMatrix=self.env.drones[0].camera.view_mat,
                projectionMatrix=self.env.drones[0].camera.proj_mat,
            )
        else:
            raise ValueError(
                f"Unknown render mode {self.render_mode}, should not have ended up here"
            )

        rgbaImg = np.asarray(rgbaImg, dtype=np.uint8).reshape(
            self.render_resolution[0], self.render_resolution[1], -1
        )

        return rgbaImg
