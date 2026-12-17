from functools import partial

import gymnasium as gym
import jax
import jax.numpy as jnp

from rl_x.environments.mujoco_playground.h2_joystick_flat_terrain.mjx.box_space import BoxSpace
from rl_x.environments.mujoco_playground.h2_joystick_flat_terrain.mjx.wrapper_state import WrapperState


class RLXInfo(gym.Wrapper):
    def __init__(self, env, nr_envs):
        super().__init__(env)
        self.nr_envs = nr_envs

        h2_env = env.unwrapped
        # Actions in [-1, 1] for all algorithms; the env maps them to default_pose + a * action_scale
        self.single_action_space = BoxSpace(
            low=-jnp.ones(h2_env.action_size, dtype=jnp.float32),
            high=jnp.ones(h2_env.action_size, dtype=jnp.float32),
            shape=(h2_env.action_size,),
            dtype=jnp.float32,
            center=jnp.zeros(h2_env.action_size, dtype=jnp.float32),
            scale=jnp.ones(h2_env.action_size, dtype=jnp.float32),
        )
        self.single_observation_space = BoxSpace(
            low=-jnp.inf,
            high=jnp.inf,
            shape=env.observation_size["privileged_state"],
            dtype=jnp.float32,
        )
        self.policy_observation_indices = jnp.arange(
            env.observation_size["state"][0]
        )
        self.critic_observation_indices = jnp.arange(
            env.observation_size["privileged_state"][0]
        )

    @partial(jax.jit, static_argnums=(0, 2))
    def reset(self, key, eval_mode):
        # Domain randomization needs one key per env
        if key.shape[0] != self.nr_envs:
            key = jax.random.split(key[0], self.nr_envs)
        env_state = self.env.reset(key)
        info = {
            "rollout/episode_return": jnp.zeros(self.nr_envs),
            "rollout/episode_length": jnp.zeros(self.nr_envs),
            **env_state.metrics,
        }
        info_episode_store = {
            "episode_return": jnp.zeros(self.nr_envs),
            "episode_length": jnp.zeros(self.nr_envs),
        }
        return WrapperState(
            env_state=env_state,
            next_observation=env_state.obs["privileged_state"],
            actual_next_observation=env_state.obs["privileged_state"],
            reward=env_state.reward,
            terminated=jnp.zeros(self.nr_envs, dtype=jnp.bool),
            truncated=jnp.zeros(self.nr_envs, dtype=jnp.bool),
            info=info,
            info_episode_store=info_episode_store,
        )

    @partial(jax.jit, static_argnums=(0,))
    def step(self, wrapper_state, action):
        action = jnp.clip(action, -1, 1)
        env_state = self.env.step(wrapper_state.env_state, action)
        done = env_state.done.astype(jnp.bool)
        episode_return = wrapper_state.info_episode_store["episode_return"] + env_state.reward
        episode_length = wrapper_state.info_episode_store["episode_length"] + 1.0
        info = {
            "rollout/episode_return": jnp.where(
                done, episode_return, wrapper_state.info["rollout/episode_return"]
            ),
            "rollout/episode_length": jnp.where(
                done, episode_length, wrapper_state.info["rollout/episode_length"]
            ),
            **env_state.metrics,
        }
        info_episode_store = {
            "episode_return": jnp.where(done, jnp.zeros(self.nr_envs), episode_return),
            "episode_length": jnp.where(done, jnp.zeros(self.nr_envs), episode_length),
        }
        truncated = env_state.info["truncation"].astype(jnp.bool)
        return WrapperState(
            env_state=env_state,
            next_observation=env_state.obs["privileged_state"],
            actual_next_observation=env_state.obs["privileged_state"],
            reward=env_state.reward,
            terminated=done & ~truncated,
            truncated=truncated,
            info=info,
            info_episode_store=info_episode_store,
        )

    def render(self, wrapper_state):
        self.env.render(wrapper_state.env_state)
        return wrapper_state

    def close(self):
        pass
