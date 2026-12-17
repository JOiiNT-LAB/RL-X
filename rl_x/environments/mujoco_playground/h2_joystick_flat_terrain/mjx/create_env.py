import functools
import json
import logging
import os

import jax
from mujoco_playground import registry, wrapper

from rl_x.environments.mujoco_playground.h2_joystick_flat_terrain.mjx.general_properties import GeneralProperties
from rl_x.environments.mujoco_playground.h2_joystick_flat_terrain.mjx.wrappers import RLXInfo

rlx_logger = logging.getLogger("rl_x")

def create_train_and_eval_env(config):
    if config.environment.render:
        raise NotImplementedError("Rendering is not supported yet.")

    playground_config = registry.get_default_config(config.environment.type)
    overrides = config.environment.playground_config_overrides
    if os.path.isfile(os.path.expanduser(overrides)):
        with open(os.path.expanduser(overrides)) as f:
            overrides = f.read()
    overrides = json.loads(overrides) if overrides else {}
    overrides["impl"] = "jax"
    playground_config.update_from_flattened_dict(overrides)
    rlx_logger.info(f"Playground config overrides: {overrides}")

    # Save the full env config in the run folder
    if config.runner.mode == "train" and config.runner.save_model:
        run_path = os.path.abspath(f"runs/{config.runner.project_name}/{config.runner.exp_name}/{config.runner.run_name}")
        os.makedirs(run_path, exist_ok=True)
        with open(os.path.join(run_path, "config.json"), "w") as f:
            json.dump(playground_config.to_dict(), f, indent=4)

    randomizer = None
    if config.environment.use_domain_randomization:
        # Playground randomizers need one rng key per env
        randomization_keys = jax.random.split(jax.random.PRNGKey(config.environment.seed), config.environment.nr_envs)
        randomizer = functools.partial(registry.get_domain_randomizer(config.environment.type), rng=randomization_keys)

    def create_env():
        env = registry.load(config.environment.type, config=playground_config)
        env = wrapper.wrap_for_brax_training(
            env,
            episode_length=playground_config.episode_length,
            action_repeat=playground_config.action_repeat,
            randomization_fn=randomizer,
        )
        env = RLXInfo(env, config.environment.nr_envs)
        env.horizon = playground_config.episode_length
        env.general_properties = GeneralProperties
        return env

    train_env = create_env()
    if config.environment.copy_train_env_for_eval:
        return train_env, train_env

    return train_env, create_env()
