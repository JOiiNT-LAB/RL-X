from ml_collections import config_dict


def get_config(environment_name):
    config = config_dict.ConfigDict()

    config.name = environment_name
    config.type = "H2JoystickFlatTerrain"
    config.seed = 1
    config.nr_envs = 512
    config.use_domain_randomization = False
    # Playground config overrides: JSON string or path to a JSON file, e.g. {"reward_config.stance_ratio": 0.6}
    config.playground_config_overrides = ""
    config.render = False
    config.copy_train_env_for_eval = True

    return config
