- [Training H2 with RL-X](#training-h2-with-rl-x)
	- [Integration steps performed](#integration-steps-performed)
	- [Changes compared with the G1 adapter](#changes-compared-with-the-g1-adapter)
	- [How the adapter reaches the H2 task](#how-the-adapter-reaches-the-h2-task)
	- [Setup](#setup)
	- [Verify the integration](#verify-the-integration)
	- [Algorithm parameters](#algorithm-parameters)
		- [PPO (`ppo.flax_full_jit`)](#ppo-ppoflax_full_jit)
		- [SAC (`sac.flax_full_jit`)](#sac-sacflax_full_jit)
		- [FastTD3 (`fasttd3.flax_full_jit`)](#fasttd3-fasttd3flax_full_jit)
		- [Launch examples with parameters explicitly set](#launch-examples-with-parameters-explicitly-set)
	- [Train](#train)
	- [H2 tuning note](#h2-tuning-note)
	- [H2 joystick support](#h2-joystick-support)
		- [View H2 or run a trained PPO policy](#view-h2-or-run-a-trained-ppo-policy)

# Training H2 with RL-X

This adapter lets RL-X use the H2 joystick tasks already registered by the
MuJoCo Playground checkout. It does not copy or modify Playground's H2 source.

## Integration steps performed

MuJoCo Playground already implements and registers `H2JoystickFlatTerrain` and
`H2JoystickRoughTerrain`. I left that upstream task code unchanged and added an
RL-X adapter in this repository:

1. Added `mjx/__init__.py` to register the RL-X environment. RL-X derives the
	 environment name from its package path, so its name is
	 `mujoco_playground.h2_joystick_flat_terrain.mjx`.
2. Added `default_config.py` with `H2JoystickFlatTerrain` as the default task,
	 512 parallel environments as the starting configuration, and flags for
	 domain randomization, rendering, and train/eval environment sharing.
3. Added `create_env.py` to load the task from Playground's registry, set
	 `impl="jax"`, apply Playground's Brax wrapper, and add RL-X metadata. H2's
	 upstream config defaults to Warp; RL-X's full-JIT algorithms need the MJX
	 JAX path.
4. Added `wrappers.py` to expose the observation/action spaces and episode
	 information expected by RL-X. H2 has 31 actuators, but its policy controls
	 29 joints; the wrapper selects the joint limits using H2's policy-joint
	 indices so the action space is 29-dimensional.
5. Added `general_properties.py` to declare continuous actions, flat
	 observations, the JAX data interface, and JAX simulation. This allows RL-X
	 to check compatibility with `ppo.flax_full_jit`, `fasttd3.flax_full_jit`,
	 and `sac.flax_full_jit`.

The resulting RL-X adapter files are:

- `mjx/__init__.py` — environment registration.
- `mjx/default_config.py` — RL-X environment defaults.
- `mjx/create_env.py` — Playground loading and RL-X wrapping.
- `mjx/wrappers.py` — RL-X spaces, observations, and episode state.
- `mjx/box_space.py` and `mjx/wrapper_state.py` — JAX space and state helpers.
- `mjx/general_properties.py` — framework compatibility declarations.

## Changes compared with the G1 adapter

The H2 adapter follows the same RL-X environment pattern as
`g1_joystick_flat_terrain/mjx`, but has these H2-specific differences:

| Area | G1 adapter | H2 adapter |
|---|---|---|
| Registration and default task | G1 environment package; `G1JoystickFlatTerrain` | H2 environment package; `H2JoystickFlatTerrain` |
| Default number of environments | 4096 | 512, a more conservative starting value for H2 |
| MJX implementation selection | Does not set `impl` in the adapter | Explicitly sets the Playground config's `impl` to `"jax"` |
| Action-space joint limits | Uses `mj_model.jnt_range[1:]` directly | Selects `mj_model.jnt_range[1:]` using H2's `_policy_joint_ids` |
| Action-space size | Uses the wrapped environment's `action_size` | Uses H2's `action_size`, which is 29 policy joints out of 31 actuators |
| Environment construction | Creates train and eval environments in separate repeated blocks | Uses one helper to create each environment, then shares or separately creates eval as configured |
| Space/state helper modules | Imports `BoxSpace` and `WrapperState` from the G1 adapter | Has corresponding helper modules in the H2 adapter package |

The joint-limit selection is the key robot-specific change: the H2 joystick
policy omits the two head joints, so its actions and action-space bounds must
both represent the 29 controlled joints. The other wrapper behavior (clipping
policy actions, returning the privileged observation, recording episode
statistics, and reporting termination versus truncation) follows the same
RL-X interface as G1.

Both adapters declare flat observations, continuous actions, the JAX interface,
and JAX simulation. H2's `create_env.py` explicitly requests `"jax"` from
Playground before loading the task; its selected implementation is therefore
clear regardless of the upstream task default.

## How the adapter reaches the H2 task

The adapter does not copy the H2 implementation. The editable install in the
setup section makes `import mujoco_playground` load the local Playground
checkout, including its H2 source.

When RL-X creates this environment, `mjx/create_env.py` calls
`mujoco_playground.registry.get_default_config("H2JoystickFlatTerrain")` and
`mujoco_playground.registry.load("H2JoystickFlatTerrain", ...)`. The registry
is Playground's catalog of task names and constructors. Its locomotion entries
map `H2JoystickFlatTerrain` to the `Joystick` class in
`mujoco_playground/_src/locomotion/h2/joystick.py`. That task uses the H2 base
environment in `mujoco_playground/_src/locomotion/h2/base.py`, which loads
the H2 XML models and assets.

In short, environment creation follows this path:

```text
RL-X Runner
	-> RL-X H2 adapter (mjx/create_env.py)
	-> MuJoCo Playground registry
	-> H2 Joystick task (locomotion/h2/joystick.py)
	-> H2 base environment and model assets (locomotion/h2/base.py)
```

The adapter then wraps the created Playground task for RL-X. The task code
continues to define H2's simulation, observations, rewards, and dynamics; the
adapter provides the JAX/Brax setup and RL-X-compatible spaces and episode
state.

All three supported algorithms—`ppo.flax_full_jit`, `sac.flax_full_jit`, and
`fasttd3.flax_full_jit`—use this same adapter and H2 task when given the same
`--environment.type` (for example, `H2JoystickFlatTerrain`). The algorithm
changes how the policy is learned, not which H2 simulation, rewards, or
observations the environment provides. Each run creates its own environment
instance; use `H2JoystickRoughTerrain` instead if you want to change the task
terrain.

## Setup

Use the same Python environment for RL-X, JAX, and MuJoCo Playground. In the
setup used for this integration, it was the `rlx` Conda environment:

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate rlx
```

Install RL-X and its dependencies in this environment using the repository
setup instructions for your GPU/CPU configuration. Install the local
MuJoCo Playground source checkout editable, without replacing the environment's
already-installed dependency versions:

```bash
python -m pip install --no-deps -e ~/ros2_ws/src/RL/mujoco_playground
```

I used the equivalent explicit interpreter command:

```bash
~/miniconda3/envs/rlx/bin/python -m pip install --no-deps -e \
	~/ros2_ws/src/RL/mujoco_playground
```

The local checkout then provides Playground's H2 registry entries. On the first
H2 environment load, Playground also downloads its pinned MuJoCo Menagerie
assets if they are missing.

## Verify the integration

From the RL-X repository root, confirm the registered environment and its
default task:

```bash
cd ~/ros2_ws/src/RL/RL-X
python -c '
import mujoco_playground
import rl_x.environments.mujoco_playground.h2_joystick_flat_terrain.mjx as h2
from rl_x.environments.environment_manager import get_environment_config

assert "H2JoystickFlatTerrain" in mujoco_playground.registry.ALL_ENVS
name = h2.MUJOCO_PLAYGROUND_H2_JOYSTICK_FLAT_TERRAIN_MJX
print(name, get_environment_config(name).type)
'
```

The expected RL-X name is
`mujoco_playground.h2_joystick_flat_terrain.mjx`; the default Playground task
should be `H2JoystickFlatTerrain`.

To confirm RL-X can construct the environment, reset it, and take one action
without running a training job:

```bash
python - <<'PY'
import jax
import jax.numpy as jnp
import rl_x.environments.mujoco_playground.h2_joystick_flat_terrain.mjx
from ml_collections import config_dict
from rl_x.environments.environment_manager import (
		get_environment_config,
		get_environment_create_train_and_eval_env,
)

name = "mujoco_playground.h2_joystick_flat_terrain.mjx"
environment_config = get_environment_config(name)
environment_config.nr_envs = 1
config = config_dict.ConfigDict()
config.environment = environment_config
train_env, _ = get_environment_create_train_and_eval_env(name)(config)
assert train_env.single_action_space.shape == (29,)

state = train_env.reset(jax.random.split(jax.random.PRNGKey(0), 1), False)
state = train_env.step(state, jnp.zeros((1, 29), dtype=jnp.float32))
assert state.reward.shape == (1,)
print("H2 reset and step succeeded; action shape:", train_env.single_action_space.shape)
PY
```

Finally, check that Runner accepts each algorithm/environment combination and
prints its config. These checks do not start training:

```bash
for algorithm in ppo.flax_full_jit fasttd3.flax_full_jit sac.flax_full_jit; do
	python experiments/experiment.py \
		--algorithm.name="$algorithm" \
		--environment.name=mujoco_playground.h2_joystick_flat_terrain.mjx \
		--environment.type=H2JoystickFlatTerrain \
		--runner.mode=show_config
done
```

I also checked Python syntax and whitespace for the new adapter files. A full
training run was not part of these checks.

## Algorithm parameters

Set parameters as command-line flags when launching an experiment. Use the
algorithm-specific prefix `--algorithm.`; for example,
`--algorithm.learning_rate=0.0003`. These values override defaults for that
run and do not edit the source. The tables list the fields defined by each
algorithm's `flax_full_jit/default_config.py`; RL-X may also expose runner and
environment flags.

Select one algorithm with `--algorithm.name`:
`ppo.flax_full_jit`, `sac.flax_full_jit`, or `fasttd3.flax_full_jit`.

### PPO (`ppo.flax_full_jit`)

| Parameter | Default | Description |
|---|---:|---|
| `device` | `"gpu"` | JAX device selection (`"cpu"` or `"gpu"`). |
| `nr_parallel_seeds` | `1` | Number of parallel random-seed runs. |
| `total_timesteps` | `2e9` | Total environment transitions to train. |
| `learning_rate` | `4e-4` | Optimizer learning rate. |
| `anneal_learning_rate` | `True` | Linearly anneal learning rate during training. |
| `nr_steps` | `128` | Rollout steps collected per environment per update. |
| `nr_epochs` | `10` | Optimization epochs per collected batch. |
| `minibatch_size` | `32768` | Transitions per optimization minibatch. |
| `gamma` | `0.99` | Reward discount factor. |
| `gae_lambda` | `0.9` | Generalized Advantage Estimation parameter. |
| `clip_range` | `0.1` | PPO policy-ratio clipping range. |
| `entropy_coef` | `0.0` | Entropy regularization coefficient. |
| `critic_coef` | `1.0` | Value/critic loss coefficient. |
| `max_grad_norm` | `5.0` | Maximum gradient norm. |
| `std_dev` | `1.0` | Initial policy action standard deviation. |
| `action_clipping_and_rescaling` | `False` | Enable the algorithm's action clipping/rescaling option. |
| `evaluation_and_save_frequency` | `17301504` | Training-step interval for evaluation/checkpoint handling; `-1` derives it from the run length. |
| `evaluation_active` | `False` | Enable periodic evaluation. |

### SAC (`sac.flax_full_jit`)

| Parameter | Default | Description |
|---|---:|---|
| `device` | `"gpu"` | JAX device selection (`"cpu"` or `"gpu"`). |
| `nr_parallel_seeds` | `1` | Number of parallel random-seed runs. |
| `total_timesteps` | `2e9` | Total environment transitions to train. |
| `learning_rate` | `3e-4` | Optimizer learning rate. |
| `anneal_learning_rate` | `False` | Linearly anneal learning rates during training. |
| `buffer_size` | `1e6` | Replay-buffer capacity. |
| `learning_starts` | `0` | Environment steps to collect before learning begins. |
| `batch_size` | `256` | Replay transitions per gradient update. |
| `tau` | `0.005` | Target-network soft-update coefficient. |
| `gamma` | `0.99` | Reward discount factor. |
| `target_entropy` | `"auto"` | Target policy entropy; `"auto"` derives it from action dimension. |
| `log_std_min` | `-20` | Minimum policy log standard deviation. |
| `log_std_max` | `2` | Maximum policy log standard deviation. |
| `logging_frequency` | `100000` | Training-step interval for logging. |
| `evaluation_and_save_frequency` | `25600000` | Training-step interval for evaluation/checkpoint handling; `-1` derives it from the run length. |
| `evaluation_active` | `False` | Enable periodic evaluation. |
| `evaluation_episodes` | `10` | Episodes per evaluation. |

### FastTD3 (`fasttd3.flax_full_jit`)

| Parameter | Default | Description |
|---|---:|---|
| `device` | `"gpu"` | JAX device selection (`"cpu"` or `"gpu"`). |
| `nr_parallel_seeds` | `1` | Number of parallel random-seed runs. |
| `total_timesteps` | `2000158720` | Total environment transitions to train. |
| `learning_rate` | `3e-4` | Optimizer learning rate. |
| `anneal_learning_rate` | `False` | Linearly anneal learning rates during training. |
| `weight_decay` | `0.1` | Optimizer weight decay. |
| `batch_size` | `32768` | Transitions per training batch. |
| `buffer_size_per_env` | `10240` | Replay-buffer capacity per environment. |
| `learning_starts` | `10` | Replay warm-up, in multiples of the number of environments. |
| `v_min` | `-10.0` | Minimum support value for the distributional critic. |
| `v_max` | `10.0` | Maximum support value for the distributional critic. |
| `tau` | `0.1` | Target-network soft-update coefficient. |
| `gamma` | `0.97` | Reward discount factor. |
| `nr_atoms` | `101` | Number of atoms in the distributional critic. |
| `n_steps` | `1` | Number of steps in each return target. |
| `noise_std_min` | `0.001` | Minimum exploration-noise standard deviation. |
| `noise_std_max` | `0.4` | Maximum exploration-noise standard deviation. |
| `smoothing_epsilon` | `0.001` | Epsilon used by the policy smoothing operation. |
| `smoothing_clip_value` | `0.5` | Clip bound for policy smoothing noise. |
| `nr_critic_updates_per_policy_update` | `2` | Critic updates per policy update. |
| `nr_policy_updates_per_step` | `1` | Policy updates per environment step. |
| `clipped_double_q_learning` | `True` | Enable clipped double-Q targets. |
| `max_grad_norm` | `-1.0` | Maximum gradient norm; `-1.0` disables clipping. |
| `action_clipping_and_rescaling` | `False` | Enable the algorithm's action clipping/rescaling option. |
| `enable_observation_normalization` | `True` | Normalize observations. |
| `normalizer_epsilon` | `1e-8` | Numerical epsilon for observation normalization. |
| `logging_frequency` | `40960` | Training-step interval for logging. |
| `evaluation_and_save_frequency` | `18350080` | Training-step interval for evaluation/checkpoint handling; `-1` derives it from the run length. |
| `evaluation_active` | `False` | Enable periodic evaluation. |

### Launch examples with parameters explicitly set

These commands explicitly pass every parameter listed in the matching table.
The reduced `total_timesteps` and `evaluation_and_save_frequency=-1` make them
shorter example runs; adjust those values for a real experiment. The examples
select `device=gpu`, matching the algorithm defaults. If you are running on
CPU, set it to `cpu`.

```bash
python experiments/experiment.py \
	--algorithm.name=ppo.flax_full_jit \
	--algorithm.device=gpu \
	--algorithm.nr_parallel_seeds=1 \
	--algorithm.total_timesteps=32768 \
	--algorithm.learning_rate=0.0004 \
	--algorithm.anneal_learning_rate=True \
	--algorithm.nr_steps=128 \
	--algorithm.nr_epochs=10 \
	--algorithm.minibatch_size=32768 \
	--algorithm.gamma=0.99 \
	--algorithm.gae_lambda=0.9 \
	--algorithm.clip_range=0.1 \
	--algorithm.entropy_coef=0.0 \
	--algorithm.critic_coef=1.0 \
	--algorithm.max_grad_norm=5.0 \
	--algorithm.std_dev=1.0 \
	--algorithm.action_clipping_and_rescaling=False \
	--algorithm.evaluation_and_save_frequency=-1 \
	--algorithm.evaluation_active=False \
	--environment.name=mujoco_playground.h2_joystick_flat_terrain.mjx \
	--environment.type=H2JoystickFlatTerrain \
	--environment.nr_envs=256 \
	--runner.mode=train
```

```bash
python experiments/experiment.py \
	--algorithm.name=sac.flax_full_jit \
	--algorithm.device=gpu \
	--algorithm.nr_parallel_seeds=1 \
	--algorithm.total_timesteps=122880 \
	--algorithm.learning_rate=0.0003 \
	--algorithm.anneal_learning_rate=False \
	--algorithm.buffer_size=1000000 \
	--algorithm.learning_starts=0 \
	--algorithm.batch_size=256 \
	--algorithm.tau=0.005 \
	--algorithm.gamma=0.99 \
	--algorithm.target_entropy=auto \
	--algorithm.log_std_min=-20 \
	--algorithm.log_std_max=2 \
	--algorithm.logging_frequency=40960 \
	--algorithm.evaluation_and_save_frequency=-1 \
	--algorithm.evaluation_active=False \
	--algorithm.evaluation_episodes=10 \
	--environment.name=mujoco_playground.h2_joystick_flat_terrain.mjx \
	--environment.type=H2JoystickFlatTerrain \
	--environment.nr_envs=256 \
	--runner.mode=train
```

```bash
python experiments/experiment.py \
	--algorithm.name=fasttd3.flax_full_jit \
	--algorithm.device=gpu \
	--algorithm.nr_parallel_seeds=1 \
	--algorithm.total_timesteps=40960 \
	--algorithm.learning_rate=0.0003 \
	--algorithm.anneal_learning_rate=False \
	--algorithm.weight_decay=0.1 \
	--algorithm.batch_size=32768 \
	--algorithm.buffer_size_per_env=10240 \
	--algorithm.learning_starts=10 \
	--algorithm.v_min=-10.0 \
	--algorithm.v_max=10.0 \
	--algorithm.tau=0.1 \
	--algorithm.gamma=0.97 \
	--algorithm.nr_atoms=101 \
	--algorithm.n_steps=1 \
	--algorithm.noise_std_min=0.001 \
	--algorithm.noise_std_max=0.4 \
	--algorithm.smoothing_epsilon=0.001 \
	--algorithm.smoothing_clip_value=0.5 \
	--algorithm.nr_critic_updates_per_policy_update=2 \
	--algorithm.nr_policy_updates_per_step=1 \
	--algorithm.clipped_double_q_learning=True \
	--algorithm.max_grad_norm=-1.0 \
	--algorithm.action_clipping_and_rescaling=False \
	--algorithm.enable_observation_normalization=True \
	--algorithm.normalizer_epsilon=1e-8 \
	--algorithm.logging_frequency=40960 \
	--algorithm.evaluation_and_save_frequency=-1 \
	--algorithm.evaluation_active=False \
	--environment.name=mujoco_playground.h2_joystick_flat_terrain.mjx \
	--environment.type=H2JoystickFlatTerrain \
	--environment.nr_envs=256 \
	--runner.mode=train
```

To see the resolved defaults and available config for a combination without
training, use `--runner.mode=show_config` as in the verification command above.

## Train

From the RL-X repository root, start with a short run and a modest number of
parallel environments to check memory use and compilation. These commands start
training; the short durations below are smoke tests, not intended to produce a
trained policy.

```bash
cd ~/ros2_ws/src/RL/RL-X
python experiments/experiment.py \
	--algorithm.name=ppo.flax_full_jit \
	--algorithm.total_timesteps=32768 \
	--algorithm.evaluation_and_save_frequency=-1 \
	--environment.name=mujoco_playground.h2_joystick_flat_terrain.mjx \
	--environment.type=H2JoystickFlatTerrain \
	--environment.nr_envs=256 \
	--runner.mode=train
```

Use these corresponding commands to run FastTD3 and SAC:

```bash
python experiments/experiment.py \
	--algorithm.name=fasttd3.flax_full_jit \
	--algorithm.total_timesteps=40960 \
	--algorithm.logging_frequency=40960 \
	--algorithm.evaluation_and_save_frequency=-1 \
	--environment.name=mujoco_playground.h2_joystick_flat_terrain.mjx \
	--environment.type=H2JoystickFlatTerrain \
	--environment.nr_envs=256 \
	--runner.mode=train

python experiments/experiment.py \
	--algorithm.name=sac.flax_full_jit \
	--algorithm.total_timesteps=122880 \
	--algorithm.logging_frequency=40960 \
	--algorithm.evaluation_and_save_frequency=-1 \
	--environment.name=mujoco_playground.h2_joystick_flat_terrain.mjx \
	--environment.type=H2JoystickFlatTerrain \
	--environment.nr_envs=256 \
	--runner.mode=train
```

For rough terrain, change the type to `H2JoystickRoughTerrain`. Increase
`--environment.nr_envs` only after confirming that the available accelerator
memory can accommodate it.

## H2 tuning note

The adapter preserves Playground's H2 task reward and control defaults. Read
the upstream H2 task notes before long training runs: they identify candidate
reward, orientation, joint action-scale, and randomization adjustments that may
be important for H2. In particular, Playground currently defaults to
`action_scale=0.5`; validate training behavior before deciding whether to
override it.



## H2 joystick support

RL-X includes an H2 adapter at
[`h2_joystick_flat_terrain/mjx`](h2_joystick_flat_terrain/mjx). It loads
`H2JoystickFlatTerrain` (or `H2JoystickRoughTerrain`) from the MuJoCo
Playground registry, selects the MJX JAX implementation, and exposes the
29 policy-controlled joints to RL-X. The H2 task implementation remains in the
MuJoCo Playground checkout; see the [H2 training guide](h2_joystick_flat_terrain/README.md)
for setup, verification, PPO/SAC/FastTD3 configurations, and training commands.

### View H2 or run a trained PPO policy

The helper scripts live in the parent `RL/scripts` directory. Activate the
Conda environment containing RL-X and MuJoCo Playground before running them:

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate rlx
```

Start H2 PPO training with:

```bash
~/ros2_ws/src/RL/scripts/ppo_train.sh
```

For SAC or FastTD3, use:

```bash
~/ros2_ws/src/RL/scripts/sac_train.sh
~/ros2_ws/src/RL/scripts/fasttd3_train.sh
```

The script trains `ppo.flax_full_jit` on `H2JoystickFlatTerrain`, writes its
console output to `RL-X/experiments/log/h2_ppo_out_and_err.txt`, and saves
checkpoints as `latest.model` under the run's
`experiments/runs/h2/h2/<run_name>/models/` directory. SAC and FastTD3 use
separate run directories (`runs/h2/sac` and `runs/h2/fasttd3`) and log files.

Open the H2 model in its initial pose:

```bash
python ~/ros2_ws/src/RL/scripts/view_h2.py
```

To run a trained policy, use the matching inference script. Each selects the
newest `latest.model` for its algorithm if no checkpoint path is provided. The
viewer opens by default; `--viewer no` runs one episode without a GUI and
prints the episode return:

```bash
# Run the latest checkpoint with the MuJoCo viewer.
~/ros2_ws/src/RL/scripts/ppo_inference.sh --viewer yes
~/ros2_ws/src/RL/scripts/sac_inference.sh --viewer yes
~/ros2_ws/src/RL/scripts/fasttd3_inference.sh --viewer yes

# Run a specific checkpoint without a GUI.
~/ros2_ws/src/RL/scripts/ppo_inference.sh \
	runs/h2/h2/<run_name>/models/latest.model --viewer no
~/ros2_ws/src/RL/scripts/sac_inference.sh \
	runs/h2/sac/<run_name>/models/latest.model --viewer no
~/ros2_ws/src/RL/scripts/fasttd3_inference.sh \
	runs/h2/fasttd3/<run_name>/models/latest.model --viewer no
```

The generic `view_h2.py` can also load checkpoints directly. Specify the
algorithm because checkpoint formats and policy action processing differ:

```bash
python ~/ros2_ws/src/RL/scripts/view_h2.py \
	--checkpoint ~/ros2_ws/src/RL/RL-X/experiments/runs/h2/h2/<run_name>/models/latest.model \
	--algorithm=ppo.flax_full_jit \
	--viewer yes

python ~/ros2_ws/src/RL/scripts/view_h2.py \
	--checkpoint ~/ros2_ws/src/RL/RL-X/experiments/runs/h2/sac/<run_name>/models/latest.model \
	--algorithm=sac.flax_full_jit \
	--viewer yes

python ~/ros2_ws/src/RL/scripts/view_h2.py \
	--checkpoint ~/ros2_ws/src/RL/RL-X/experiments/runs/h2/fasttd3/<run_name>/models/latest.model \
	--algorithm=fasttd3.flax_full_jit \
	--viewer yes
```

The graphical viewer requires a desktop/display session. Headless inference
does not open a window.