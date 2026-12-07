# NanoRTS
NanoRTS is a real-time strategy environment written entirely in [JAX](https://github.com/google/jax), on the game of [MicroRTS](https://github.com/Farama-Foundation/MicroRTS): workers harvest resources, bases and barracks produce units, and two players fight until one is eliminated or the time limit is reached.

The whole game is a pure function, so `jit`, `vmap` and `lax.scan` work on it, and thousands of games run in parallel on one GPU. NanoRTS conforms to the [JaxMARL](https://github.com/FLAIROx/JaxMARL) interface and ships JAX ports of 15 MicroRTS bots, including competition winners, to train against.

The package holds two editions of the game:

| Edition | `make` id | Rules |
|:--|:--|:--|
| [NanoRTS](src/nanorts/nanorts/README.md) | `"NanoRTS"` | MicroRTS's rules, which it may extend: it adds the optional Barricade and Siege units |
| [NanoRTS-Classic](src/nanorts/nanorts_classic/README.md) | `"NanoRTS-Classic"` | Java MicroRTS, reproduced cycle for cycle, with a [MicroRTS-Py](https://github.com/Farama-Foundation/MicroRTS-Py) GridNet interface |

Each edition's README is its guide: observations, actions, bots, rendering, and what differs between the two.

# Basic Usage
Both editions follow the JaxMARL `MultiAgentEnv` interface:
```python
import jax
import jax.numpy as jnp
import nanorts

scenario = nanorts.map_name_to_scenario("basesWorkers8x8")
env = nanorts.make("NanoRTS", scenario=scenario)

key = jax.random.key(0)
key, reset_key = jax.random.split(key)

# Get an initial state and observation
obs, state = env.reset(reset_key)

# One row per unit slot; a policy picks legal rows from the masks
masks = env.get_avail_actions(state)
actions = {agent: jnp.zeros(env.layout.actions_shape, jnp.int32) for agent in env.agents}

# Step environment
obs, state, rewards, dones, infos = env.step(key, state, actions)
```
Here every unit waits. Sampling legal actions from the masks, running thousands of games under `vmap`, and playing against bots are in the [NanoRTS guide](src/nanorts/nanorts/README.md).

# Installation
The package needs Python 3.13 on Linux (x86_64 or aarch64). It is not on PyPI, so install it from GitHub:
```
pip install git+https://github.com/Doguhan58/NanoRTS.git
```
To work on the repository itself, clone it and let [uv](https://github.com/astral-sh/uv) create the environment from the lock file:
```
git clone https://github.com/Doguhan58/NanoRTS.git
cd NanoRTS
uv sync
```

## GPU
The dependencies include `jax[cuda13]`, so JAX runs on an NVIDIA GPU with a CUDA 13 driver when there is one, and on the CPU otherwise. To force the CPU, set:
```
export JAX_PLATFORMS=cpu
```
On an NVIDIA GPU, hand-written CUDA kernels replace parts of the step and of the bots. They give the same results as the JAX code, are on by default, and build on first use (under a minute for one GPU). `export NANORTS_KERNELS=0` turns them off.

# Play
To play an edition by hand, name it:
```
play nanorts
play nanorts-classic
```
From a clone, run `uv run play nanorts`. The first frame takes a few seconds to compile, and F1 shows the controls.

# Training
`baselines/ppo.py` is a PPO baseline that trains against a mix of bots and self-play:
```
uv run train
uv run train --preset microrts-py-bots total_timesteps=3e8
```
The default preset plays 8x8 against four bots and itself, and the `microrts-py-*` presets play 16x16. Config keys follow as `key=value`. Runs are written to `runs/` and logged to Weights & Biases, offline by default.

# Performance
These numbers are environment steps per second, summed over 4,096 parallel games. One step is one game cycle for both players. Every game is played from mid-game positions, from its own masks with sampled actions, so the games diverge as they would in training.

Measured on one RTX 4090 with JAX 0.11.1, `VERSION_ORIGINAL` and both sets of compiler options (see Gotchas):

| Scenario | Surface | Steps per second |
|:--|:--|--:|
| `basesWorkers8x8` | symbolic | 3.5 M |
| `basesWorkers8x8` | symbolic, partial observability | 3.3 M |
| `basesWorkers8x8` | pixels | 1.6 M |
| `basesWorkers16x16` | symbolic | 2.1 M |
| `basesWorkers16x16` | symbolic, partial observability | 1.8 M |

# Gotchas
### Keys
The key passed to `reset` seeds the environment for its whole life: every later episode and every random draw derives from it. Two environments with the same reset key play identical games. `step` accepts a key for interface compatibility but never reads it.

### Compiler options
Pass `nanorts.RECOMMENDED_COMPILER_OPTIONS` and `nanorts.DOUBLE_BUFFER_COMPILER_OPTIONS` to your outermost `jax.jit` only. A `jit` that carries `compiler_options` and is traced inside another `jit` raises a `ValueError`.

### Unit type table
The default table is `VERSION_ORIGINAL_FINETUNED`, the microRTS competition's, not the `VERSION_ORIGINAL` of Java MicroRTS and MicroRTS-Py. Pass `utt=UnitTypeTableVersion.ORIGINAL` to compare with MicroRTS-Py.

### Invalid actions
An illegal action does not raise an error: the unit waits instead. Values outside a column's range are not checked inside `jit`.

### Feature map dtype
Feature maps are `uint8` by default, and arithmetic on them wraps at 255. Cast them before computing with them, or pass `feature_dtype=jnp.int32`.

The [NanoRTS guide](src/nanorts/nanorts/README.md#gotchas) has the rest.
