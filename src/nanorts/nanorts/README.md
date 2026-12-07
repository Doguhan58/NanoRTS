# NanoRTS

`nanorts.nanorts` is the edition that plays MicroRTS's rules and may extend or change them. Its own additions are opt-in: under the two unit type tables it shares with [NanoRTS-Classic](../nanorts_classic/README.md), both editions play the same game today.

| | NanoRTS | NanoRTS-Classic |
|:--|:--|:--|
| `make` id | `"NanoRTS"` | `"NanoRTS-Classic"` |
| Package | `nanorts.nanorts` | `nanorts.nanorts_classic` |
| Rules | MicroRTS's, free to change | Java MicroRTS, cycle for cycle |
| Barricade and Siege units | yes, opt-in | no |
| MicroRTS-Py GridNet interface | no | yes |
| Bots | 15, plus two test bots for the new units | the same 15, proven against the Java AIs |
| Training | `baselines/ppo.py` with `edition=NanoRTS`, `baselines/ppo_nanorts.py` | `baselines/ppo.py` and its presets |

This page is the reference for the environment both editions share. All of it holds for NanoRTS-Classic under `nanorts.nanorts_classic`, except what is marked NanoRTS only.

[Usage](#usage) · [Scenarios](#scenarios) · [Barricade and Siege](#barricade-and-siege) · [Observations](#agents-and-observations) · [Actions](#actions) · [Masks](#masks-and-slot-cells) · [Rewards](#rewards-dones-and-infos) · [Options](#options) · [Vectorizing](#running-thousands-of-environments) · [Bots](#bots) · [Maps and rendering](#custom-maps-and-rendering) · [Play](#play) · [Training](#training) · [CUDA kernels](#cuda-kernels) · [Gotchas](#gotchas)

## Usage
```python
import jax
import nanorts

scenario = nanorts.map_name_to_scenario("basesWorkers8x8")
env = nanorts.make("NanoRTS", scenario=scenario)

key = jax.random.key(0)
key, reset_key = jax.random.split(key)
obs, state = env.reset(reset_key)

masks = env.get_avail_actions(state)
actions = {
    agent: sample_actions(agent_key, masks[agent], env.layout.action_widths)
    for agent, agent_key in zip(env.agents, jax.random.split(key, 2))
}

obs, state, rewards, dones, infos = env.step(key, state, actions)
```
`sample_actions` draws one legal action per unit from the masks. A policy replaces it in training:
```python
import jax.numpy as jnp
import numpy as np

def sample_actions(key, mask, widths):
    bounds = np.cumsum((0, *widths))
    keys = jax.random.split(key, len(widths))
    factors = [
        jax.random.categorical(k, jnp.where(mask[:, lo:hi], 0.0, -jnp.inf))
        for k, lo, hi in zip(keys, bounds[:-1], bounds[1:])
    ]
    return jnp.stack(factors, axis=-1).astype(jnp.int32)
```
`nanorts.map_name_to_scenario` and `nanorts.scenario_names` are this edition's. The types and modules used below come from `nanorts.nanorts`.

## Scenarios
The maps of MicroRTS's [`maps/`](https://github.com/Farama-Foundation/MicroRTS/tree/master/maps) folder ship with the package under `nanorts/maps/`, from 4 x 4 up to the 128 x 128 BroodWar maps. A scenario is named by its file name without `.xml`, for example `"basesWorkers12x12"`, `"GardenOfWar64x64"` or `"(4)Fortress.scxA"`, and `nanorts.scenario_names()` lists all 138.

The bots and the speed figures were measured on the two release maps, under `VERSION_ORIGINAL`:

| Scenario | Field | Unit slots per player |
|:--|:--|:--|
| `basesWorkers8x8` | 8 x 8 | 47 |
| `basesWorkers16x16` | 16 x 16 | 70 |

`map_name_to_scenario` takes the rules as keywords:
```python
from nanorts.nanorts.model import ConflictStrategy, UnitTypeTableVersion

scenario = nanorts.map_name_to_scenario(
    "basesWorkers16x16",
    utt=UnitTypeTableVersion.ORIGINAL,
    conflict_strategy=ConflictStrategy.CANCEL_RANDOM,
    max_cycles=3000,
)
```
- `utt` is the unit type table:
  - `VERSION_ORIGINAL_FINETUNED` (the default) is the table of the microRTS competition's classic track.
  - `VERSION_ORIGINAL` is Java's and MicroRTS-Py's default.
  - They differ in five values. Under the default, Heavy costs 3 (instead of 2), has 8 hit points (instead of 4) and moves in 10 cycles (instead of 12), a Base takes 200 cycles to build (instead of 250), and a Barracks 100 (instead of 200).
  - `VERSION_BARRICADE_SIEGE` (NanoRTS only) adds [two unit types](#barricade-and-siege).
- `conflict_strategy` decides two units that claim the same cell in the same cycle: `CANCEL_BOTH` (the default), `CANCEL_RANDOM` or `CANCEL_ALTERNATING`.
- `max_cycles` is the time limit, the default is 5000.
- `capacity_profile=False` gives 16x16 the larger slot count that can never overflow (see [Gotchas](#gotchas)).

## Barricade and Siege
NanoRTS only. `VERSION_BARRICADE_SIEGE` is the default table plus two unit types. Build the scenario with it, or switch a shipped scenario with `nanorts.make(..., utt=UnitTypeTableVersion.BARRICADE_SIEGE)`.

| Type | Id | Cost | Hit points | Produce time | Move time | Attack time | Damage | Produced by |
|:--|--:|--:|--:|--:|--:|--:|:--|:--|
| Barricade | 7 | 1 | 3 | 30 | - | - | - | Worker |
| Siege | 8 | 3 | 2 | 120 | 20 | 10 | Base 3, Barracks 4, Barricade 3, other types 0 | Barracks |

- **Barricade**: a destructible blocker.
  - A Worker builds it with PRODUCE into an adjacent cell, within squared distance 9 of an own Base or Barracks and not next to an enemy Base or Barracks.
  - It blocks every unit, its owner's included.
  - Every attacker but the Siege deals 1 to it, so needs three hits. A Siege destroys it in one.
  - Its owner may ATTACK it to clear it.
  - It does not keep its player alive.
- **Siege**: a slow Barracks unit that shells buildings.
  - Its ATTACK names one of four aims: the cell 3 cells up, right, down or left, which must be on the board.
  - The hit lands on the 3 x 3 beyond that cell, 3 to 5 cells along the aim.
  - Every Base, Barracks and Barricade there takes damage, its owner's included. Mobile units and Resources take none.
  - The order is valid when the 3 x 3 holds an enemy Base, Barracks or Barricade.

The stats are untuned starting values. Under this table `produce_type` has 9 values, the mask is `bool[C, 80]`, and 16x16 gets 80 unit slots per player.

## Agents and Observations
The agents are `player_0` and `player_1`. Each agent observes the board from its own point of view, so its own units always appear as owner 1.

| `surface` | Observation | Shape |
|:--|:--|:--|
| `"symbolic"` (default) | `obs[agent].feature_maps` | `uint8[H, W, 6]` |
| | `obs[agent].scalars` | `int32[4]` |
| `"pixels"` | `obs[agent].image` | `uint8[16H, 16W, 3]` |
| | `obs[agent].scalars` | `int32[4]` |

The six feature maps are MicroRTS's own, unnormalized:
1. hit points
2. carried resources, or the size of a resource pile
3. owner: 0 empty or neutral, 1 self, 2 opponent
4. unit type + 1
5. the kind of action the unit is executing
6. terrain (1 is a wall)

The scalars are `[own resources, opponent resources, cycle, alternating conflict count]`.

`partial_observability=True` hides everything outside the agent's units' sight radius.

## Actions
An action is one row per unit slot: `actions[agent]` is `int32[C, 7]`, where `C` is the scenario's slot count. Row `i` commands the unit in the agent's slot `i`.

| Column | Factor | Width | Values |
|:--|:--|:--|:--|
| 0 | `kind` | 6 | 0 NONE, 1 MOVE, 2 HARVEST, 3 RETURN, 4 PRODUCE, 5 ATTACK |
| 1 | `move_direction` | 4 | 0 up, 1 right, 2 down, 3 left |
| 2 | `harvest_direction` | 4 | 0 up, 1 right, 2 down, 3 left |
| 3 | `return_direction` | 4 | 0 up, 1 right, 2 down, 3 left |
| 4 | `produce_direction` | 4 | 0 up, 1 right, 2 down, 3 left |
| 5 | `produce_type` | 7 (9) | 0 Resource, 1 Base, 2 Barracks, 3 Worker, 4 Light, 5 Heavy, 6 Ranged (7 Barricade, 8 Siege) |
| 6 | `attack_offset` | 49 | target cell in the 7 x 7 window around the unit, `(dy + 3) * 7 + (dx + 3)` |

The values in parentheses hold under `VERSION_BARRICADE_SIEGE`, where a Siege's ATTACK names one of the four offsets 3 cells up, right, down or left.

- Each kind reads only its own parameter column. The other columns are ignored but must stay inside their ranges.
- Rows for empty slots and for busy units are ignored, so a unit keeps running the action it already has.
- `NONE` waits one cycle.
- `env.layout.action_widths` lists the widths, and `env.layout.actions_shape` gives the shape.

Actions may also be `uint8`, `int8` or `int16` when the dtype holds every factor value. `step` widens them to `int32` before decoding, so each value decodes as it would in `int32`, and `uint8` actions take a quarter of the bytes. Prefer `uint8`: a cast to `int8` wraps any value above 127 before the environment sees it. The declared action space stays `int32`.

## Masks and Slot Cells
- `env.get_avail_actions(state)[agent]` is `bool[C, 78]`: each row's seven factor masks concatenated in column order. A row whose slot holds no unit ready for a new command has only the `NONE` bit set. Masks are per factor, as in MicroRTS-Py: sample the kind, then the parameter of that kind.
- `env.get_slot_cells(state)[agent]` is `int32[C]`: the cell `y * W + x` where each slot's unit stands, or `-1` for an empty slot. A policy that reads a spatial feature map per unit uses it to find the unit.

A legal-looking action can still fail, for example when two units move into the same cell. A failed action becomes a timed `NONE`. Under `VERSION_BARRICADE_SIEGE`, a Worker's `produce_direction` and `produce_type` masks are not exact together, because a Barricade has placement rules the other buildings lack. A pair that is invalid together also becomes a `NONE`.

## Rewards, Dones and Infos
- `rewards[agent]` is the sparse game result, paid on the step that ends the episode: `+1` for a win, and `-1` for a loss or a draw. A draw is reaching the time limit, or both players being eliminated in the same cycle. Every other step pays `0`.
- `dones` has `player_0`, `player_1` and `__all__`, all equal.
- `infos` holds:
  - `terminated` (a player was eliminated) and `truncated` (the time limit was reached);
  - `winner` (`0`, `1` or `-1`) and `spawn_overflowed`;
  - `final_observation` and `final_valid`: the observation of the state that ended the episode, before the automatic reset.
- With `reward_components=True`, `infos["reward_components"][agent]` holds MicroRTS-Py's six shaped rewards as `float32[6]`, in the order of `nanorts.nanorts.adapters.jaxmarl.REWARD_COMPONENTS`: `win_loss`, `resource_gather`, `produce_worker`, `produce_building`, `attack`, `produce_combat_unit`.
  - Weighting them is up to you; `rewards` stays the sparse result.
  - They follow MicroRTS-Py's definitions, so `win_loss` pays `0` at the time limit.
  - Under `VERSION_BARRICADE_SIEGE`, `produce_combat_unit` also counts the Siege, producing a Barricade pays nothing, a Siege's ATTACK counts once against the opponent, and each ATTACK on an own Barricade pays `-1` in `attack`.

Episodes reset automatically inside `step`:
- By default (`autoreset="same_step"`) the step that ends an episode already returns the next episode's first observation, and `infos["final_observation"]` holds the ending one.
- With `autoreset="next_step"`, which requires `final_observation=False`, the step that ends an episode returns the ending observation with its rewards and `dones`. The following step resets: it ignores its actions and returns the next episode's first observation, with zero rewards and `dones`, `terminated` and `truncated` false.
- Each episode's observations, rewards and flags are the same in both modes. Next-step mode adds one transition per episode, and encodes one observation per step where the default with final observations encodes two.

## Options
```python
env = nanorts.make(
    "NanoRTS",
    scenario=scenario,
    utt=None,                     # keep the scenario's unit type table, or a UnitTypeTableVersion
    surface="symbolic",           # or "pixels"
    partial_observability=False,  # fog of war
    final_observation=True,       # False drops infos["final_observation"] and the work of computing it
    autoreset="same_step",        # "next_step" returns the ending observation and resets on the next step (needs final_observation=False)
    feature_dtype=None,           # uint8 by default; jnp.int16 or jnp.int32
    reward_components=False,      # add MicroRTS-Py's shaped reward components
)
```

## Running Thousands of Environments
Vectorize with `vmap` and roll out with `lax.scan`. Give every environment its own reset key: the reset key seeds that environment's whole stream of games.
```python
NUM_ENVS, NUM_STEPS = 4096, 128
env = nanorts.make("NanoRTS", scenario=scenario, final_observation=False)
widths = env.layout.action_widths

def rollout(key):
    key, reset_key = jax.random.split(key)
    obs, state = jax.vmap(env.reset)(jax.random.split(reset_key, NUM_ENVS))

    def one_step(state, key):
        masks = jax.vmap(env.get_avail_actions)(state)
        actions = {
            agent: jax.vmap(sample_actions, in_axes=(0, 0, None))(
                jax.random.split(agent_key, NUM_ENVS), masks[agent], widths
            )
            for agent, agent_key in zip(env.agents, jax.random.split(key, 2))
        }
        obs, state, rewards, dones, infos = jax.vmap(env.step)(
            jax.random.split(key, NUM_ENVS), state, actions
        )
        return state, (rewards["player_0"], dones["__all__"])

    return jax.lax.scan(one_step, state, jax.random.split(key, NUM_STEPS))

rollout = jax.jit(
    rollout,
    compiler_options={
        **nanorts.RECOMMENDED_COMPILER_OPTIONS,
        **nanorts.DOUBLE_BUFFER_COMPILER_OPTIONS,
    },
)
state, (rewards, dones) = rollout(jax.random.key(0))
```
On CUDA, the compiler options do two things:
- `RECOMMENDED_COMPILER_OPTIONS` captures every loop of a step in one CUDA graph, also in a rollout whose carry you donate, and stops XLA from rematerializing a buffer that a step updates in place.
- `DOUBLE_BUFFER_COMPILER_OPTIONS` runs two iterations of each fixed-length loop per trip.

Pass them to your outermost `jax.jit` only (see [Gotchas](#gotchas)).

## Bots
`nanorts.nanorts.bots` has JAX ports of 15 MicroRTS Java AIs, under the names MicroRTS-Py uses. NanoRTS claims no Java fidelity for them; [NanoRTS-Classic](../nanorts_classic/README.md#bots) carries the same bots and does.

| Bot | Java AI |
|:--|:--|
| `passiveAI` | `PassiveAI`: every unit waits |
| `randomAI` | `RandomBiasedSingleUnitAI`, MicroRTS-Py's `randomAI` |
| `randomBiasedAI` | `RandomBiasedAI` |
| `workerRushAI`, `lightRushAI`, `heavyRush`, `rangedRush` | `WorkerRush`, `LightRush`, `HeavyRush`, `RangedRush` with A* pathfinding |
| `workerDefense`, `lightDefense`, `heavyDefense`, `rangedDefense` | `WorkerDefense`, `LightDefense`, `HeavyDefense`, `RangedDefense` with A* pathfinding |
| `coacAI` | `CoacAI`, 2020 microRTS competition winner |
| `mayari` | `mayari`, 2021 competition winner (maps narrower than 24 cells) |
| `obiBotKenobi` | `ObiBotKenobi`, 2023 competition entry |
| `tma` | `TMA`, 2024 competition winner |

`bots.ROSTER` maps each name to its bot. Two test bots play only `VERSION_BARRICADE_SIEGE` and stay out of `ROSTER`: `barricadeDefense` walls its Base with Barricades and defends with Lights, and `siegePush` sends Sieges with a Light escort at the enemy Base.

### One Learner Against a Bot
`SeatEnv` is a one-agent JaxMARL environment. The agent `learner` plays one seat and the bot plays the other. `seat` is `"player_0"`, `"player_1"` or `"drawn"`; `"drawn"` picks a seat at random each episode.
```python
from nanorts.nanorts import bots

env = bots.SeatEnv(bots.coacAI, scenario=scenario, seat="drawn")
obs, state = env.reset(key)
mask = env.get_avail_actions(state)["learner"]
cells = env.get_slot_cells(state)["learner"]
obs, state, rewards, dones, infos = env.step(key, state, {"learner": actions})
```
`SeatEnv` takes the same keywords as `nanorts.make`. A bot plays only its own edition's scenarios.

### Mixing Opponents in One Batch
`GroupMix` steps groups of environments inside one `jit`. Each group is either a `SeatEnv` with its bot or a two-player environment from `nanorts.make` for self-play. Each bot runs only on its own group's lanes.

The batch is in learner rows: a seat lane is one row, and a self-play lane is two (one per player).
```python
mix = bots.GroupMix([
    bots.Group(nanorts.make("NanoRTS", scenario=scenario), 256),
    bots.Group(bots.SeatEnv(bots.workerRushAI, scenario=scenario, seat="drawn"), 512),
    bots.Group(bots.SeatEnv(bots.coacAI, scenario=scenario, seat="drawn"), 512),
])
rows, states = mix.reset(jax.random.split(key, mix.lanes))
masks = mix.get_avail_actions(states)                  # bool[mix.rows, C, 78]
cells = mix.get_slot_cells(states)                     # int32[mix.rows, C]
rows, states, rewards, dones, infos = mix.step(key, states, row_actions)
```
`mix.slices()` gives each group's rows. Every group must share the scenario and the options. On the CUDA kernel path, all groups' steps run as one kernel launch.

## Custom Maps and Rendering
Any MicroRTS map XML loads with the same keywords as the shipped scenarios:
```python
from nanorts.nanorts import content, rendering

game = content.load_game("path/to/map.xml", max_cycles=3000)
env = nanorts.make("NanoRTS", scenario=game)
```
`rendering.render` draws a state on the device:
```python
assets = rendering.prepare_assets(game.bucket, cell_pixels=32)
obs, state = env.reset(key)
image = rendering.render(state.core_state, game, assets)  # uint8[32H, 32W, 3]
```
To train on pixels without storing images, step the symbolic surface. Then draw images from the feature maps inside your own `jit` with `nanorts.nanorts.observations.pixels_from_symbolic(feature_maps, assets)`.

### Animation
`animation` draws the same game for people, on the host, with units that slide and act between steps. Take a snapshot of each state, then draw pairs of them, or replay a whole recording:
```python
from nanorts.nanorts import animation

assets = animation.prepare_assets(game, asset_set="medieval")
snapshot = animation.snapshot(state)  # pure, works under jit and vmap
scene = animation.Scene()
image = animation.draw(assets, was, now, fraction, presentation_ms, scene, marks=None, zoom=1)  # uint8[16H*zoom, 16W*zoom, 3]
scene = animation.advance(assets, was, now, presentation_ms, scene)  # once per cycle, before the frame at fraction 1
for image in animation.replay(assets, snapshots, cycles_per_second=20, frames_per_cycle=1, zoom=1): ...
```
`asset_set` is a built-in name or a folder of your own. A set holds `set.toml`, `floor.png`, `wall.png`, and one sprite sheet with its Aseprite JSON per unit type; the built-in `medieval` set under `art/medieval/` is the example to copy. `assets FOLDER` re-exports a folder's `.aseprite` originals with the Aseprite binary named by the `ASEPRITE` environment variable.

## Play
```
play nanorts
```
From a clone, run `uv run play nanorts`. The window shows the board animated, drawn from the medieval set, and the terminal shows the clock, both players' resources, and what the engine did with each command. The selected unit carries yellow corner brackets and, while busy, the cycles its action still needs. An order waiting for the next step shows a blue arrow toward its cell.

| Key | Action |
|:--|:--|
| click | select a unit |
| tab / 1 / 2 | switch the player you command |
| arrows / wasd | MOVE |
| h / r / p | HARVEST / RETURN / PRODUCE along the last direction |
| t | cycle the unit type PRODUCE builds, among the types the selected unit produces |
| x, then click | ATTACK the clicked cell |
| x, then an arrow | NanoRTS only: a Siege's ATTACK along that aim |
| n | NONE for 10 cycles |
| space / enter | step one cycle / run continuously |
| [ / ] | slower / faster |
| b | random opponent on / off |
| ctrl+r | restart |
| g / m | save what the window shows as `play-frame.png` / start and stop a recording |
| F1 | show the controls |
| esc / q | quit |

Options include `--map`, `--seed`, `--max-cycles`, `--utt`, `--conflict-strategy` and `--device cuda`; see `play nanorts --help`. To play with the new units, pass `--utt VERSION_BARRICADE_SIEGE`.

| Option | Meaning |
|:--|:--|
| `--asset-set` | A built-in name or a folder, `medieval` by default. A set that does not load is refused before the window opens. |
| `--tiles` | The static tile picture, with its marks: what the pixel observation draws. |
| `--cell-pixels` | 64 by default. In the animated window, a whole multiple of the set's cell (16 for the medieval set). |
| `--fps` | The recording's capture rate, 25 by default: one of 50, 25, 20, 10, 5, 4, 2 and 1. |
| `--record` | The recording's file, `play.gif` by default. It plays back at the speed the window showed. |

## Training
`baselines/ppo.py` trains either edition, and its presets pin NanoRTS-Classic. Pass `edition=NanoRTS` to train this one:
```
uv run train edition=NanoRTS
```
Its network is sized for the 7-type tables. `baselines/ppo_nanorts.py` is a copy for this edition whose sizes follow the environment's layout, so it also trains under `VERSION_BARRICADE_SIEGE`:
```
uv run python -m baselines.ppo_nanorts train utt=VERSION_BARRICADE_SIEGE
uv run python -m baselines.ppo_nanorts evaluate runs/<run>/params.msgpack
```
Videos as MP4 (`video_container=mp4`) need the optional extra `video`, which installs PyAV: `uv sync --extra video`, or `pip install "nanorts[video] @ git+https://github.com/Doguhan58/NanoRTS.git"`.

## CUDA Kernels
On NVIDIA GPUs, both editions replace parts of the step, and of the bots, with hand-written CUDA kernels. They give the same results as the JAX code and are on by default.

- **First use.** On Linux with an NVIDIA GPU, the first use of an edition's game code builds the kernels of both editions for the GPUs JAX sees, with the `nvcc` that the package installs and the system `g++`, into `~/.cache/nanorts/kernels` (set `NANORTS_KERNEL_CACHE` to change it). For one RTX 4090 the build takes under a minute on 12 cores. Without an NVIDIA GPU nothing is built and the JAX code runs.
- **Every architecture.** `uv run build_kernels` builds once for every GPU architecture `nvcc` supports (Turing and newer), for example to share one cache between machines. It takes about four minutes on 12 cores and works without a GPU. While that build is in the cache, every process loads it instead of building its own.
- **Off.** If the build fails, the package warns once and runs the JAX code. `export NANORTS_KERNELS=0` before importing `nanorts` skips the build and runs the JAX code.
- **Kernels only.** A process that runs all of its game code on the GPU, like a training run, can skip tracing the JAX code beside each kernel and start faster. Set `NANORTS_KERNELS=only`, or call `nanorts.kernels.only()` before the first `jit`; `baselines/ppo.py` does this on a GPU. Such a process then refuses to compile the game code for the CPU.

## Gotchas
### Keys
- The key passed to `reset` seeds the environment for its whole life. Every later episode and every random draw derives from that key and the episode count. If two environments get the same reset key, they play identical games.
- `step` accepts a key for interface compatibility but never reads it.
- `step` does not take a `reset_state`.

### Compiler options
Pass `RECOMMENDED_COMPILER_OPTIONS` only to your outermost `jax.jit`. If a `jit` that carries `compiler_options` is traced inside another `jit`, JAX raises a `ValueError`.

### Slot capacity on 16x16
By default, `basesWorkers16x16` gives each player 70 unit slots. That number was measured under `VERSION_ORIGINAL` and is not a proven bound. If a game ever needs more, `infos["spawn_overflowed"]` is set for the rest of that episode. Use `map_name_to_scenario(..., capacity_profile=False)` for 107 slots, which cannot overflow but is about 1.6x slower.

Under `VERSION_BARRICADE_SIEGE`, whose Barricades raise the unit count, `map_name_to_scenario` gives 16x16 80 slots instead. That held the most demanding measured play (58 units). Switching a 7-type scenario with `nanorts.make(..., utt=...)` keeps its 70.

### Unit type table
The default table is `VERSION_ORIGINAL_FINETUNED`, not the `VERSION_ORIGINAL` of Java's `new UnitTypeTable()` and of MicroRTS-Py. Pass `utt=UnitTypeTableVersion.ORIGINAL` to `map_name_to_scenario`, `load_game` or `nanorts.make` to compare with MicroRTS-Py. Units placed by a map file keep the hit points the file declares, so the Heavies of the `melee*Mixed*` maps start with 4 of their 8 hit points.

### Feature map dtype
Feature maps are `uint8` by default, and arithmetic on them wraps at 255. Cast them before computing with them, or pass `feature_dtype=jnp.int32`.

### Invalid actions
An illegal action does not raise an error: it becomes a timed `NONE`. Values outside a column's range are not checked inside `jit`. While debugging, check them on the host with `nanorts.nanorts.adapters.jaxmarl.check_actions(actions, layout=env.layout)`.

### Memory
- `infos["final_observation"]` stores a second set of observations every step. Pass `final_observation=False` if you don't need it, or add `autoreset="next_step"` if you need the ending observation without the second set.
- Pixel observations are large: with final observations on, 4,096 16x16 games produce about 3 GB of images per step. Prefer the symbolic surface together with `pixels_from_symbolic`.

### Import time
`import nanorts` is cheap: it imports neither edition. The first use of an edition's game code on Linux with an NVIDIA GPU builds the [CUDA kernels](#cuda-kernels), and the first use of `nanorts.make` imports `jaxmarl`, which takes about a second.
