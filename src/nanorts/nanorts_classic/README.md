# NanoRTS-Classic

`nanorts.nanorts_classic` is the edition that reproduces Java [MicroRTS](https://github.com/Farama-Foundation/MicroRTS) cycle for cycle: the order in which actions are admitted, how conflicts between units are resolved and how long each action takes. Use it to compare with MicroRTS and [MicroRTS-Py](https://github.com/Farama-Foundation/MicroRTS-Py), or when the game must stay the reference one. [NanoRTS](../nanorts/README.md) is the edition that adds rules.

## Usage
Classic builds its scenarios with its own `map_name_to_scenario`:
```python
import jax
import nanorts
from nanorts import nanorts_classic

scenario = nanorts_classic.map_name_to_scenario("basesWorkers8x8")
env = nanorts.make("NanoRTS-Classic", scenario=scenario)

obs, state = env.reset(jax.random.key(0))
```
From here the environment is the one the [NanoRTS guide](../nanorts/README.md) describes: the same observations, actions, masks, rewards, options, bots, rendering and gotchas, under the same names in `nanorts.nanorts_classic`. `make` refuses a scenario built by the other edition.

## Differences from NanoRTS

| | NanoRTS-Classic | NanoRTS |
|:--|:--|:--|
| Rules | Java MicroRTS's, never changed | MicroRTS's, free to change |
| Unit type tables | `VERSION_ORIGINAL_FINETUNED` (default), `VERSION_ORIGINAL` | the same two, plus `VERSION_BARRICADE_SIEGE` |
| MicroRTS-Py GridNet interface | yes | no |
| Bots | 15, proven against the Java AIs | the same 15 without that claim, plus two test bots |
| `train` presets | all three | none; `edition=NanoRTS` runs them |
| `play` | `play nanorts-classic` | `play nanorts`, with the Siege's aim key |

Under the two shared tables, both editions play the same game today.

## The Java Guarantee
Classic follows MicroRTS at commit [`72f2fd9`](https://github.com/Farama-Foundation/MicroRTS/tree/72f2fd94039adf3323f4591947e98661a572f927), and its GridNet interface follows MicroRTS-Py at commit [`91ae6f5`](https://github.com/Farama-Foundation/MicroRTS-Py/tree/91ae6f54c92d5f97abb34bcaff3013adc51cb687).

- It replays Java bot games cycle for cycle on all 138 shipped maps: the units and their order, the pending actions, both players' resources and the outcome.
- That holds under both unit type tables, and under `CANCEL_BOTH` and `CANCEL_ALTERNATING`. `CANCEL_RANDOM` cannot be replayed, because Classic's random draw differs from Java's by design.
- The CUDA kernels give the same results as the JAX code.

Some of Java's rules surprise:
- Any owned unit keeps a player alive. Losing every Base does not lose the game.
- Reaching the time limit has no winner, and the sparse reward pays `-1` to both players.
- ATTACK hits whoever stands on the target cell when the action completes, even an ally.
- Attacks ignore walls and line of sight, and damage is fixed. The only randomness in the game is `CANCEL_RANDOM`.

## Playing MicroRTS-Py's Rules
The defaults are the microRTS competition's: `VERSION_ORIGINAL_FINETUNED` and 5000 cycles. MicroRTS-Py plays Java's default table and 2000 cycles, so results published with it transfer only to:
```python
from nanorts.nanorts_classic.model import UnitTypeTableVersion

scenario = nanorts_classic.map_name_to_scenario(
    "basesWorkers16x16", utt=UnitTypeTableVersion.ORIGINAL, max_cycles=2000
)
```
`basesWorkers8x8` and `basesWorkers16x16` are the competition's `basesWorkers8x8A` and `basesWorkers16x16A`, and the second is MicroRTS-Py's training map.

## MicroRTS-Py GridNet
`nanorts.nanorts_classic.adapters.gridnet` reproduces MicroRTS-Py's full-observation GridNet interface: one game with both players stepped together, actions per board cell, 29 one-hot planes, and per-cell masks. It exists for compatibility, not speed; the JaxMARL interface is the fast one. It is a set of pure functions over a prepared layout:
```python
from nanorts.nanorts_classic.adapters import gridnet

game = nanorts_classic.map_name_to_scenario("basesWorkers8x8", utt=UnitTypeTableVersion.ORIGINAL)
layout = gridnet.prepare(game)
env_state, observation = gridnet.reset(jax.random.key(0), game, layout=layout)
# observation.planes: int32[2, H, W, 29], observation.action_mask: int32[2, H, W, 78]
result = gridnet.step(env_state, actions, game, layout=layout)  # actions: int32[2, H, W, 7]
```
- It reproduces MicroRTS-Py only on a `VERSION_ORIGINAL` scenario, and takes no partial observability.
- `result.final_observation` holds the planes of the state that ended the episode, before the automatic reset, where `result.final_valid` is set.
- `gridnet.prepare(game, final_observation=False)` skips that work. MicroRTS-Py's `ppo_gridnet.py` never reads a final observation, so a loop built like it can turn it off.
- `gridnet.prepare(game, final_observation=False, autoreset="next_step")` resets on the step after the ending one, as the JaxMARL option does. MicroRTS-Py resets within the step, so that stays the default.

To seat a bot against a GridNet learner, as MicroRTS-Py's `ai2s` does, use `reset_gridnet_seat`, `step_gridnet_seat` and `GridNetMix` from `nanorts.nanorts_classic.bots`. The learner is player 0.

## Bots
`nanorts.nanorts_classic.bots` holds the 15 bots of the [NanoRTS guide](../nanorts/README.md#bots), with the same `ROSTER`, `SeatEnv` and `GroupMix`. They were proven against the Java AIs on the two release maps under `VERSION_ORIGINAL`, in two grades:

| Grade | Meaning | Bots |
|:--|:--|:--|
| Command-equal | the same commands every cycle | `passiveAI`, the eight rush and defense bots, `coacAI`, `tma`, `mayari` |
| Distribution-equal | Java's distribution of commands every cycle | `randomAI`, `randomBiasedAI`, `obiBotKenobi`, and the random draws inside `coacAI` and `mayari` |

On other maps and under the default table the bots play, but their match with Java was not measured. Neither release map has walls, so the bots' wall-dependent behaviour is unjudged.

## Training
Every `train` preset plays this edition:

| Preset | Map | Opponents | Parallel games |
|:--|:--|:--|--:|
| `p8-8x8` (default) | 8x8 | `randomAI`, `randomBiasedAI`, `workerRushAI`, `lightRushAI` and self-play, in equal shares | 4,100 |
| `microrts-py-bots` | 16x16 | 18 `coacAI` to 2 each of `randomBiasedAI`, `lightRushAI` and `workerRushAI`: MicroRTS-Py's best mix | 528 |
| `microrts-py-selfplay` | 16x16 | self-play | 512 |

```
uv run train --preset microrts-py-bots utt=VERSION_ORIGINAL max_cycles=2000
uv run python -m baselines.ppo evaluate runs/<run>/params.msgpack
```
The presets keep the competition's defaults, and the first line above plays MicroRTS-Py's rules instead.

## Play
```
play nanorts-classic
```
From a clone, run `uv run play nanorts-classic`. The window, keys and options are those of [`play nanorts`](../nanorts/README.md#play), without the Siege's aim key.
