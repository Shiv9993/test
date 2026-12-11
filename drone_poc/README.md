# Hybrid connectome + learned drone brain (rough PoC)

The goal is to choose the **compute board and sensors** quickly, not to fly well. Everything here is deliberately rough.

## What is in here

| File | What it does |
|---|---|
| `build_connectome.py` | Pulls the looming/escape sub-circuit out of the **real Janelia maleCNS v0.9 connectome** (public bucket `gs://flyem-male-cns/v0.9/connectome-data/flat-connectome/`). |
| `connectome_looming.npz` | The extracted circuit: 866 neurons and 9,556 edges (≥5 synapses), with neurotransmitter signs. |
| `hybrid_drone.py` | Simulator, privileged expert, hybrid model, and the behaviour-cloning + DAgger trainer. Covers several model widths and a sensor ablation. |
| `make_kaggle.py` | Builds a self-contained Kaggle script with the connectome embedded. |
| `profile_boards.py` | Exports each variant to ONNX (fp32 + int8) and reports params, MACs and latency, plus per-board estimates. |
| `RESULTS.md` | Numbers from the actual runs. |

## The connectome part (real wiring)

The neuron types come from maleCNS v0.9:

- **Visual projection neurons:** LPLC2, LC4, LPLC1, LC6, LC16, LPLC4 (both sides, 848 cells).
- **Descending neurons:** Giant Fiber (DNp01), DNp02/03/04/05/06/11/35 and DNa02 (one per side).

The extracted graph contains the known escape wiring: LC4→GF has 6,362 synapses and LPLC2→GF has 4,836.

**Fixed:** which neuron connects to which, the synapse counts (normalised per target neuron), and the signs. Every neuron in this subset is predicted cholinergic, so all edges are excitatory.

**Learned:**
- The map from retinotopic looming features to each visual projection neuron, restricted to its own side's hemifield.
- A gain and threshold per cell type.
- A global divisive inhibition. This stands in for the inhibitory interneurons (for example LPi) that were left out of the subgraph.
- A small readout from the 18 descending neurons to an escape velocity command.

**What this is not:** a biophysically faithful fly. The connectome gives the wiring but not the weights or the dynamics.

## The learned part

1. A small CNN encodes the camera (current frame plus the frame difference).
2. An MLP encodes the ToF (current frame plus its difference).
3. Both are joined with the goal vector, the previous action and the 18 descending-neuron activities.
4. A GRU combines them.
5. Its heads produce:
   - `goal_cmd` (vx, vy, yaw rate)
   - a **gate** that mixes the connectome escape command with `goal_cmd`. The Giant Fiber activity biases the gate directly.
   - **situation:** obstacle ahead/left/right, object approaching, goal in view, goal near
   - **intent:** cruise, detour left, detour right, escape/dodge, arrive
   - the nearest obstacle's bearing and distance
   - the **next ToF frame** (a tiny world model)

"Reasoning" here means these decoded heads, rendered as one line per step, for example:
`sees: obstacle ahead, object approaching | nearest obstacle 0.8 m left | escape-gate 0.71 | intent: escape / dodge | cmd ...`.
It does not use language.

## Simulator

- **Room:** 12×12 m with pillars of varying height. "Thrown" objects fly at the drone every 3–6 s, which exercises the looming reflex.
- **Altitude:** fixed at 1 m; the flight controller holds height.
- **Control:** 15 Hz.
- **Actions:** body vx, vy and yaw rate, i.e. MAVLink velocity setpoints.
- **ToF:** 8×8 zones, about 64° field of view, 3.5 m maximum range, 3% noise. This matches the VL53L7CX.
- **Camera:** 32×32 mono at 140°×90°, i.e. a wide global-shutter sensor downsampled.
- **Goal:** relative position from odometry.

## Run

```bash
python build_connectome.py <dir with the 3 feather files>      # optional, npz is committed
python hybrid_drone.py --smoke                                  # 10 s CPU check
python hybrid_drone.py --out out --budget_min 40                # full sweep (GPU recommended)
python profile_boards.py out                                    # ONNX + latency + board table
python make_kaggle.py <kaggle-username>                         # self-contained Kaggle script in kaggle/
```
