# v2s-sim

Zero-dependency deterministic Extended Position-Based Dynamics (XPBD) physics engine for `video-to-scene` stage 6 and the interactive viewer.

Runs the exact same plain ES module source files in Node (fitting, tests, headless capture) and in the browser (three.js viewer), with no build step and bit-identical output on repeat.

## Method

- **Integrator:** Substepped XPBD (Macklin, Müller & Chentanez 2016; Macklin et al. 2019 *Small Steps*; Müller et al. 2020 rigid bodies).
- **Fixed step:** Every `world.step()` advances by `dt`, subdivided into `substeps` substeps of duration `h = dt / substeps`.
- **Strands:** Serial chains of $N$ links ($N + 1$ joints) solved simultaneously via a coupled tridiagonal linear system (Thomas algorithm) with active-set release for **pull-only** links (links fold freely under compression and never stretch past their pitch). Each link of mass $m$ distributes $m/2$ to each endpoint joint.
- **Contacts:**
  - Strand links as capsules (`linkRadius`) vs static colliders
  - Strand vs strand capsules via a deterministic spatial-hash broadphase
  - Rigid bodies (sphere, capsule, box, rounded-rim disc) vs strand capsules (exact momentum conservation)
  - Rigid bodies vs static colliders (plane, capsule, open/capped cylinder or frustum shell, torus/ring)
  - Material-pair Coulomb friction and restitution with a velocity bounce threshold
- **Constraints:** Distance (bilateral / pull-only), compliant distance springs (stiffness $k$ and damping $c$), particle-to-world and particle-to-body attachments, and rigid-body revolute & prismatic joints with optional limits and velocity drives.

## Quick start

```js
import { loadScene, recordSimulation } from "./src/index.js";

const world = loadScene(mechanismJson, { discChainFriction: 0.18 });
const rec = recordSimulation(world, { duration: 2.0, fps: 120 });
```

Run the test suite from the repo root:

```sh
node --test "sim/test/*.test.js"
# or:
npm --prefix sim test
```

A full 28-chain disc golf practice basket example (14 outer + 14 inner strands, 448 links, pole/collar/hub/band/tray/rim/floor colliders, 173 g 21.1 cm putter, and named fit parameters) is in `sim/examples/basket-demo.json`.

## `mechanism.json` version 2 format

World coordinates are right-handed metres (pipeline default: `+Z` up, `gravity: [0, 0, -9.81]`). Quaternions are `[w, x, y, z]`.

```json
{
  "version": 2,
  "frame": "world: metres, +Z up",
  "gravity": [0, 0, -9.81],
  "step": 0.008333333333333333,
  "substeps": 8,
  "iterations": 2,
  "materials": {
    "chain": { "friction": 0.3, "restitution": 0.0 },
    "disc":  { "friction": 0.2, "restitution": 0.1 },
    "steel": { "friction": 0.25, "restitution": 0.15 }
  },
  "materialPairs": [
    { "a": "disc", "b": "chain", "friction": 0.15, "restitution": 0.0 }
  ],
  "colliders": [
    { "id": "floor", "kind": "plane", "normal": [0, 0, 1], "offset": 0, "material": "steel" },
    { "id": "pole",  "kind": "cylinder", "a": [0, 0, 0], "b": [0, 0, 1.44], "radius": 0.024, "caps": "top", "side": "outside", "material": "steel" },
    { "id": "band",  "kind": "cylinder", "a": [0, 0, 1.335], "b": [0, 0, 1.44], "radius": 0.302, "caps": "none", "side": "both", "wallThickness": 0.003, "material": "steel" },
    { "id": "rim",   "kind": "torus", "center": [0, 0, 0.822], "axis": [0, 0, 1], "majorRadius": 0.3445, "minorRadius": 0.0045, "material": "steel" }
  ],
  "bodies": [
    {
      "id": "disc",
      "shape": { "kind": "disc", "radius": 0.1055, "height": 0.02, "rimRadius": 0.01 },
      "mass": 0.173,
      "pos": [-2.0, 0, 1.15],
      "quat": [1, 0, 0, 0],
      "vel": [7.5, 0, 0.6],
      "omega": [0, 0, -45],
      "linearDamping": 0.0,
      "angularDamping": 0.0,
      "material": "disc"
    }
  ],
  "strands": [
    {
      "id": "outer_0",
      "links": 15,
      "pitch": 0.042,
      "linkMass": 0.017,
      "linkRadius": 0.01,
      "spacing": 0.014,
      "start": [0.27, 0, 1.34],
      "end": [0.065, 0, 0.672],
      "mode": "pull",
      "airDamping": 0.3,
      "skipEndLinks": 1,
      "material": "chain"
    }
  ],
  "springs": [],
  "attachments": [],
  "joints": [],
  "parameters": {
    "chainAirDamping": {
      "value": 0.3,
      "min": 0.0,
      "max": 5.0,
      "targets": ["strands.*.airDamping"],
      "description": "Linear air drag on chain joints (1/s)"
    },
    "discChainFriction": {
      "value": 0.15,
      "min": 0.0,
      "max": 1.0,
      "targets": ["materialPairs[disc:chain].friction"],
      "description": "Coulomb friction between disc and chain links"
    },
    "discChainRestitution": {
      "value": 0.0,
      "min": 0.0,
      "max": 1.0,
      "targets": ["materialPairs[disc:chain].restitution"],
      "description": "Restitution between disc and chain links"
    }
  }
}
```

### Section Reference

| Field | Required | Description |
|---|---|---|
| `version` | yes | Must be `2`. |
| `gravity` | no | `[gx, gy, gz]` in m/s². Default `[0, 0, -9.81]`. |
| `step` | no | Fixed step duration `dt` in seconds. Default `1/120`. |
| `substeps` | no | Substeps per fixed step (`h = dt / substeps`). Default `8`. |
| `iterations` | no | Position-projection rounds per substep. Default `2`. |
| `materials` | no | Map of name → `{ friction, restitution }`. Pair defaults use geometric mean for friction and arithmetic mean for restitution. |
| `materialPairs` | no | Explicit `{ a, b, friction, restitution }` overrides. |
| `particles` | no | Standalone particles: `{ id, pos, vel?, mass?, radius?, damping?, material? }`. `mass: 0` pins the particle. |
| `bodies` | no | Rigid bodies: `{ id, shape, mass, inertia?, pos?, quat?, vel?, omega?, linearDamping?, angularDamping?, material? }`. `shape.kind` is `"sphere"` (`radius`), `"capsule"` (`radius`, `halfLength` or `length`), `"box"` (`halfExtents` or `size`), or `"disc"` (`radius`, `height`, optional `rimRadius`). Omitted `inertia` is computed analytically from `shape` and `mass`. |
| `strands` | no | Chains/ropes: `{ id, links, pitch, linkMass, linkRadius?, spacing?, start, end?, mode?, compliance?, airDamping?, skipEndLinks?, selfCollision?, material?, positions? }`. `start`/`end` may be `[x, y, z]` (world-pinned), `{ kind: "world", point }`, `{ kind: "body", body, localPoint }`, `{ kind: "free", point? }`, or `null` (free end). `mode` is `"pull"` (default) or `"bilateral"`. |
| `springs` | no | Compliant distance constraints: `{ id?, a, b, restLength, stiffness, damping?, mode? }`. Endpoints `a`, `b` are `{ kind: "world", point }`, `{ kind: "particle", particle }`, or `{ kind: "body", body, localPoint? }`. |
| `attachments` | no | Particle attachments: `{ id?, particle, target, compliance? }`. |
| `joints` | no | Rigid-body joints: `{ id?, kind: "revolute" \| "prismatic", bodyA?, bodyB, anchorA?, anchorB?, axisA?, axisB?, limits?, drive?, kinematic?, compliance? }`. `bodyA: null` attaches to the world. `drive` supports `{ speed, maxTorque? }` (or `{ rpm }`) for revolute and `{ speed, maxForce? }` for prismatic. Set `kinematic: true` for track-driven joints. |
| `tracks` | no | Deterministic keyframed tracks for playback of kinematic joints and/or exploded-view body poses: `{ id, interpolation?: "linear" \| "smoothstep", duration?, keyframes: [{ t, joints?: { [id]: number }, bodies?: { [id]: { pos?, quat? } } }] }`. |
| `activeTrack` | no | Optional track `id` to start playing automatically on `loadScene`. |
| `colliders` | no | Mesh-free static colliders: `plane` (`normal`, `offset` or `point`), `capsule` (`a`, `b`, `radius`), `cylinder` (`a`/`b` or `center`/`axis`/`height`, `radius` or `radiusBottom`/`radiusTop`, `caps`: `"none" \| "bottom" \| "top" \| "both"`, `side`: `"outside" \| "inside" \| "both"`, optional `wallThickness`), `torus` (`center`, `axis`, `majorRadius`, `minorRadius`). |
| `parameters` | no | Named fit parameters: `{ value, min?, max?, targets: string[], description? }`. Targets support dot paths, wildcards (`strands.*.airDamping`), id selectors (`bodies[disc].linearDamping`), and material pairs (`materialPairs[disc:chain].friction`). |

## API

- `validateScene(json)` → `{ ok, errors }`
- `applyParameters(json, overrides)` → cloned JSON with parameters applied
- `loadScene(json, overrides?)` → `World`
- `world.step(nSteps?)` → advances deterministically by `nSteps * dt`
- `world.setJointValue(jointId, value)` / `world.playTrack(trackId, { reverse?, speed?, loop? })` / `world.applyTrackAt(trackId, t, opts?)` → kinematic joint & track playback
- `evaluateTrack(track, t, opts?)` / `reverseTrack(track, newId?)` / `trackDuration(track)` → pure track evaluation
- `world.totalEnergy()` → `{ kinetic, potential, spring, total }`
- `world.totalLinearMomentum()` → `[px, py, pz]`
- `recordSimulation(world, { duration, fps, includeVelocities? })` → `Recording`
- `recordingsBitEqual(recA, recB)` → exact IEEE-754 bit comparison
