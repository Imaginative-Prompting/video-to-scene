# Stage 8 · app and exporters — planned

Not built yet: `v2s run` stops before it and says so. This is its contract.

**Reads:** `scene.glb`, `mechanism.json`.

**Will write:** a three.js (MIT) viewer that opens on a phone: a guided tour plus a free camera, tap a part for its name
and numbers, an exploded view, the machine running; exports to glTF and Blender.

**How:** a small opening packet per view (about 2 MB), then the full scene; KTX2 textures, meshopt (MIT), Brotli; WebGPU
with a WebGL fallback.

**Gate:** load time and frame time on a phone; no tour camera inside geometry; every part with geometry draws.

**A person:** the phone check.
