# Testing

The repository has two test profiles:

- `cpu` runs only `tests/cpu`.
- `cpu-gpu` runs `tests/cpu` first, then requires the pinned Blender `bpy`,
  PyTorch CUDA, and Warp CUDA runtimes before running `tests/native` and
  `tests/gpu` as separate pytest subprocesses.

The runner does not fall back when native or GPU dependencies are unavailable.
A failed CPU tier or runtime preflight prevents the native and GPU tiers from
starting.

## Local setup

Initialise the submodule, then use Python 3.11 and install the development dependencies with `uv`:

```bash
git submodule update --init --recursive
uv python install 3.11
uv sync --locked --extra dev
```

Run the portable test profile locally:

```bash
uv run python tools/test.py cpu
```

Run the full profile only in a prepared CUDA runtime that also provides
Blender `bpy`, CUDA-enabled PyTorch, and CUDA-enabled Warp:

```bash
python tools/test.py cpu-gpu
```

Each tier streams its pytest output directly and the runner prints a concise
pass/fail/not-run summary at the end.

## Inside the runtime image

Use `/opt/perpetua/bin/python tools/test.py cpu` for the CPU profile, or
`/opt/perpetua/bin/python tools/test.py cpu-gpu` for the full profile on a CUDA
machine.
