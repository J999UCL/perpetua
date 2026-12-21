# Installation

The runtime image holds the dependencies: Python, CUDA, PyTorch, Blender, Kimodo
and Infinigen's compiled extensions. The code in this checkout is mounted when a
run starts, so Python changes do not need a new image.

Rebuild the image when dependencies, the `Dockerfile`, runtime support code,
Kimodo or Infinigen's native code change.

## 1. Build the runtime image

You need Docker with Buildx on Linux x86-64. Clone Kimodo at the commit pinned in
`runtime/runtime-lock.toml`:

```bash
git submodule update --init --recursive
git clone https://github.com/nv-tlabs/kimodo.git third_party/kimodo
git -C third_party/kimodo checkout 1aece8c124d73d255ceff5086d983b844c9f4e94
```

Then build it and push it to a registry you control:

```bash
python3 scripts/build_runtime_image.py \
  --tag ghcr.io/your-org/perpetua-runtime:v1 \
  --push
```

The command prints the image digest. If you share the image, you must meet the
licence terms of everything in it. See [THIRD_PARTY.md](../THIRD_PARTY.md).

## 2. Record the image

Edit `[runtime_image]` in `runtime/deployment-lock.toml`. Set `status` to
`"locked"`, set `repository` to your image, and add:

| Field | Value |
| --- | --- |
| `manifest_digest` | Digest printed by the build, `sha256:...` |
| `docker_config_digest` | `config.digest` in the output of `docker buildx imagetools inspect --raw IMAGE@DIGEST` |
| `compressed_bytes` | Sum of the layer sizes in the same output |
| `docker_image_bytes` | `docker image inspect --format '{{.Size}}' IMAGE` after pulling it |
| `build_manifest_sha256` | Output of the command below |

```bash
docker run --rm --entrypoint /opt/perpetua/bin/python IMAGE -c '
import hashlib, json
document = json.load(open("/opt/perpetua-runtime/build-manifest.json"))
print(hashlib.sha256(json.dumps(document, sort_keys=True, separators=(",", ":")).encode()).hexdigest())'
```

If `--raw` returns an image index, repeat it with the digest of the
`linux/amd64` entry.

## 3. Install on a GPU machine

The machine needs Linux x86-64, an NVIDIA driver, Singularity, Git and Python
3.11 or newer.

Put the licensed files in place first, as described in [assets.md](assets.md).
Save your Hugging Face token in a file that only you can read:

```bash
chmod 600 /secure/huggingface-token
```

If your image is private, also export `SINGULARITY_DOCKER_USERNAME` and
`SINGULARITY_DOCKER_PASSWORD`. Then run:

```bash
./scripts/install-container.sh \
  --root /data/perpetua-install \
  --hf-token-file /secure/huggingface-token \
  --gpu 0
```

The installer checks your assets, pulls the image and downloads the models. A
failed install leaves the previous one active.

```text
/data/perpetua-install/
├── perpetua-runtime/    # installed images
└── perpetua-data/       # assets, models, caches and run outputs
```

[Run a scene](../README.md#run-a-scene) once it finishes.

## Docker development

`compose.dev.yaml` opens a shell in a locally loaded image with this checkout
mounted read-only. It needs `PERPETUA_IMAGE_REF`, `PERPETUA_IMAGE_DIGEST`,
`PERPETUA_DATA_ROOT`, `HOST_UID` and `HOST_GID` to be set.
