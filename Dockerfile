# syntax=docker/dockerfile:1.7

ARG CONDA_BASE=continuumio/miniconda3:24.7.1-0@sha256:f37f8c7db26ae7ec0098df530e96c9cde139026b9faf3914800d1522c47a49b1
ARG CUDA_BASE=nvidia/cuda:12.1.1-devel-ubuntu22.04@sha256:7012e535a47883527d402da998384c30b936140c05e2537158c80b8143ee7425

FROM ${CONDA_BASE} AS conda
# These names are BuildKit additional contexts, not registry image tags.
# hadolint ignore=DL3006
FROM infinigen AS infinigen_context
# hadolint ignore=DL3006
FROM kimodo AS kimodo_context

FROM ${CONDA_BASE} AS source_tools
RUN apt-get -o Acquire::Retries=3 -o Acquire::http::Timeout=30 \
        -o Acquire::https::Timeout=30 update \
    && apt-get -o Acquire::Retries=3 -o Acquire::http::Timeout=30 \
        -o Acquire::https::Timeout=30 install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

FROM source_tools AS kimodo_source
COPY runtime/patches/kimodo-motion-correction-no-ipo.patch /tmp/kimodo.patch
COPY --from=kimodo_context / /source
WORKDIR /source
RUN git apply --check /tmp/kimodo.patch \
    && git apply /tmp/kimodo.patch \
    && git diff --check \
    && git clean -dffX \
    && find . -name .git -prune -exec rm -rf {} + \
    && find . -type d \( -name __pycache__ -o -name .pytest_cache -o -name .ruff_cache \) \
        -prune -exec rm -rf {} + \
    && find . -type f \( -name '*.pyc' -o -name '*.pyo' \) -delete \
    && rm -rf build MotionCorrection/build /tmp/kimodo.patch

FROM source_tools AS infinigen_source
COPY --from=infinigen_context / /source
WORKDIR /source
RUN git submodule status --recursive > /tmp/infinigen-submodules.txt \
    && ! grep -Eq '^[-+U]' /tmp/infinigen-submodules.txt \
    && git submodule foreach --recursive 'git clean -dffX' \
    && git clean -dffX \
    && find . -name .git -prune -exec rm -rf {} + \
    && find . -type d \( -name __pycache__ -o -name .pytest_cache -o -name .ruff_cache \) \
        -prune -exec rm -rf {} + \
    && find . -type f \( -name '*.pyc' -o -name '*.pyo' \) -delete

FROM ${CUDA_BASE} AS runtime_base
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ARG PYTHON_VERSION=3.11.5
ARG PYTHON_ABI=3.11
ARG BLENDER_PYTHON_ABI=3.11
ARG PIP_VERSION=25.1.1
ARG SETUPTOOLS_VERSION=80.9.0
ARG WHEEL_VERSION=0.45.1
ARG CYTHON_VERSION=3.1.2
ARG TORCH_VERSION=2.5.1
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu121
ARG CUDA_VERSION=12.1
ARG WARP_VERSION=1.15.0
ARG BVHIO_VERSION=1.5.4
ARG BLENDER_VERSION=4.2.0
ARG BLENDER_SHA256=4f4fd7646af01f6fee9d420408318381a6e52571268eb7cf9cd5033bd9e7a359
ARG BPY_VERSION=4.2.0
ARG BPY_WHEEL_METADATA_TAG=cp39-cp39-manylinux_2_28_x86_64

ENV DEBIAN_FRONTEND=noninteractive \
    PATH=/opt/perpetua/bin:/opt/conda/bin:/opt/blender:${PATH} \
    PYTHONPATH=/opt/perpetua/lib/python3.11/site-packages \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONNOUSERSITE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PERPETUA_BUILD_MANIFEST=/opt/perpetua-runtime/build-manifest.json \
    PERPETUA_DATA_ROOT=/data \
    PERPETUA_PIPELINE_SOURCE_ROOT=/workspace/perpetua \
    PERPETUA_INFINIGEN_SOURCE_ROOT=/workspace/perpetua/third_party/infinigen \
    PERPETUA_INFINIGEN_NATIVE_ROOT=/opt/perpetua-native/infinigen \
    PERPETUA_RUNTIME_IDENTITY=/run/perpetua/runtime-identity.json \
    PERPETUA_RUNTIME_TEMP_ROOT=/run/perpetua \
    HF_HOME=/data/cache/huggingface \
    HF_HUB_CACHE=/data/cache/huggingface/hub \
    WANDB_DIR=/data/cache/wandb
ENV PERPETUA_EXPECTED_WARP_VERSION=${WARP_VERSION}

# Ubuntu package revisions remain coupled to the digest-pinned CUDA base.
# HTTPS avoids Docker Desktop proxies rewriting percent-encoded package paths.
# hadolint ignore=DL3008
RUN sed -i \
        -e 's|http://archive.ubuntu.com/ubuntu/|https://archive.ubuntu.com/ubuntu/|g' \
        -e 's|http://security.ubuntu.com/ubuntu/|https://security.ubuntu.com/ubuntu/|g' \
        /etc/apt/sources.list \
    && apt-get -o Acquire::Retries=3 -o Acquire::http::Timeout=30 \
        -o Acquire::https::Timeout=30 update \
    && apt-get -o Acquire::Retries=3 -o Acquire::http::Timeout=30 \
        -o Acquire::https::Timeout=30 install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        cmake \
        curl \
        ffmpeg \
        git \
        gosu \
        libegl1 \
        libgl1 \
        libglib2.0-0 \
        libglew-dev \
        libgles2-mesa-dev \
        libglfw3-dev \
        libglm-dev \
        libsm6 \
        libx11-6 \
        libxext6 \
        libxfixes3 \
        libxi6 \
        libxkbcommon-x11-0 \
        libxrender1 \
        libxxf86vm1 \
        ninja-build \
        passwd \
        xz-utils \
        zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

COPY --from=conda /opt/conda /opt/conda
COPY runtime/python-requirements.lock /opt/perpetua-runtime/python-requirements.lock
COPY scripts/partition_hashed_requirements.py /opt/perpetua-runtime/scripts/partition_hashed_requirements.py

RUN conda create --yes --prefix /opt/perpetua "python=${PYTHON_VERSION}" pip \
    && conda clean --all --yes \
    && /opt/perpetua/bin/python -m pip install --upgrade \
        "pip==${PIP_VERSION}" \
        "setuptools==${SETUPTOOLS_VERSION}" \
        "wheel==${WHEEL_VERSION}" \
        "Cython==${CYTHON_VERSION}" \
    && /opt/perpetua/bin/python -I \
        /opt/perpetua-runtime/scripts/partition_hashed_requirements.py \
        /opt/perpetua-runtime/python-requirements.lock \
        /opt/perpetua-runtime/python-requirements.d

# Install disjoint slices of the one canonical hash lock. --no-deps makes each
# invocation install only its declared slice; the final dependency check still
# validates the complete environment after every slice is present.
RUN /opt/perpetua/bin/python -m pip install \
        --no-cache-dir \
        --no-deps \
        --require-hashes \
        --extra-index-url "${TORCH_INDEX_URL}" \
        --requirement /opt/perpetua-runtime/python-requirements.d/python-requirements-a-m.lock

RUN /opt/perpetua/bin/python -m pip install \
        --no-cache-dir \
        --no-deps \
        --require-hashes \
        --extra-index-url "${TORCH_INDEX_URL}" \
        --requirement /opt/perpetua-runtime/python-requirements.d/python-requirements-nvidia.lock

RUN /opt/perpetua/bin/python -m pip install \
        --no-cache-dir \
        --no-deps \
        --require-hashes \
        --extra-index-url "${TORCH_INDEX_URL}" \
        --requirement /opt/perpetua-runtime/python-requirements.d/python-requirements-n-s.lock

RUN /opt/perpetua/bin/python -m pip install \
        --no-cache-dir \
        --no-deps \
        --require-hashes \
        --extra-index-url "${TORCH_INDEX_URL}" \
        --requirement /opt/perpetua-runtime/python-requirements.d/python-requirements-torch.lock

RUN /opt/perpetua/bin/python -m pip install \
        --no-cache-dir \
        --no-deps \
        --require-hashes \
        --extra-index-url "${TORCH_INDEX_URL}" \
        --requirement /opt/perpetua-runtime/python-requirements.d/python-requirements-t-z.lock \
    && test "$(/opt/perpetua/bin/python -c 'import platform; print(platform.python_version())')" = "${PYTHON_VERSION}" \
    && test "$(/opt/perpetua/bin/python -c 'import torch; print(torch.__version__.split("+")[0])')" = "${TORCH_VERSION}" \
    && test "$(/opt/perpetua/bin/python -c 'import torch; print(torch.version.cuda)')" = "${CUDA_VERSION}" \
    && test "$(/opt/perpetua/bin/python -c 'import warp; print(warp.__version__)')" = "${WARP_VERSION}" \
    && test "$(/opt/perpetua/bin/python -c 'import importlib.metadata; print(importlib.metadata.version("bvhio"))')" = "${BVHIO_VERSION}"

RUN curl --fail --location --retry 3 \
        "https://download.blender.org/release/Blender4.2/blender-${BLENDER_VERSION}-linux-x64.tar.xz" \
        --output /tmp/blender.tar.xz \
    && echo "${BLENDER_SHA256}  /tmp/blender.tar.xz" | sha256sum --check --strict \
    && mkdir -p /opt/blender \
    && tar --extract --xz --file /tmp/blender.tar.xz --strip-components=1 --directory /opt/blender \
    && rm /tmp/blender.tar.xz \
    && /opt/blender/blender --version

FROM runtime_base AS kimodo_wheels
COPY --from=kimodo_source /source /build/kimodo
WORKDIR /build/kimodo
RUN mkdir -p /out/wheels \
    && PATH=/opt/perpetua/bin:${PATH} /opt/perpetua/bin/python -m pip wheel \
        --no-deps --no-build-isolation --wheel-dir /out/wheels ./MotionCorrection \
    && SKIP_MOTION_CORRECTION_IN_SETUP=1 PATH=/opt/perpetua/bin:${PATH} \
        /opt/perpetua/bin/python -m pip wheel \
        --no-deps --no-build-isolation --wheel-dir /out/wheels . \
    && cp kimodo/scripts/docker-entrypoint.sh /out/docker-entrypoint \
    && chmod 0755 /out/docker-entrypoint \
    && test "$(find /out/wheels -maxdepth 1 -type f -name '*.whl' | wc -l)" -eq 2

FROM runtime_base AS infinigen_native
COPY --from=infinigen_source /source /build/infinigen
WORKDIR /build/infinigen
RUN mkdir -p /tmp/infinigen-wheel /tmp/infinigen-unpacked \
    && INFINIGEN_MINIMAL_INSTALL=False INFINIGEN_INSTALL_TERRAIN=True \
        /opt/perpetua/bin/python -m pip wheel \
        --no-deps --no-build-isolation --wheel-dir /tmp/infinigen-wheel . \
    && INFINIGEN_WHEEL="$(find /tmp/infinigen-wheel -maxdepth 1 -type f -name '*.whl' -print -quit)" \
    && test -n "${INFINIGEN_WHEEL}" \
    && /opt/perpetua/bin/python -m wheel unpack \
        --dest /tmp/infinigen-unpacked "${INFINIGEN_WHEEL}" \
    && mkdir -p \
        /opt/perpetua-native/infinigen/infinigen \
        /opt/perpetua-native/infinigen/infinigen2 \
        /opt/perpetua-native/infinigen/infinigen_examples \
    && INFINIGEN_UNPACKED="$(find /tmp/infinigen-unpacked -mindepth 1 -maxdepth 1 -type d -print -quit)" \
    && test -n "${INFINIGEN_UNPACKED}" \
    && cd "${INFINIGEN_UNPACKED}" \
    && find infinigen infinigen2 infinigen_examples -type f \
        \( -name '*.so' -o -name '*.o' \) \
        -exec cp --parents --target-directory=/opt/perpetua-native/infinigen {} + \
    && cd /build/infinigen/src \
    && find infinigen infinigen2 infinigen_examples -type f \
        \( -name '*.so' -o -name '*.o' \) \
        -exec cp --parents --target-directory=/opt/perpetua-native/infinigen {} + \
    && test "$(find /opt/perpetua-native/infinigen -type f -name '*.so' | wc -l)" -gt 0 \
    && ! find /opt/perpetua-native/infinigen -type f -name '*.py' -print -quit | grep -q .

FROM runtime_base AS runtime
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ARG PYTHON_VERSION=3.11.5
ARG PYTHON_ABI=3.11
ARG BLENDER_PYTHON_ABI=3.11
ARG TORCH_VERSION=2.5.1
ARG CUDA_VERSION=12.1
ARG WARP_VERSION=1.15.0
ARG BLENDER_VERSION=4.2.0
ARG BPY_VERSION=4.2.0
ARG BPY_WHEEL_METADATA_TAG=cp39-cp39-manylinux_2_28_x86_64
ARG ANTLANDSCAPE_VERSION=0.2.0
ARG ANTLANDSCAPE_SHA256=230571bc14c50952f3af99b70fdb365cf0cee503382975dc38149407a5a4c8c0
ARG ANTLANDSCAPE_URL=https://extensions.blender.org/download/sha256:230571bc14c50952f3af99b70fdb365cf0cee503382975dc38149407a5a4c8c0/add-on-antlandscape-v0.2.0.zip
ARG EXTRA_MESH_OBJECTS_VERSION=0.4.1
ARG EXTRA_MESH_OBJECTS_SHA256=c85ce4bb2820d5af26b4dad66bf1a0fdeb4bfeffc668c5e4f098f1e416ed434b
ARG EXTRA_MESH_OBJECTS_URL=https://extensions.blender.org/download/sha256:c85ce4bb2820d5af26b4dad66bf1a0fdeb4bfeffc668c5e4f098f1e416ed434b/add-on-extra-mesh-objects-v0.4.1.zip
ARG REAL_SNOW_VERSION=1.3.2
ARG REAL_SNOW_SHA256=2f66ed2d81bfb043fb1eab0274a99ec3bbc271c51c98484ee52fbea0d37d8432
ARG REAL_SNOW_URL=https://extensions.blender.org/download/sha256:2f66ed2d81bfb043fb1eab0274a99ec3bbc271c51c98484ee52fbea0d37d8432/add-on-real-snow-v1.3.2.zip
ARG TARGETPLATFORM
ARG PERPETUA_RUNTIME_SPEC_SHA256
ARG PERPETUA_RUNTIME_SUPPORT_SHA256
ARG PERPETUA_PYTHON_LOCK_SHA256
ARG PERPETUA_INFINIGEN_NATIVE_SHA256
ARG PERPETUA_KIMODO_INPUT_SHA256

LABEL org.opencontainers.image.source="https://github.com/J999UCL/perpetua" \
      org.perpetua.runtime-spec.sha256="${PERPETUA_RUNTIME_SPEC_SHA256}"

ENV BLENDER_USER_EXTENSIONS=/opt/perpetua-blender-extensions

RUN curl --fail --location --retry 3 "${ANTLANDSCAPE_URL}" \
        --output /tmp/antlandscape.zip \
    && echo "${ANTLANDSCAPE_SHA256}  /tmp/antlandscape.zip" | sha256sum --check --strict \
    && curl --fail --location --retry 3 "${EXTRA_MESH_OBJECTS_URL}" \
        --output /tmp/extra-mesh-objects.zip \
    && echo "${EXTRA_MESH_OBJECTS_SHA256}  /tmp/extra-mesh-objects.zip" | sha256sum --check --strict \
    && curl --fail --location --retry 3 "${REAL_SNOW_URL}" \
        --output /tmp/real-snow.zip \
    && echo "${REAL_SNOW_SHA256}  /tmp/real-snow.zip" | sha256sum --check --strict \
    && /opt/blender/blender --background --offline-mode --command extension install-file \
        --repo blender_org --no-prefs /tmp/antlandscape.zip \
    && /opt/blender/blender --background --offline-mode --command extension install-file \
        --repo blender_org --no-prefs /tmp/extra-mesh-objects.zip \
    && /opt/blender/blender --background --offline-mode --command extension install-file \
        --repo blender_org --no-prefs /tmp/real-snow.zip \
    && ANTLANDSCAPE_VERSION="${ANTLANDSCAPE_VERSION}" \
        EXTRA_MESH_OBJECTS_VERSION="${EXTRA_MESH_OBJECTS_VERSION}" \
        REAL_SNOW_VERSION="${REAL_SNOW_VERSION}" \
        /opt/perpetua/bin/python -c "import os, pathlib, tomllib; root = pathlib.Path(os.environ['BLENDER_USER_EXTENSIONS']) / 'blender_org'; expected = {'antlandscape': os.environ['ANTLANDSCAPE_VERSION'], 'extra_mesh_objects': os.environ['EXTRA_MESH_OBJECTS_VERSION'], 'real_snow': os.environ['REAL_SNOW_VERSION']}; actual = {name: tomllib.load((root / name / 'blender_manifest.toml').open('rb'))['version'] for name in expected}; assert actual == expected, (actual, expected)" \
    && install -d -m 1777 "${PERPETUA_RUNTIME_TEMP_ROOT}/blender-extension-cache" \
    && ln -s "${PERPETUA_RUNTIME_TEMP_ROOT}/blender-extension-cache" \
        "${BLENDER_USER_EXTENSIONS}/.cache" \
    && rm /tmp/antlandscape.zip /tmp/extra-mesh-objects.zip /tmp/real-snow.zip

COPY --from=kimodo_wheels /out/wheels /tmp/kimodo-wheels
COPY --from=kimodo_wheels /out/docker-entrypoint /usr/local/bin/docker-entrypoint
RUN /opt/perpetua/bin/python -m pip install \
        --no-index --no-deps /tmp/kimodo-wheels/*.whl \
    && rm -rf /tmp/kimodo-wheels \
    && chmod 0755 /usr/local/bin/docker-entrypoint

COPY --from=infinigen_native /opt/perpetua-native/infinigen /opt/perpetua-native/infinigen
COPY src/perpetua_runtime_support /opt/perpetua/lib/python3.11/site-packages/perpetua_runtime_support
COPY scripts/blender_runtime_smoke.py \
     scripts/blender_dependency_smoke.py \
     scripts/check_runtime_dependencies.py \
     scripts/container-dev-entrypoint.sh \
     scripts/docker-dev-entrypoint.sh \
     scripts/singularity-dev-entrypoint.sh \
     scripts/write_build_manifest.py \
     /opt/perpetua-runtime/scripts/

RUN chmod 0755 /opt/perpetua-runtime/scripts/*.sh \
    && for digest in \
        "${PERPETUA_RUNTIME_SPEC_SHA256}" \
        "${PERPETUA_RUNTIME_SUPPORT_SHA256}" \
        "${PERPETUA_PYTHON_LOCK_SHA256}" \
        "${PERPETUA_INFINIGEN_NATIVE_SHA256}" \
        "${PERPETUA_KIMODO_INPUT_SHA256}"; do \
            [[ "${digest}" =~ ^[0-9a-f]{64}$ ]]; \
        done \
    && BLENDER_PYTHON_VERSION="$(/opt/blender/blender --background --python-expr 'import platform; print("PERPETUA_BLENDER_PYTHON=" + platform.python_version())' 2>&1 | sed -n 's/^PERPETUA_BLENDER_PYTHON=//p')" \
    && test -n "${BLENDER_PYTHON_VERSION}" \
    && test "${BLENDER_PYTHON_VERSION%.*}" = "${BLENDER_PYTHON_ABI}" \
    && /opt/perpetua/bin/python -I /opt/perpetua-runtime/scripts/write_build_manifest.py \
        --output "${PERPETUA_BUILD_MANIFEST}" \
        --runtime-spec-sha256 "${PERPETUA_RUNTIME_SPEC_SHA256}" \
        --runtime-support-sha256 "${PERPETUA_RUNTIME_SUPPORT_SHA256}" \
        --python-lock-sha256 "${PERPETUA_PYTHON_LOCK_SHA256}" \
        --infinigen-native-sha256 "${PERPETUA_INFINIGEN_NATIVE_SHA256}" \
        --kimodo-input-sha256 "${PERPETUA_KIMODO_INPUT_SHA256}" \
        --python-version "${PYTHON_VERSION}" \
        --blender-version "${BLENDER_VERSION}" \
        --blender-python-version "${BLENDER_PYTHON_VERSION}" \
        --cuda-version "${CUDA_VERSION}" \
        --torch-version "${TORCH_VERSION}" \
        --warp-version "${WARP_VERSION}" \
    && /opt/perpetua/bin/python -I /opt/perpetua-runtime/scripts/check_runtime_dependencies.py \
        --bpy-version "${BPY_VERSION}" \
        --python-abi "${PYTHON_ABI}" \
        --target-platform "${TARGETPLATFORM}" \
        --known-bpy-wheel-tag "${BPY_WHEEL_METADATA_TAG}"

RUN /opt/blender/blender --background --python-use-system-env \
        --python /opt/perpetua-runtime/scripts/blender_dependency_smoke.py

RUN mkdir -p \
        /data/inputs \
        /data/assets \
        /data/cache \
        /data/work \
        /data/runs \
        /workspace/perpetua \
    && install -d -m 1777 "${PERPETUA_RUNTIME_TEMP_ROOT}" \
    && /opt/perpetua/bin/python -I -c "import kimodo, perpetua_runtime_support" \
    && /opt/perpetua/bin/python -I -c "from motion_correction import _motion_correction" \
    && /opt/perpetua/bin/python -I -c "import importlib.util; assert importlib.util.find_spec('perpetua') is None; assert importlib.util.find_spec('infinigen') is None" \
    && /opt/perpetua/bin/python -I -c "import os, warp; assert warp.__version__ == os.environ['PERPETUA_EXPECTED_WARP_VERSION']"

RUN /opt/blender/blender --background --python-use-system-env --offline-mode \
    --python-expr "import bpy, os, warp; expected = {'bl_ext.blender_org.antlandscape', 'bl_ext.blender_org.extra_mesh_objects', 'bl_ext.blender_org.real_snow'}; results = {module: bpy.ops.preferences.addon_enable(module=module) for module in expected}; assert all(result == {'FINISHED'} for result in results.values()), results; enabled = set(bpy.context.preferences.addons.keys()); assert expected <= enabled, (expected, enabled); assert warp.__version__ == os.environ['PERPETUA_EXPECTED_WARP_VERSION']" \
    && rm -f "${PERPETUA_RUNTIME_TEMP_ROOT}/blender-extension-cache/compat.dat"

VOLUME ["/data"]
WORKDIR /data
ENTRYPOINT ["/opt/perpetua-runtime/scripts/docker-dev-entrypoint.sh"]
CMD ["/bin/bash"]
