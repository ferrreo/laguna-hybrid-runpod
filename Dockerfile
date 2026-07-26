FROM vllm/vllm-openai:v0.25.1

ARG FLASHINFER_VERSION=0.6.13

ENV TORCH_CUDA_ARCH_LIST=12.0a \
    CUTE_DSL_ARCH=sm_120a \
    MAX_JOBS=4 \
    HF_HOME=/runpod-volume/hf \
    MODEL_DIR=/runpod-volume/laguna-s-2.1-hybrid-2.75bpw \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    VLLM_NO_USAGE_STATS=1 \
    LAGUNA_HYBRID_TIER=TR2 \
    LAGUNA_HYBRID_TRELLIS_CHUNK=128 \
    PYTHONPATH=/:/vllm-workspace:/usr/local/lib/python3.12/dist-packages

USER root

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential ninja-build python3-dev \
    && rm -rf /var/lib/apt/lists/* \
    && for header in \
       /usr/local/lib/python3.12/dist-packages/nvidia/cu13/include/cusparse*.h \
       /usr/local/lib/python3.12/dist-packages/nvidia/cu13/include/cusolver*.h; \
       do ln -sf "$header" "/usr/local/cuda/include/$(basename "$header")"; done

ADD --checksum=sha256:87cf1ed1abad0fd2eb84744418e6a2ea3ec09a874552c1a3e0f226eac03cb8f9 \
    https://huggingface.co/0xSero/Laguna-S-2.1-Hybrid-2.75bpw/resolve/main/runtime/vendor/exllamav3-c5d9c657966ffeeaa9353f0cc899f18629da4a13.tar.gz \
    /tmp/exllamav3.tar.gz

RUN python3 -m pip install --no-cache-dir --no-deps --no-build-isolation /tmp/exllamav3.tar.gz \
    && python3 -m pip install --no-cache-dir --force-reinstall --no-deps \
       "flashinfer-python==${FLASHINFER_VERSION}" \
    && python3 - <<'PY'
import importlib.metadata as metadata

expected = "0.6.13"
assert metadata.version("flashinfer-python") == expected
assert metadata.version("flashinfer-cubin") == expected
PY

ADD --checksum=sha256:e57014d8236daed833f87e4eeb000de1ed53420ce52d2f145838d74f3489e2bb \
    https://huggingface.co/0xSero/Laguna-S-2.1-Hybrid-2.75bpw/resolve/main/runtime/sitecustomize.py \
    /usr/local/lib/python3.12/dist-packages/sitecustomize.py

ADD --checksum=sha256:0a3669516bc6e70e7f73c79bd8a8f080e3d80a1daa29ef1e7a9772d8bdbc094b \
    https://github.com/runpod-workers/worker-vllm/archive/76f345be0895c9747047a0ad58cf2c646b459a23.tar.gz \
    /tmp/worker-vllm.tar.gz

RUN tar -xzf /tmp/worker-vllm.tar.gz -C /tmp \
    && cp -a /tmp/worker-vllm-76f345be0895c9747047a0ad58cf2c646b459a23/src /src \
    && python3 -m pip install --no-cache-dir 'runpod~=1.11.0' python-dotenv \
    && chmod 0755 /src/start.sh

COPY entrypoint.sh /entrypoint.sh
RUN chmod 0755 /entrypoint.sh

EXPOSE 8000
ENTRYPOINT ["/entrypoint.sh"]
