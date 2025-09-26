ARG TRITON_VERSION=25.08
ARG BASE_IMG=nvcr.io/nvidia/tritonserver:${TRITON_VERSION}-pyt-python-py3
ARG RUNTIME=run

FROM $BASE_IMG AS base

WORKDIR /app

RUN curl -fsSL https://pixi.sh/install.sh | sh

ENV PATH=$PATH:/root/.pixi/bin

FROM base AS build

COPY pyproject.toml pixi.lock .

RUN --mount=type=cache,target=/root/.cache/rattler/cache \
    --mount=type=secret,id=git-credentials \
    pixi global install git curl aria2 jq;\
    git config --global credential.helper 'store --file /run/secrets/git-credentials' ;\
    pixi install --frozen --skip proteinmpnn-worker

COPY src /app/src
COPY .git /app/.git

RUN --mount=type=cache,target=/root/.cache/rattler/cache \
    --mount=type=secret,id=git-credentials \
    pixi install --frozen

FROM base AS stub-build

ARG TRITON_VERSION

ENV PATH="/app/.pixi/envs/default/bin:$PATH:/root/.pixi/bin"

RUN pixi global install cmake; \
    pixi init --format pixi && pixi add python==3.12 && \
    pixi install && \
    apt update && apt install -y rapidjson-dev libarchive-dev zlib1g-dev && \
    apt clean && rm -rf /var/cache/apt && \
    git clone https://github.com/triton-inference-server/python_backend -b r${TRITON_VERSION} && \
    cd python_backend && \
    mkdir build && cd build && \
    cmake -DTRITON_ENABLE_GPU=ON -DTRITON_BACKEND_REPO_TAG=r${TRITON_VERSION} -DTRITON_COMMON_REPO_TAG=r${TRITON_VERSION} -DTRITON_CORE_REPO_TAG=r${TRITON_VERSION} -DCMAKE_INSTALL_PREFIX:PATH=`pwd`/install -DCMAKE_POLICY_VERSION_MINIMUM=3.5 .. && \
    make triton-python-backend-stub

FROM base AS run

COPY models /app/models
COPY --from=stub-build /app/python_backend/build/triton_python_backend_stub /app/models/proteinmpnn
COPY --from=build /app/.pixi /app/.pixi
COPY --from=build /app/pyproject.toml /app/pyproject.toml
COPY --from=build /app/pixi.lock /app/pixi.lock
COPY --from=build /app/src /app/src

# need nginx for the cloudevent headers to return
RUN pixi global install nginx

# Necessary envvars to ensure nvidia-smi works and reports CUDA
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

ENV PATH="/app/.pixi/envs/default/bin:$PATH"

# Add an init entrypoint with proper signal handling
ENV DUMB_INIT_VERSION=1.2.5
ADD https://github.com/Yelp/dumb-init/releases/download/v${DUMB_INIT_VERSION}/dumb-init_${DUMB_INIT_VERSION}_x86_64 /init
RUN chmod +x /init
ENTRYPOINT ["/init", "--"]

EXPOSE 8080

FROM run AS dev

RUN --mount=type=cache,target=/root/.cache/rattler/cache \
    --mount=type=secret,id=git-credentials \
    pixi i -e dev

EXPOSE 8080

FROM $RUNTIME
