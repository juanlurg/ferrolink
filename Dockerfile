# Build:  docker build -t ferrolink .
# For Graviton (usually the cheapest per vCPU):
#         docker buildx build --platform linux/arm64 -t ferrolink .
FROM rust:1-slim-bookworm AS build
# The TLS library used for S3 access compiles C code.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential cmake \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY src src
RUN cargo build --release --locked

FROM debian:bookworm-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /src/target/release/ferrolink /usr/local/bin/ferrolink
ENTRYPOINT ["ferrolink"]
