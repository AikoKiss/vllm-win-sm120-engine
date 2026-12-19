FROM rust:1.85-alpine AS builder
WORKDIR /app
COPY Cargo.toml ./
COPY src ./src
RUN cargo build --release

FROM alpine:3.21
COPY --from=builder /app/target/release/truenas-kv-server /usr/local/bin/truenas-kv-server
EXPOSE 19100
ENTRYPOINT ["/usr/local/bin/truenas-kv-server"]
CMD ["--bind", "0.0.0.0:19100", "--ram-gb", "64", "--disk-dir", "/kv_spill"]
