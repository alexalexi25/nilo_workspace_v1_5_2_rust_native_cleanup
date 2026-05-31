# NILO v1

Production package.

## Run

```bash
NILO_V1_SELF_BRAIN=1 NILO_LIVE_DASHBOARD=1 cargo run --release
```

## Self-learning inputs

```bash
NILO_V1_LEARN_FILE=/path/file.txt cargo run --release
NILO_V1_LEARN_DIR=/path/docs cargo run --release
NILO_V1_ALLOW_WEB=1 NILO_V1_LEARN_URLS=https://example.com cargo run --release
```

## Dashboard

Default port: `8099`

```bash
NILO_LIVE_DASHBOARD=1 NILO_V1_DASHBOARD_PORT=8099 cargo run --release
```
