# Observability

## Training

- A console logger prints nested, titled sections with results. Colour is used only on a terminal. It can be silenced down to warnings or errors from code; there is no environment setting and no log file.
- Charts, shown interactively: loss per training round, feature importance, confusion matrix, and ensemble weights or meta-model coefficients.

## Inference

- The server logs through standard Python logging: unverified or version-mismatched artifacts at startup, rejected inputs, and unexpected errors with their traceback.
- The health endpoint reports status and the artifact manifest, which identifies the model being served.
- Both images declare a container health check against it.

## Not present

Metrics, tracing, request logging beyond the web server's own, prediction or drift monitoring, and experiment tracking.

## Quality signals

Test results and coverage are uploaded from CI ([CI/CD](../operations/ci-cd.md)).
