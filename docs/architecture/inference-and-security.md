# Inference API and security

## Endpoints

| Endpoint | Purpose |
|---|---|
| `POST /predict` | A JSON list of rows in, a list of numbers out, in the same order |
| `GET /health` | Status plus the whole manifest (or nothing if there is none) |
| `/docs`, `/redoc` | Generated interactive documentation |

## Input contract

- The row schema is built at startup from the saved input schema.
- Every field may be `null` or omitted; the pipeline imputes it.
- The rows go through the preprocessor and then to the model, which transforms them with its own fitted pipelines. A model saved before [ADR 0010](../adr/0010-saved-models-take-raw-rows.md) gets them transformed by the saved pipeline instead; the server refuses to start if that file is missing, or if a manifest is present that doesn't list it. Ensembles saved before [ADR 0012](../adr/0012-ensembles-are-members-plus-a-combiner.md) are served the same way, with the weights or meta-learner they were saved with.
- Unknown fields are rejected, so a misspelled name is not silently imputed.
- A request holds at least one row and at most the configured maximum ([Configuration](../operations/configuration.md)).

## Errors

| Status | Cause |
|---|---|
| 422 | Request does not match the schema or the row limits |
| 400 | The data is well-formed but the preprocessor, pipeline or model rejects its values |
| 500 | Unexpected failure; details are logged, not returned |

Predictions run outside the request event loop, so a slow one does not block the health check.

## Security

| Area | Implemented today |
|---|---|
| Authentication, authorization | **None** |
| Rate limiting, body size limit | **None** (only the row cap) |
| Transport encryption | **None**; terminate TLS in a proxy |
| Cross-origin requests | Any origin by default, configurable; credentials are never allowed |
| Artifact integrity | Hash check before loading, see [manifest rules](artifacts-and-storage.md#manifest-rules) |
| Container | Runs as a non-root user; in the self-training image the artifacts are read-only to the server |
| Compose | Drops all Linux capabilities and blocks privilege escalation |

Two rules for operators:

1. Do not expose the API to untrusted networks without a proxy that adds authentication and limits.
2. Serve only an artifact folder you trust: loading a pickle can run arbitrary code.
