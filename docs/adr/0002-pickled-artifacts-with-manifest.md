# 0002. Pickled artifacts verified by a manifest

- **Status:** Accepted
- **Date:** 2026-12-23 (recorded retroactively)

## Context

Inference needs the exact preprocessor, pipeline (including custom steps) and model produced by training. Separate files can get out of step or be altered.

## Decision

Save them as pickles next to a JSON input schema, and write a manifest with library versions and a SHA-256 per file. The API verifies hashes before loading.

## Alternatives considered

- Native model formats plus a separate serializer for transformations: safer to load, but per-library work and poor support for custom steps. Still open in the [backlog](../product/backlog.md).
- A single bundle file: also open.

## Consequences

- Any Python object in the pipeline just works.
- Loading can execute code, so the folder must be trusted; the manifest is not a signature.
- Artifacts are tied to library versions and module layout.
- Whatever an object references is saved with it, which is how ensembles come to carry training data.
