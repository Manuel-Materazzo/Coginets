# 0003. Train inside the image build, CPU-only, one architecture

- **Status:** Accepted
- **Date:** 2026-12-23 (recorded retroactively)

## Context

A fork should become a deployable service with a single build. Training under emulation for a second architecture is very slow and could produce a different model per architecture. GPU libraries add gigabytes.

## Decision

The default image trains in a separate stage and copies only the artifacts into the runtime image. Dependencies are CPU-only. Only `linux/amd64` is published. A second recipe packages existing artifacts without training.

## Alternatives considered

- Train in CI and always build from artifacts: more pipeline to maintain.
- Publish several architectures: rejected for the reasons above.

## Consequences

- One command yields a working service, and datasets stay out of the runtime image (but see the ensemble item in the [backlog](../product/backlog.md)).
- Builds take as long as training and are not guaranteed to be bit-identical.
- ARM hosts run it under emulation or build their own.
