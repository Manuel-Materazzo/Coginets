# 0004. Inference input: any field may be missing, unknown fields are rejected

- **Status:** Accepted
- **Date:** 2026-12-23 (recorded retroactively)

## Context

Real datasets have many gaps, and the pipeline already imputes them. Requiring every field forced clients to invent values. Accepting anything would let a typo be imputed silently.

## Decision

Every schema field is nullable and optional; any field not in the schema is an error. Batches are capped.

## Alternatives considered

- Require all fields: unusable with sparse data.
- Require only fields never missing in training: more faithful, more complex.
- Ignore unknown fields: hides client mistakes.

## Consequences

- Clients send only what they know.
- A nearly empty row still gets a confident-looking prediction.
