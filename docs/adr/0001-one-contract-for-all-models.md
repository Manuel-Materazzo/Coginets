# 0001. One wrapper contract for all model libraries

- **Status:** Accepted
- **Date:** 2026-12-23 (recorded retroactively; alternatives reconstructed)

## Context

Model libraries disagree on parameter names, early stopping, how the best round is counted, prediction shapes and importances. Trainers, optimizers and ensembles must work with any of them.

## Decision

Each library is wrapped behind one contract. In particular, "best iteration" is always the number of rounds to train, and setting the learning rate is the wrapper's job.

## Alternatives considered

- Use the libraries' scikit-learn interfaces directly: they still differ in early stopping and round counting.
- Support a single library: simpler, but no comparison or mixed ensembles.

## Consequences

- A new model plugs into training, tuning, ensembling and generated tests.
- Library-specific features are unavailable until the contract exposes them.
- Every wrapper must be kept faithful to the contract.
