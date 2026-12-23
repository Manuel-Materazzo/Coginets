# 0007. The validation split is an injectable splitter

- **Status:** Accepted
- **Date:** 2026-12-23

## Context

A score is only meaningful when the split mirrors how the test set relates to the training set. Trainers chose the folds from the objective and the grouping columns alone, so time order, gaps or any competition-specific scheme needed a subclass.

## Decision

Trainers accept an optional splitter following the scikit-learn convention (a split method taking features, target and groups). When given, it replaces the default folds everywhere the trainer's folds are used: validation, cached folds and both grid searches. The simple trainer takes its first split as the holdout. Without it the defaults apply, shuffled with a trainer seed.

## Alternatives considered

- A flag or enumeration of split kinds (time series, gap, blocks): more surface, and never complete.
- Subclassing to override the fold choice: possible, but hidden from the notebook.
- Detecting time columns automatically: too much magic.

## Consequences

- The split design is visible where the trainer is created.
- Choosing a splitter that matches the test set is the user's responsibility.
- Grouping columns only matter if the splitter honors groups.
- Splitters that leave rows unvalidated give partial out-of-fold predictions, which ensembles don't accept.
