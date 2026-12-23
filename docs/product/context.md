# Product context

> Inferred from the repository (root README, entry scripts, workflows). There is no separate product brief, so correct this page if the intent differs.

## Problem

Starting a tabular ML project means rewriting the same plumbing: cleaning, leakage-safe cross-validation, hyperparameter search, ensembling, serialization and a prediction service. Coginets provides that plumbing so that a new project mostly consists of describing its dataset.

## Users and goals

| User | Goal |
|---|---|
| Data scientist or competition participant | Fork, plug in a dataset and a transformation pipeline, compare models, tune and ensemble them, from a script or a notebook. |
| The same person, deploying | Turn the trained model into a prediction API with one Docker build. |
| Application developer (API client) | Send rows as JSON and get predictions, without knowing how the model was built. |
| Fork maintainer | Pull later framework improvements without losing project-specific code. |

## Brief

- Readable, explicit building blocks that work from a notebook.
- Several model libraries behind one interface.
- Reasonable safety by default for the served model; no claim of being an internet-hardened service.

## Scope today

- Supported: regression and binary classification on tabular data.
- Partly supported: multiclass, by single models only (not by ensembles).
- Out of scope today: experiment tracking, model registry, monitoring of live predictions, authentication, a user interface beyond the generated API pages.

## Bundled example

House-price regression (Kaggle "Home Data" style): training and test CSVs plus a column description live in `resources/`. The default training script and Docker build use it.
