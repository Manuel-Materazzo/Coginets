# Architecture overview

Coginets has two halves that share only a folder of saved artifacts: **training** (run by a script, a notebook or the image build) and **inference** (a long-running HTTP server).

## Components

| Component | Responsibility | Details |
|---|---|---|
| Data loading and preprocessing | Read a CSV, standardize column names, clean rows before transformation | [Data processing](data-processing.md) |
| Transformation pipeline | Fit on training data, apply identically at inference | [Data processing](data-processing.md) |
| Model wrappers | One contract over the boosting libraries, TabNet and scikit-learn models | [Model wrappers](model-wrappers.md) |
| Trainers | Validation strategy and final fit | [Training and tuning](training-and-tuning.md) |
| Hyperparameter optimizers | Search for parameters using a trainer as the judge | [Training and tuning](training-and-tuning.md) |
| Ensembles | Combine several trained members | [Ensembles](ensembles.md) |
| Decision thresholds | Turn scores or probabilities into labels with cutpoints fitted on out-of-fold predictions | [Training and tuning](training-and-tuning.md#decision-thresholds) |
| Artifact store | Saved files plus an integrity manifest | [Artifacts and storage](artifacts-and-storage.md) |
| Inference API | Validate input, transform, predict | [Inference API and security](inference-and-security.md) |

## Component diagram

```mermaid
flowchart LR
    CSV[(CSV datasets)] --> Load[Load and preprocess]
    Load --> Trainer
    Pipeline[Transformation pipeline] --> Trainer
    Wrapper[Model wrapper] --> Trainer
    Optimizer[Hyperparameter optimizer] <--> Trainer
    Trainer --> Ensemble[Ensemble, optional]
    Trainer --> Store[(Artifact folder)]
    Ensemble --> Store
    Store --> API[Inference API]
    Client[API client] <-->|HTTP JSON| API
```

## Network diagram

There is no database, queue or external service at run time. The only listener is the API; ports are listed in [Configuration](../operations/configuration.md).

```mermaid
flowchart LR
    subgraph Build[Image build]
        Stage1[Training stage] -->|artifacts only| Stage2[Runtime image]
    end
    Index[(Python package indexes)] --> Build
    Stage2 -->|CI publish| Registry[(Container registry)]
    Registry -->|pull| Container
    subgraph Host[Deployment host]
        Container[API container, non-root]
    end
    Client[Client] -->|HTTP| Proxy[Reverse proxy, recommended and not provided]
    Proxy --> Container
```

## Core flows

### Train a single model (the default script)

1. Load the example dataset and record the input schema from the raw columns.
2. Run the preprocessor, then build the pipeline from the resulting columns.
3. Tune a gradient-boosting regressor with a grid search, judged by cross-validation.
4. Cross-validate the winner, keeping every fold's fitted pipeline and model.
5. Build the final model: the average of the fold models, which takes raw rows.
6. Save preprocessor and final model, then write the manifest.

### Train an ensemble (the second script)

Same start and end. In the middle, each member is tuned (if it has no fixed parameters) and cross-validated, keeping its fold models, and the combiner is fitted on the out-of-fold predictions. The saved model is the inference-only ensemble model: each member's averaged fold models and the combiner. See [Ensembles](ensembles.md).

### Predict

```mermaid
sequenceDiagram
    participant C as Client
    participant A as API
    participant P as Preprocessor
    participant M as Model or ensemble
    Note over A: At startup: verify manifest, then load artifacts
    C->>A: POST /predict with rows
    A->>A: Validate against the input schema
    A->>P: Preprocess
    P->>M: Raw table (the model applies its fitted pipelines)
    M-->>A: Predictions
    A-->>C: List of numbers
```
