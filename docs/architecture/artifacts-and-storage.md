# Artifacts and storage

The only persistent state is one folder on the file system. Its location is configurable ([Configuration](../operations/configuration.md)).

## Contents

| File | Content |
|---|---|
| `data-model.json` | Input schema: column names and types |
| `preprocessor.pkl` | Preprocessor |
| `model.pkl` | The final model or ensemble model, which takes raw rows and carries its fitted pipelines ([ADR 0010](../adr/0010-saved-models-take-raw-rows.md), [ADR 0012](../adr/0012-ensembles-are-members-plus-a-combiner.md)) |
| `pipeline.pkl` | Only in bundles saved before ADR 0010, whose model takes transformed rows: the fitted transformation pipeline |
| `manifest.json` | Creation time, Python and library versions, SHA-256 of every file above that is present |

## Manifest rules

The training scripts write the manifest last. Anyone saving artifacts by hand (for example from a notebook) must write it again afterwards.

```mermaid
flowchart TD
    Start[API start] --> M{Manifest present?}
    M -- no --> W1[Warn and load unverified]
    M -- yes --> H{Required files present, and every listed file matching its hash?}
    H -- no --> Stop[Refuse to start]
    H -- yes --> V{Same versions?}
    V -- no --> W2[Warn and load]
    V -- yes --> Load[Load]
```

The required files are the input schema, the preprocessor and the model. The pipeline file is checked when the manifest lists it.

The manifest detects accidental mixing or modification. It is not signed, so it does not prove who produced the files.

## Portability

Artifacts are Python pickles. They depend on the library versions and on the project's module layout at the time of saving, and loading one can execute code ([security](inference-and-security.md#security)). Retrain after upgrading.

Saved models carry no training rows, but their fitted pipelines hold statistics of them (category lists, imputed values) and the models are fitted to them.
