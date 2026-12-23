# Artifacts and storage

The only persistent state is one folder on the file system. Its location is configurable ([Configuration](../operations/configuration.md)).

## Contents

| File | Content |
|---|---|
| `data-model.json` | Input schema: column names and types |
| `preprocessor.pkl` | Preprocessor |
| `pipeline.pkl` | Fitted transformation pipeline |
| `model.pkl` | One fully trained wrapper, or an ensemble |
| `manifest.json` | Creation time, Python and library versions, SHA-256 of the four files above |

## Manifest rules

The training scripts write the manifest last. Anyone saving artifacts by hand (for example from a notebook) must write it again afterwards.

```mermaid
flowchart TD
    Start[API start] --> M{Manifest present?}
    M -- no --> W1[Warn and load unverified]
    M -- yes --> H{All four files present with matching hashes?}
    H -- no --> Stop[Refuse to start]
    H -- yes --> V{Same versions?}
    V -- no --> W2[Warn and load]
    V -- yes --> Load[Load]
```

The manifest detects accidental mixing or modification. It is not signed, so it does not prove who produced the files.

## Portability

Artifacts are Python pickles. They depend on the library versions and on the project's module layout at the time of saving, and loading one can execute code ([security](inference-and-security.md#security)). Retrain after upgrading.

A saved ensemble also carries its training data ([backlog](../product/backlog.md)): treat that file as being as sensitive as the dataset.
