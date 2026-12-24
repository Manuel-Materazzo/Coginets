# Coginets documentation

Coginets is a Python framework for tabular machine learning with boosting models (plus TabNet, linear, nearest-neighbour, forest and neural-network models for ensembles): it turns a CSV dataset into a trained, tuned and optionally ensembled regression or binary-classification model, saves it as a set of artifacts, and serves predictions through an HTTP API that ships as a Docker image. You use it by forking the repository and replacing the example house-price pipeline with your own.

## Reading path

Read in this order to go from the big picture to the details.

1. [Product context](product/context.md): who it is for and what it sets out to do.
2. [Architecture overview](architecture/overview.md): the components and the end-to-end flows.
3. [Domain model](architecture/domain-model.md): the concepts, their states and what invalidates what.
4. Subsystems, following the path of the data:
   1. [Data processing](architecture/data-processing.md)
   2. [Model wrappers](architecture/model-wrappers.md)
   3. [Training and tuning](architecture/training-and-tuning.md)
   4. [Ensembles](architecture/ensembles.md)
   5. [Artifacts and storage](architecture/artifacts-and-storage.md)
   6. [Inference API and security](architecture/inference-and-security.md)
   7. [Observability](architecture/observability.md)
5. Operations:
   - [Configuration](operations/configuration.md): environment variables and ports.
   - [Provisioning](operations/provisioning.md): local setup and Docker.
   - [CI/CD](operations/ci-cd.md): workflows, image publishing, fork sync.
   - [Testing](operations/testing.md): running and extending the test suite.
6. [Open backlog and decisions](product/backlog.md): what is **not** done.
7. [Architecture Decision Records](adr/): why things are the way they are.

## Conventions

- `architecture/` and `operations/` describe what is **implemented today**. Anything missing, planned or undecided lives only in the [backlog](product/backlog.md).
- Each fact is defined in one place and linked from elsewhere.
- Architecture docs stay free of code: concepts, responsibilities, flows and contracts.
- ADRs are immutable. To change a decision, add a new record that supersedes the old one ([template](adr/0000-template.md)).
- Update the affected document in the same change as the code.
