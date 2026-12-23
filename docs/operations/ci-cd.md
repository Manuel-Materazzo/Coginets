# CI/CD

GitHub Actions, in `.github/workflows/`.

| Workflow | Trigger | What it does |
|---|---|---|
| `run_tests.yml` | Push, pull request, manual | Python 3.10.19, installs the dev set, runs all tests with coverage and a 60-second limit per test, uploads results to Codecov |
| `push_docker_image.yml` | Published release, manual (optional version tag) | Builds the default image and pushes it to GHCR as `latest`, plus the release tag or given version |
| `pull_and_merge.yml` | Manual only | Syncs a fork with the base repository |

Publishing does not wait for tests, and nothing deploys automatically. The image is `ghcr.io/manuel-materazzo/coginets`; a fork must change that name.

## Fork sync

Meant to run in a project forked from Coginets ([ADR 0006](../adr/0006-distribute-as-a-forkable-template.md)).

```mermaid
flowchart LR
    Up[Base repository] --> Merge[Merge into a new sync branch]
    Merge --> Keep[Restore protected paths]
    Keep --> PR[Open pull request]
```

- Conflicts take the base repository's version.
- **Protected** and never changed: `src/main.py`, `src/main_ensemble.py`, the example pipeline, `resources/`, `.github/`, `README.md`. Apply upstream changes there by hand.
- Everything else is merged, including `docs/`. Add your own files to the protected list if the base repository has one with the same name.
- Merge the pull request with a merge commit, so the next sync starts from it. Older sync pull requests can be closed.

## Secrets

| Secret | Used by |
|---|---|
| `CODECOV_TOKEN` | Tests |
| `ACTIONS_PAT`, `GIT_USER_NAME`, `GIT_USER_EMAIL` | Fork sync |
| `GITHUB_TOKEN` (built in) | Image publishing |
