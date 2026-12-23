# 0006. Distribute as a forkable template with a sync workflow

- **Status:** Accepted
- **Date:** 2026-12-23 (recorded retroactively; alternatives reconstructed)

## Context

Each project needs its own data, pipeline and scripts, edited in place, while still receiving framework fixes.

## Decision

Projects fork the repository. A manually run workflow merges the base repository through a pull request, preferring upstream on conflicts but never touching a list of project-owned paths.

## Alternatives considered

- Publish an installable package: cleaner upgrades, but needs a real package name and an extension story. Open in the [backlog](../product/backlog.md).
- Manual merges: no automation, easy to fall behind.

## Consequences

- Everything is visible and editable in a project.
- Local changes to framework files can be overwritten in the sync pull request, so it must be reviewed.
- Upstream improvements to protected files are applied by hand.
