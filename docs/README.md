# Docs

This page maps `docs/` by purpose and routes each task to its starting documents. Terminology, folder responsibilities, and what each root file owns live in the root [README.md](../README.md) (Documentation ownership). This page is not a file-by-file index.

## Find by task

- Before editing docs: read the surrounding context of affected docs and the Documentation ownership map in the root `README.md`; keep one home per fact and link elsewhere.
- After a change that affects folders, commands, data layout, or workflows: update the doc that owns it (Repository Map in `README.md`, this page, or the matching file below).
- Before downloading data: follow `workflows/dataset-download-workflow.md`.
- Before adding folders or modules: check `design/target-layout-design.md` for the reasons behind the layout.

## Feature navigation

| Feature / scope | Main folders | Start reading |
| --- | --- | --- |
| Dataset | `scripts/`, `experiments/data/` | [workflows/dataset-download-workflow.md](workflows/dataset-download-workflow.md) |
| Models and training | `experiments/`, `app/` | [design/target-layout-design.md](design/target-layout-design.md) |

## Classification & placement rules

`docs/` is classified by the question a document answers and whether readers must follow it, never by author or audience. Only `design/` and `workflows/` exist today; create another folder only when it has content.

| Folder | Answers | Binding |
| --- | --- | --- |
| `specs/` (`-spec.md`) | How the system works exactly: architecture, schema, data flow | Descriptive; authoritative |
| `rules/` (`-rules.md`) | What must not regress; what to verify before delivery | Must follow |
| `workflows/` (`-workflow.md`) | How to do one repo task end to end, in order | Follow the steps |
| `guide/` (`-guide.md`) | Knowledge for judgment: principles, troubleshooting | Apply with judgment |
| `templates/` (`-templates.md`) | Fill-in templates used inside this repo | Optional |
| `design/` (`-design.md`) | Why it was designed this way: plans, trade-offs, decisions | Explains; not binding |
| `tech/` (no suffix) | Which technologies are used and how they are implemented now | Descriptive |
| `agents/` | Portable agent guardrails, Evals, workflows, failure log | Per file; not set up yet |
| `miscellaneous/` | Anything that fits none of the above | — |
| `local/` | Private or machine-only notes and drafts | Not binding; ignored by Git, and committed docs never link here |

Placement rules:

- **Procedure vs knowledge vs condition**: a fixed end-to-end sequence goes to `workflows/`; judgment principles go to `guide/`; conditions the result must satisfy go to `specs/` or `rules/`.
- **Requirement vs origin**: the requirement lives in `rules/` or `guide/`; how it came about lives in `design/`, linked both ways.
- **Experiment results** (metrics, checkpoints, configs) belong in `experiments/`, not `docs/`.

## Maintenance

- Update only documents actually affected; do not maintain a file-by-file index.
- Update this page when routing or classification changes; update the root `README.md` Repository Map only when a folder's responsibility changes.
- Use kebab-case with the category suffix above (`README.md` excepted).
