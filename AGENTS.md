# AGENTS

Root instructions and **repo-wide non-regression invariants** for Scriba (Python 3 + PyTorch + Hugging Face Transformers; handwritten text recognition sandbox). Shared terminology, repository map, everyday workflows, and the only full documentation-ownership map live in `README.md`; `docs/` classification and task routes live in `docs/README.md`.

## Related

- `README.md`: terminology, repository map, everyday workflow, and the full documentation-ownership map.
- `docs/`: contracts, procedures, guides, and implementation notes; enter through `docs/README.md`.
- `skills/`: portable task procedures (none yet); check triggers as described in Documentation & Skills below.

## Commands

Run the tests before handoff. They do not load any real model:

```bash
python3 -m unittest discover -s app/tests
python3 -m unittest discover -s experiments -t experiments
pip install -r requirements.txt                          # Install dependencies
cd scripts && bash download_dataset.sh                   # Download dataset (needs Kaggle credentials)
```

## Boundaries

### Always

- **Enter through the indexes first (unconditional)**: before any non-trivial task, do both steps in Documentation & Skills (`docs/README.md` routes, `skills/` triggers) and read `README.md` (Terminology, Repository Map, Documentation ownership). When resuming work, read `HANDOFF.md` and check `git status --short`.
- Check `docs/design/target-layout-design.md` before adding folders or modules, and keep new code consistent with that layout.
- Keep documentation coherent as a whole: when editing any doc, read surrounding sections to prevent contradictions or duplication.
- Review your diff and run the tests before finishing; report what was verified and what was not.
- Update `HANDOFF.md` when in-progress state changes or when no work remains (target <= 2,000 tokens, hard limit 6 KiB UTF-8); never copy the backlog from `TODO.md`.

### Ask first

- Installing new dependencies, downloading large datasets or model weights, deleting data, pushing, or deploying (unless already authorized by the task).
- When a design choice is ambiguous (model, data versioning, experiment layout): report verified facts and the smallest workable option, then ask.

### Never

- Commit secrets, API keys, tokens, or credentials (e.g. `~/.kaggle/kaggle.json`).
- Commit datasets, model weights, caches, checkpoints, or `venv/`.
- Treat unassigned items in `TODO.md` or `REVIEW.md` as active work to resume.

## Documentation & Skills

This file holds no task-to-document routes: they live in one place so they can grow without growing this file. No agent loads these folders automatically, so before any non-trivial task:

1. **`docs/`**: read `docs/README.md` and open every document it routes the task to. To add a route, edit `docs/README.md`, not this file.
2. **`skills/`**: this repo has none yet. Once added, list triggers with `grep -H '^description:' skills/*/SKILL.md`; when a description's `Use when ...` matches, read that `SKILL.md` in full and follow it.

Repo-specific procedures go in `docs/workflows/`; portable, self-contained ones go in `skills/` (placement rules in `docs/README.md`).

## Repo-wide non-regression invariants

- **Raw data stays raw**: `experiments/data/raw/<source>/` holds downloaded data untouched; derived splits go to `experiments/data/processed/v<N>/`.
- **Large artifacts stay out of git**: data, caches (`experiments/cache/`), weights, checkpoints, and `venv/` are local only; extend `.gitignore` when adding new artifact paths.
- **Paths come from config**: cache locations come from `Settings` in `experiments/core/config.py`, not hard-coded per script.

## Experiments and app

Layout and commands: [experiments/README.md](experiments/README.md) and [app/README.md](app/README.md).

- `app/` never imports from `experiments/`. Experiments use `app/core/`, and the `app` baseline uses only the app's own nodes, so what is measured is what ships.
- `app/<Feature>/pipeline/` holds exactly one pipeline. Candidates stay in `experiments/Pipeline/<Feature>/<candidate>/`.
- Everything about a variant stays in its folder. Variants never import from each other, and a variant with a logged result is frozen: copy it to change it.
- Change one node per comparison, and record the expectation before running.
- A method enters `app/` only with a clear gain on a test set that was not used for tuning. The owner decides; copy it, and leave the variant in place.
- Weights, private data, and caches never go into git. Ask before downloading models or datasets; state the source and size.

## Engineering discipline & tracking

- **Turn repeated mistakes into executable constraints**: when a bug recurs, add a targeted automated check rather than another prose rule.
- **Documentation ownership**: `README.md` (Documentation ownership) is the only full map of which file owns what; elsewhere, link to it in one line. Update `docs/README.md` when routing changes and the `README.md` Repository Map only when a folder's responsibility changes.
