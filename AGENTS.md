# AGENTS

Root instructions and **repo-wide non-regression invariants** for Scriba (Python 3 + PyTorch + Hugging Face Transformers; handwritten text recognition sandbox). Shared terminology, repository map, everyday workflows, and the only full documentation-ownership map live in `README.md`; `docs/` classification and task routes live in `docs/README.md`.

## Commands

There is no test suite yet. Run the syntax check before handoff:

```bash
python -m compileall -q config models training main.py   # Syntax check
pip install -r requirements.txt                          # Install dependencies
cd scripts && bash download_dataset.sh                   # Download dataset (needs Kaggle credentials)
```

## Boundaries

### Always

- Read `README.md` (Terminology, Repository Map, Documentation ownership) and `docs/README.md` before editing; check `HANDOFF.md` and `git status --short` when resuming work.
- Check `docs/design/target-layout-design.md` before adding folders or modules, and keep new code consistent with that layout.
- Keep documentation coherent as a whole: when editing any doc, read surrounding sections to prevent contradictions or duplication.
- Review your diff and run the syntax check before finishing; report what was verified and what was not.
- Update `HANDOFF.md` when in-progress state changes or when no work remains (target <= 2,000 tokens, hard limit 6 KiB UTF-8); never copy the backlog from `TODO.md`.

### Ask first

- Installing new dependencies, downloading large datasets or model weights, deleting data, pushing, or deploying (unless already authorized by the task).
- When a design choice is ambiguous (model, data versioning, experiment layout): report verified facts and the smallest workable option, then ask.

### Never

- Commit secrets, API keys, tokens, or credentials (e.g. `~/.kaggle/kaggle.json`).
- Commit datasets, model weights, caches, checkpoints, or `venv/`.
- Treat unassigned items in `TODO.md` or `REVIEW.md` as active work to resume.

## Documentation & Skills

`docs/` contains repo-specific procedures (`workflows/`) and design rationale (`design/`); other categories (`specs/`, `rules/`, `guide/`, `templates/`, `tech/`, `agents/`) are created only when they have content. Use `docs/README.md` to find the relevant document before editing. There is no `skills/` folder.

## Repo-wide non-regression invariants

- **Raw data stays raw**: `data/raw/<source>/` holds downloaded data untouched; derived splits go to `data/processed/v<N>/`.
- **Large artifacts stay out of git**: data, caches (`cache/`), weights, checkpoints, and `venv/` are local only; extend `.gitignore` when adding new artifact paths.
- **Paths come from config**: cache and checkpoint locations come from `config.Settings`, not hard-coded per script.

## Engineering discipline & tracking

- **Turn repeated mistakes into executable constraints**: when a bug recurs, add a targeted automated check rather than another prose rule.
- **Documentation ownership**: `README.md` (Documentation ownership) is the only full map of which file owns what; elsewhere, link to it in one line. Update `docs/README.md` when routing changes and the `README.md` Repository Map only when a folder's responsibility changes.
