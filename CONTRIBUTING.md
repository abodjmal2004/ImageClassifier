# Contributing to Cats & Dogs Image Classifier

Thanks for taking the time to help out. This project is deliberately small and readable, so the bar for a useful contribution is low — a better error message, a new test, or a clearer chart all count.

## Getting set up

```bash
git clone https://github.com/abodjmal2004/ImageClassifier.git
cd ImageClassifier
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install ruff
```

You do **not** need the real dataset to work on most of the code. The tests build their own tiny images:

```bash
ruff check .
python -m pytest -q
```

If you are changing training or evaluation behaviour and want to see real numbers, drop a dataset into `dataset/catsAndDogs40/` (see the README for the two supported layouts) and run `python train.py --quick`.

## What we look for

- **Keep it reproducible.** Pin or bound versions in `requirements.txt`, set seeds where randomness is involved, and avoid results that depend on machine state.
- **Keep it readable.** This is a teaching baseline; a 30-line function that is obvious beats a 5-line one that is clever.
- **Show the evidence.** If you change preprocessing or the model, include the metrics or figures from `results/` in your pull request description.
- **Do not commit data.** Datasets, trained models (`artifacts/`), and generated figures (`results/*.png`) are git-ignored on purpose.

## Pull request checklist

- [ ] `ruff check .` passes
- [ ] `python -m pytest -q` passes
- [ ] README updated if a CLI flag, file layout, or output changed
- [ ] Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`, `test:`, `chore:`)

## Reporting bugs and ideas

Use the issue templates under **New issue**. For a bug, please include your Python version, the command you ran, and the full traceback. Ideas for a different model or feature set are welcome — open a discussion in an issue first so we can agree on scope before you write code.

## Code of Conduct

By participating you agree to follow our [Code of Conduct](CODE_OF_CONDUCT.md).
