# Contributing

## Language

Code, docstrings, comments and ADRs (`docs/adr/`) are written in American
English: `center`, `meters`, `normalized`. The exception is
`docs/notacion.md`, which is written in Spanish.

The rule is enforced by [codespell](https://github.com/codespell-project/codespell)
in pre-commit, run with `--builtin=clear,rare,en-GB_to_en-US`: the
`en-GB_to_en-US` dictionary flags British spellings, and `clear` and `rare`
also flag common misspellings. `writeable` is allowed
(`--ignore-words-list=writeable`) because it is NumPy's own spelling
(`a.flags.writeable`), and `docs/notacion.md` is excluded.

To check the whole repository:

    pre-commit run --all-files

This runs every hook, Ruff included. For spelling alone:
`pre-commit run codespell --all-files`
