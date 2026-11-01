# Stanza comparison probes

**Last modified:** 2026-11-01 11:35 EST

The retained version and Italian lemmatizer-layout helpers now belong to this
uv project. Python 3.15.2 is the current supported interpreter. From the
coordinating workspace root:

```sh
uv run --locked --project engine-contracts --extra stanza stanza-version-probe --help
uv run --locked --project engine-contracts --extra stanza stanza-lexicon-shape --help
```

A measurement loads Stanza and may download its language models. Run one only
when the measurement is authorized. Select each supported dependency version
in a separate uv environment for a version comparison and retain its version
with the output; the checked-in lock describes the current environment.

`stanza-version-probe` prints one TSV row per analyzed UD word.
`stanza-lexicon-shape` prints the loaded representation and membership counts;
`--dump` retains the full surface/verb sets as JSON for membership comparison.
The lemmatizer reader uses the actual Stanza Trainer type and admits either
validated legacy dictionaries or the positional dictionary layout. Unknown or
malformed model data fails admission; it does not become an empty lexicon.

The migration checked strict typing, formatting and CLI help only. It did not
load a model, rerun a measurement or certify a new engine baseline.
