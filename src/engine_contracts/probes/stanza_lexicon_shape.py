"""What the Italian MWT policy actually sees in Stanza's lemmatizer, per version.

The policy asks a loaded pipeline two questions: is this surface form known, and
is it attested as a verb. Stanza 1.14.0 repacked the lemmatizer from
`word_dict`/`composite_dict` into a single `pos_dict` keyed `pos -> word ->
lemma`, where "*" holds the pos-independent entries.

The port is NOT mechanical, which is why this exists. Stanza's own
`_legacy_dicts_to_pos_dict` drops composite entries whose lemma equals the
pos-independent one ("redundant entries (99% for Slovenian) are dropped"), so
`pos_dict["VERB"]` is a strict SUBSET of the old `{w for (w, "VERB") in
composite_dict}`: 547 Italian entries against 13,248. Reading it as the
replacement quietly shrinks the verb lexicon and changes which words get split,
with no error anywhere.

Run under each version and compare. `--dump <path>` writes the full sets as JSON
so the two runs can be diffed by MEMBERSHIP, since matching counts do not mean
matching sets, and the policy asks a membership question.

    uv run --project engine-contracts --extra stanza stanza-lexicon-shape [lang] [--dump out.json]
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from enum import Enum
from typing import TYPE_CHECKING

from pydantic import ConfigDict, TypeAdapter

if TYPE_CHECKING:
    from stanza.models.lemma.trainer import Trainer

_WORDS = TypeAdapter(dict[str, str], config=ConfigDict(strict=True))
_COMPOSITE = TypeAdapter(dict[tuple[str, str], str], config=ConfigDict(strict=True))
_POS = TypeAdapter(dict[str, dict[str, str]], config=ConfigDict(strict=True))


class LexiconLayout(Enum):
    """The two supported Stanza lemmatizer dictionary representations."""

    POSITIONAL = "pos_dict (1.14+)"
    LEGACY = "word_dict/composite_dict (<=1.13)"


# Mirrors `batchalign.inference._italian_mwt.INFINITIVE_ENDINGS`. Duplicated on
# purpose: this script must run against a Stanza version the installed
# batchalign may not support, so it cannot import the package it is measuring
# for.
_INFINITIVE_ENDINGS = ("are", "ere", "ire", "arsi", "ersi", "irsi")
_ENCLISIS_HOSTING_POS = ("VERB", "AUX")


@dataclass(frozen=True)
class Lexicon:
    """The two answers, plus which layout they came from."""

    layout: LexiconLayout
    surfaces: frozenset[str]
    verbs: frozenset[str]


def read_lexicon(trainer: Trainer) -> Lexicon:
    """Read either layout, applying the reconstruction only to the lossy one.

    Mirrors `extract_stanza_lexicon`'s two readers, so the numbers printed are
    the ones the policy would actually see rather than a rawer count that
    happens to be easier to compute.
    """
    if hasattr(trainer, "pos_dict"):
        pos_dict = _POS.validate_python(trainer.pos_dict)
        independent = pos_dict["*"]
        verbs = {s for p in _ENCLISIS_HOSTING_POS if p in pos_dict for s in pos_dict[p]}
        verbs |= {
            s for s, lemma in independent.items() if lemma.endswith(_INFINITIVE_ENDINGS)
        }
        return Lexicon(
            LexiconLayout.POSITIONAL, frozenset(independent), frozenset(verbs)
        )

    words = _WORDS.validate_python(getattr(trainer, "word_dict"))
    composite = _COMPOSITE.validate_python(getattr(trainer, "composite_dict"))
    return Lexicon(
        LexiconLayout.LEGACY,
        frozenset(words),
        frozenset(w for (w, p) in composite if p in _ENCLISIS_HOSTING_POS),
    )


def main() -> int:
    """Run a requested lexicon comparison and optionally retain its full sets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lang", nargs="?", default="it")
    parser.add_argument("--dump", type=Path, help="write the full sets as JSON")
    args = parser.parse_args()

    import stanza

    stanza.download(args.lang, processors="tokenize,pos,lemma", verbose=False)
    nlp = stanza.Pipeline(args.lang, processors="tokenize,pos,lemma", verbose=False)
    lexicon = read_lexicon(nlp.processors["lemma"]._trainer)

    print(f"stanza {stanza.__version__}, lang={args.lang}")
    print(f"  layout        : {lexicon.layout.value}")
    print(f"  surface forms : {len(lexicon.surfaces)}")
    print(f"  verb forms    : {len(lexicon.verbs)}")
    if args.dump is not None:
        args.dump.write_text(
            json.dumps(
                {
                    "stanza": stanza.__version__,
                    "layout": lexicon.layout.value,
                    "surface_forms": sorted(lexicon.surfaces),
                    "verb_forms": sorted(lexicon.verbs),
                }
            )
        )
        print(f"  dumped        : {args.dump}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
