#!/usr/bin/env python3
"""Print Stanza's UD analysis of a few sentences, for side-by-side version comparison.

Why this exists: on a Stanza bump, the golden suite says WHICH pins moved
(same BA3 code, only Stanza changed, so the attribution is already settled);
it does not show what the old and new models emit side by side. Run this
script under two interpreters, one per Stanza version, and diff the output:

    uv run --project engine-contracts --extra stanza stanza-version-probe \
        it "per favore dammela ." > new.tsv

Select each supported Stanza dependency version in a separate uv environment
and run the same entrypoint there. Record the selected version with each output.

    diff old.tsv new.tsv

Each argument after the language is one sentence, split on spaces and fed
pretokenized (as CHAT words are). `--processors` defaults to the morphotag
set; MWT is added when the language has it, mirroring BA3's capability rule
loosely (this is a probe, not BA3's loader). Output is one TSV row per UD
word, prefixed by the Stanza version, so concatenated runs stay readable.

`--pretrain-fix` passes an explicit lemma pretrain path, the workaround for
the Stanza 1.15.0 Greek lemmatizer that names a build-machine path.
"""

from __future__ import annotations

import argparse
import sys
from enum import Enum


class MwtPolicy(Enum):
    """Whether this measurement includes Stanza MWT processing."""

    INCLUDE = "include"
    OMIT = "omit"


class LemmaPretrain(Enum):
    """Select the engine default or the explicit downloaded pretrain path."""

    ENGINE_DEFAULT = "engine-default"
    EXPLICIT = "explicit"


def main(argv: list[str] | None = None) -> int:
    """Parse a requested comparison and print the selected engine analysis."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("lang", help="Stanza language code (en, it, he, el, ...)")
    parser.add_argument(
        "sentences", nargs="+", help="one pretokenized sentence per argument"
    )
    parser.add_argument("--processors", default="tokenize,mwt,pos,lemma,depparse")
    parser.add_argument(
        "--no-mwt",
        action="store_const",
        const=MwtPolicy.OMIT,
        default=MwtPolicy.INCLUDE,
        help="drop mwt from the processor list",
    )
    parser.add_argument(
        "--pretrain-fix",
        action="store_const",
        const=LemmaPretrain.EXPLICIT,
        default=LemmaPretrain.ENGINE_DEFAULT,
        help="pass lemma_pretrain_path explicitly",
    )
    args = parser.parse_args(argv)

    import stanza
    from stanza.resources.common import DEFAULT_MODEL_DIR

    processors = args.processors
    if args.no_mwt is MwtPolicy.OMIT:
        processors = ",".join(p for p in processors.split(",") if p != "mwt")
    options: dict[str, str | bool] = {
        "processors": processors,
        "tokenize_pretokenized": True,
        "verbose": False,
    }
    if args.pretrain_fix is LemmaPretrain.EXPLICIT:
        options["lemma_pretrain_path"] = (
            f"{DEFAULT_MODEL_DIR}/{args.lang}/pretrain/conll17.pt"
        )
    nlp = stanza.Pipeline(args.lang, **options)
    version = stanza.__version__
    for sentence in args.sentences:
        doc = nlp([sentence.split(" ")])
        for sent in doc.sentences:
            for token in sent.tokens:
                for word in token.words:
                    print(
                        "\t".join(
                            str(x)
                            for x in (
                                version,
                                token.text,
                                word.id,
                                word.text,
                                word.lemma,
                                word.upos,
                                word.xpos,
                                word.feats,
                                word.head,
                                word.deprel,
                            )
                        )
                    )
        print(f"{version}\t--")
    return 0


if __name__ == "__main__":
    sys.exit(main())
