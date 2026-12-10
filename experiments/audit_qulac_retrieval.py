"""Check whether Qulac's archived first-question scores depend on a hidden facet."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import pickle
import tarfile

SOURCE = "https://ciir.cs.umass.edu/downloads/qulac/data/bert_qpp_features/bert_qpp_dict.tar.gz"
OPCODES = (
    "PROTO EMPTY_DICT MARK EMPTY_LIST APPENDS BINPUT LONG_BINPUT BINGET LONG_BINGET "
    "BINUNICODE BINFLOAT BININT1 BININT2 BININT SETITEM SETITEMS STOP APPEND NONE"
).split()


class EndOfFirstTurn(Exception):
    """The first record with a previous turn has been reached."""


class FirstTurnScores(pickle._Unpickler):
    # This archive's prefix uses protocol 3 data opcodes. Do not construct classes.
    dispatch = {getattr(pickle, op)[0]: pickle._Unpickler.dispatch[getattr(pickle, op)[0]]
                for op in OPCODES}

    def __init__(self, stream, wanted):
        super().__init__(stream)
        self.wanted = wanted
        self.scores = {}
        self.flags = Counter()

    def setitems(self):
        items = self.pop_mark()
        parent = self.stack[-1]
        entries = zip(items[::2], items[1::2], strict=True)
        if parent is not self.memo.get(0):
            parent.update(entries)
            return
        for key, value in entries:
            fields = key.split("-")
            if len(fields) != 4 or value["history_len"] != 0:
                raise EndOfFirstTurn(key)
            topic, facet, question, flag = map(int, fields)
            index = (topic, facet, question)
            if index in self.wanted:
                if index in self.scores:
                    raise ValueError(f"Repeated first-question key: {index}")
                self.scores[index] = tuple(value["scores"])
                self.flags[flag] += 1

    dispatch[pickle.SETITEMS[0]] = setitems


def audit(prefix: Path, cache: Path) -> dict:
    public = json.loads((cache / "qulac_public_menus_v1.json").read_text())
    menu_keys = {(m["topic"], q) for m in public for q, _ in m["questions"]}
    raw = json.loads((cache / "qulac.json").read_text())
    wanted = set()
    for key in raw["topic_facet_question_id"].values():
        topic, facet, question = key.split("-")
        if question.isdigit() and (int(topic), int(question)) in menu_keys:
            wanted.add((int(topic), int(facet), int(question)))

    with tarfile.open(prefix, mode="r|gz") as archive:
        member = archive.next()
        if member is None or member.name != "bert_qpp_dict.pkl" or not member.isfile():
            raise ValueError("Unexpected archive member")
        stream = archive.extractfile(member)
        if stream is None:
            raise ValueError("Cannot read the archive member")
        decoder = FirstTurnScores(stream, wanted)
        try:
            decoder.load()
        except EndOfFirstTurn as end:
            first_history = str(end)
        else:
            raise ValueError("Expected the first multi-turn key after the first-turn section")

    if decoder.scores.keys() != wanted:
        raise ValueError(f"Missing scores for {len(wanted - decoder.scores.keys())} candidate facets")

    groups = defaultdict(list)
    for (topic, facet, question), values in sorted(decoder.scores.items()):
        groups[topic, question].append((facet, values))
    assert set(groups) == menu_keys
    varying = {k: v for k, v in groups.items() if len({scores for _, scores in v}) > 1}
    selected, example = next(iter(varying.items()))
    with prefix.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(
        archive=SOURCE,
        prefix_bytes=prefix.stat().st_size,
        prefix_sha256=digest,
        uncompressed_member_bytes=member.size,
        first_history_key=first_history,
        topics=len(public),
        topic_question_pairs=len(groups),
        topic_facet_question_rows=len(decoder.scores),
        score_length_counts=dict(sorted(Counter(map(len, decoder.scores.values())).items())),
        answer_flag_counts=dict(sorted(decoder.flags.items())),
        multi_facet_pairs=sum(len(v) > 1 for v in groups.values()),
        facet_dependent_pairs=len(varying),
        facet_invariant_pairs=len(groups) - len(varying),
        example=dict(topic=selected[0], question=selected[1],
                     first_document_score_by_facet={f: scores[0] for f, scores in example}),
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("qulac_cache", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.prefix, args.qulac_cache), indent=2))
