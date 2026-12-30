"""Title selection protocol and strict output parser for MuSiQue."""

import re
from random import Random

from .qnli import digest


def target(titles):
    return "selected paragraphs:" + "".join("\nparagraph ***" + x + "***" for x in titles)


def order(x, n, r):
    ix = list(range(len(x["p"])))
    if n < len(ix):
        truth = set(x["gold"])
        opts = sorted(
            (j for j in ix if j not in truth), key=lambda j: digest([x["id"], j, "subset"])
        )
        ix = sorted(x["gold"] + opts[: n - len(truth)])
    Random("A1/frozen/" + x["id"] + "/" + str(n) + "/" + str(r)).shuffle(ix)
    return ix


def messages(sys, x, ix):
    body = (
        "Question: "
        + x["q"]
        + "\n\nInformation Sources:\n"
        + "\n".join(f"Paragraph {i} ({x['p'][j][0]}):\n{x['p'][j][1]}" for i, j in enumerate(ix))
    )
    return [dict(role="system", content=sys), dict(role="user", content=body)]


def parse(raw, titles, stop):
    out = raw.strip().splitlines()
    header = bool(out and out[0] == "selected paragraphs:")
    ids = []
    invalid = []
    extra = []
    dups = []
    for line in out[int(header) :]:
        m = re.fullmatch(r"paragraph \*\*\*(.*?)\*\*\*", line)
        if not m:
            extra.append(line)
            continue
        if m[1] not in titles:
            invalid.append(m[1])
            continue
        k = titles.index(m[1])
        if k in ids:
            dups.append(k)
            continue
        ids.append(k)
    valid = bool(stop and header and not (invalid or extra or dups))
    return [ids, valid, len(invalid), len(extra), len(dups)]


def render(msg):
    return (
        "<|begin_of_text|>"
        + "".join(
            "<|start_header_id|>"
            + m["role"]
            + "<|end_header_id|>\n\n"
            + m["content"].strip()
            + "<|eot_id|>"
            for m in msg
        )
        + "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )


def layout(x, r):
    return order(x, len(x["p"]), r)


def text(x, sys, r):
    return render(messages(sys, x, layout(x, r)))


def requests(data):
    for i, x in enumerate(data):
        for n in [20, 10] if x["set"] == "M" else [10]:
            for t in ["O", "N"]:
                for r in range(4):
                    yield f"{i}_{n}_{t}_{r}", x, n, t, r


def systems(original):
    """Derive neutral and example-count variants from the original system template."""
    a = original
    b = (
        a.split("Return only:")[0]
        + 'Return only the header "selected paragraphs:" followed by one line per selected title in the format "paragraph ***{PARAGRAPH_TITLE}***".'
    )
    main = {"O": a, "N": b}
    stem = main["O"].split("paragraph ***{PARAGRAPH_TITLE_1}***")[0]

    def make(n):
        return (
            stem
            + "".join("paragraph ***{PARAGRAPH_TITLE_%s}***\n" % str(i + 1) for i in range(n))
            + "..."
        )

    assert main["O"] == make(2)
    pro = (
        main["N"].split("Return only")[0]
        + 'Return only the header "selected paragraphs:" and the selected titles, each on its own line. Start each title line with the word "paragraph" and a space. Enclose the exact title in three asterisks on each side. Let the number of titles vary with the evidence needed for the question.'
    )
    return {**main, "A": make(1), "C": make(3), "D": make(4), "V": pro}
