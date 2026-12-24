"""Three invented Python service snapshots. Same 24 requests, short and nearly full."""

import ast
import json
import random
import textwrap

from maintain import dump
from prepare import make_task, sha, w

rng = random.Random(413079)
randint = rng.randint
pick = rng.choice


def many(f, n=20):
    return [f() for _ in range(n)]


def rows(f, n=13):
    return [f() for _ in range(randint(0, n))]


def words(alphabet):
    return "".join(pick(alphabet) for _ in range(randint(0, 18)))


scenarios = []
PROJECT = ["parcel", "beacon", "quill"]


def ticket(signature, requirements, policy, adapter, code, cases):
    batch = len(scenarios) // 8
    project = PROJECT[batch]
    index = len(scenarios) % 8
    name = signature.partition("(")[0]
    one = "src/" + project + "/rules/" + name + ".py"
    two = "src/" + project + "/adapters/" + name + "_defaults.py"
    files = {}
    setup = ""
    for path, values in [(one, policy), (two, adapter)]:
        if not values:
            continue
        content = "".join(f"{k} = {v!r}\n" for k, v in values.items())
        files[path] = f"# File {path}\n" + content + "\n"
        setup += content
    signature_line = f"def {signature}:\n"
    good = (
        setup
        + signature_line
        + textwrap.indent(textwrap.dedent(code).strip(), "    ")
        + "\n"
    )
    broken = signature_line + "    raise NotImplementedError\n"
    tree = ast.parse(good)
    for x in cases:
        assert len(x) == len(tree.body[-1].args.args)
        assert json.loads(json.dumps(x)) == x
    cases = list({json.dumps(x, sort_keys=True): x for x in cases}.values())
    assert len(cases) > 8
    scenarios.append(
        dict(
            task_id="Repo/" + name,
            entry_point=name,
            project=project,
            index=index,
            signature=signature,
            contract=requirements,
            files=files,
            canonical_solution=good,
            broken=broken,
            base_input=cases[:2],
            plus_input=cases[2:],
            pure=True,
        )
    )


# Parcel dispatch
ticket(
    "label_for(zone, serial)",
    "Return the shipping label as PREFIX + zone + SEPARATOR + serial padded on the left to at least WIDTH decimal digits with zeros. If the zone is not in ZONES return None. serial is nonnegative.",
    dict(PREFIX="PKV-", ZONES=["red", "moss", "elm"], SEPARATOR="~", WIDTH=6),
    {},
    "return PREFIX+zone+SEPARATOR+str(serial).zfill(WIDTH) if zone in ZONES else None",
    [["red", 0], ["moss", 98765432], ["elm", 52], ["RED", 6]]
    + many(lambda: [pick(["elm", "moss", "red", "blue", ""]), randint(0, 9999)]),
)
ticket(
    "load_batches(weights)",
    "Weights are positive integers in FIFO order. Fill one truck at a time until adding the next item would exceed either MAX_LOAD or MAX_PIECES. Then start a new truck. An item heavier than MAX_LOAD occupies its own truck. Return the list of trucks, each a list of its original weights. No empty trucks.",
    dict(MAX_LOAD=37, MAX_PIECES=4),
    {},
    """
       out=[]
       for n in weights:
           if not out or len(out[-1])>=MAX_PIECES or sum(out[-1])+n>MAX_LOAD:out.append([])
           out[-1].append(n)
       return out
       """,
    [[[]], [[1, 2, 3, 4, 5]], [[15, 22, 1, 54, 7]]]
    + many(lambda: [rows(lambda: randint(1, 45))]),
)
ticket(
    "lane_for(code, fragile)",
    "Choose the slot by computing (code * STRIDE + SHIFT) modulo the number of LANES. For a fragile parcel advance one additional slot with wraparound. Return the lane name at that zero-based slot.",
    dict(STRIDE=17, SHIFT=23),
    dict(LANES=["amber", "glade", "mint", "violet", "chalk", "maple", "coral"]),
    "return LANES[(code*STRIDE+SHIFT+int(fragile))%len(LANES)]",
    [[i, v] for i in range(-3, 13) for v in (False, True)],
)
ticket(
    "quote_dispatch(zone, grams)",
    "Return integer cents. Unknown zones return None. Begin with the zone-specific BASE_FEE. For each started STEP_GRAMS above the FREE_GRAMS allowance add STEP_COST. grams is a nonnegative integer.",
    dict(FREE_GRAMS=325, STEP_GRAMS=180, STEP_COST=37),
    dict(BASE_FEE={"north": 218, "bay": 401, "rural": 635}),
    """
       if zone not in BASE_FEE:return None
       n=max(0,grams-FREE_GRAMS)
       return BASE_FEE[zone]+(n+STEP_GRAMS-1)//STEP_GRAMS*STEP_COST
       """,
    [
        [z, n]
        for z in ["bay", "rural", "north", "city"]
        for n in [0, 325, 326, 505, 506, 941]
    ],
)
ticket(
    "mark_late(events, now)",
    "Rows are [order_id, state, updated_at] in arrival order. Only the last row per id matters. Return sorted ids whose latest state belongs to OPEN_STATES and whose age now - updated_at strictly exceeds LATE_AFTER. Ignore future rows when computing age, treating a future final state as not late.",
    dict(OPEN_STATES=["queued", "sorting", "packed"], LATE_AFTER=73),
    {},
    """
       last={i:(s,t) for i,s,t in events}
       return sorted(i for i,(s,t) in last.items() if s in OPEN_STATES and now-t>LATE_AFTER)
       """,
    [[[], 90], [[[3, "sorting", 27], [4, "queued", 26], [2, "packed", 25]], 100]]
    + many(
        lambda: [
            rows(
                lambda: [
                    randint(0, 5),
                    pick(["queued", "packed", "sorting", "sent", "cancelled"]),
                    randint(0, 100),
                ]
            ),
            randint(78, 144),
        ]
    ),
)
ticket(
    "depot_sequence(ids)",
    "The depot scanner sends string IDs. Normalize with strip and uppercase. Keep only normalized IDs beginning with SCAN_PREFIX and having exactly SCAN_LENGTH characters total. Deduplicate in first-occurrence order. Return the first ROUTE_CAP distinct valid IDs after removing their prefix.",
    dict(SCAN_PREFIX="DQ", SCAN_LENGTH=5),
    dict(ROUTE_CAP=3),
    """
       out=[]
       for raw in ids:
           s=raw.strip().upper()
           if s.startswith(SCAN_PREFIX) and len(s)==SCAN_LENGTH and s[len(SCAN_PREFIX):] not in out:out.append(s[len(SCAN_PREFIX):])
       return out[:ROUTE_CAP]
       """,
    [[[]], [["dq000", "DQ111", " dq222", "dq333", "DQ444"]]]
    + many(
        lambda: [
            rows(
                lambda: pick(
                    [
                        "DQ123",
                        "dq123",
                        "DQ441 ",
                        "DQ1",
                        "GE000",
                        " dq227",
                        "DQQQQ",
                        "dq000",
                    ]
                ),
                18,
            )
        ]
    ),
)
ticket(
    "pick_vendor(bids)",
    "Rows are [vendor, cents, eta_hours]. Keep rows no slower than MAX_HOURS whose vendor is in PREFERENCE. Choose minimum cents, breaking price ties by earlier position in PREFERENCE. Return the winning vendor string or None.",
    dict(MAX_HOURS=41, PREFERENCE=["Rook", "Lark", "Crow", "Finch"]),
    {},
    """
       choices=[(p,PREFERENCE.index(v),v) for v,p,h in bids if h<=MAX_HOURS and v in PREFERENCE]
       return min(choices)[-1] if choices else None
       """,
    [[[]], [[["Crow", 31, 41], ["Rook", 31, 41], ["Finch", 1, 42]]]]
    + many(
        lambda: [
            rows(
                lambda: [
                    pick(["Rook", "Lark", "Crow", "Finch", "Gull"]),
                    randint(10, 13),
                    randint(21, 56),
                ]
            )
        ]
    ),
)
ticket(
    "next_pickup(day, minute)",
    "day is a nonnegative absolute day number, with week position day % 7. minute is the current minute in that day. Return [day_number, minute_of_day] for the earliest scheduled pickup strictly in the future. Each day in SERVICE_DAYS has every time in PICKUP_TIMES.",
    dict(SERVICE_DAYS=[0, 2, 3, 5]),
    dict(PICKUP_TIMES=[386, 741, 1128]),
    """
       for d in range(day,day+8):
           if d%7 not in SERVICE_DAYS:continue
           for t in PICKUP_TIMES:
               if d!=day or t>minute:return [d,t]
       """,
    [[d, m] for d in range(7) for m in [0, 386, 740, 741, 1128, 1361]],
)

# Beacon operations
ticket(
    "triage(codes)",
    "Each incident code is a string. Look it up in POINTS, using zero for unknown codes. Count each distinct code once. Return HIGH_LABEL if the total is at least ALERT_AT and LOW_LABEL otherwise.",
    dict(POINTS={"R91": 6, "P73": 5, "M02": 3, "K07": 4}, ALERT_AT=10),
    dict(HIGH_LABEL="wake-ember", LOW_LABEL="watch-mica"),
    "return HIGH_LABEL if sum(POINTS.get(c,0) for c in set(codes))>=ALERT_AT else LOW_LABEL",
    [[[]], [["R91", "R91"]], [["R91", "K07"]]]
    + many(lambda: [rows(lambda: pick(["R91", "P73", "M02", "K07", "N10"]), 7)]),
)
ticket(
    "outage_runs(levels)",
    "There is one integer per tick. Find maximal contiguous runs of values at least LIMIT, retaining runs of length MIN_SPAN or more. Return a list of [first, last] zero-based inclusive index pairs in order.",
    dict(LIMIT=68, MIN_SPAN=3),
    {},
    """
       start=None
       out=[]
       for i,x in enumerate(levels+[LIMIT-1]):
           if x>=LIMIT:
               if start is None:start=i
           elif start is not None:
               if i-start>=MIN_SPAN:out.append([start,i-1])
               start=None
       return out
       """,
    [[[]], [[68, 69, 70, 42, 71, 72]], [[89, 91, 90]]]
    + many(lambda: [rows(lambda: randint(64, 77), 26)]),
)
ticket(
    "retry_at(attempt, now, job_id)",
    "attempt starts at zero. Negative attempts and attempts outside DELAYS return None. Otherwise the next timestamp is now plus the indexed delay plus the remainder of job_id divided by SPREAD. Return the timestamp as an integer.",
    dict(DELAYS=[11, 19, 43, 95, 233], SPREAD=13),
    {},
    "return now+DELAYS[attempt]+job_id%SPREAD if 0<=attempt<len(DELAYS) else None",
    [[i, 80, j] for i in range(-1, 7) for j in [0, 26, 31]],
)
ticket(
    "sample_alerts(events)",
    "Events are [event_id, category, severity] in arrival order. Skip categories in SILENT and severities below MIN_LEVEL. Among qualifying rows, take the earliest row for each id, sort these rows by decreasing severity with original order for ties, then return the first PAGE_SIZE ids.",
    dict(SILENT=["pulse", "sweep"], MIN_LEVEL=4),
    dict(PAGE_SIZE=3),
    """
       seen={}
       for i,c,l in events:
           if c not in SILENT and l>=MIN_LEVEL:seen.setdefault(i,l)
       return sorted(seen,key=lambda x:-seen[x])[:PAGE_SIZE]
       """,
    [
        [[]],
        [[[1, "pulse", 9], [1, "read", 4], [2, "db", 6], [3, "net", 4], [4, "db", 8]]],
    ]
    + many(
        lambda: [
            rows(
                lambda: [
                    randint(0, 7),
                    pick(["net", "disk", "pulse", "api", "sweep"]),
                    randint(2, 8),
                ],
                18,
            )
        ]
    ),
)
ticket(
    "fold_metric(name)",
    "Split the dotted string on periods. Drop empty segments. Replace each remaining segment using the case-sensitive ALIASES mapping once, leaving unknown segments unchanged. Return the segments joined with GLUE. If none remain, return EMPTY.",
    dict(ALIASES={"srv": "service", "lon": "lhr", "count": "total", "io": "disk"}),
    dict(GLUE="::", EMPTY="unbound"),
    "return GLUE.join(ALIASES.get(s,s) for s in name.split('.') if s) or EMPTY",
    [[""], [".srv..io.lon.count."], ["IO.io"]]
    + many(
        lambda: [
            ".".join(
                rows(lambda: pick(["", "srv", "lon", "count", "io", "api", "x"]), 6)
            )
        ]
    ),
)
ticket(
    "bucket_edges(timestamps)",
    "Bin integer timestamps into half-open windows of WIDTH seconds aligned to ANCHOR plus any integer multiple of WIDTH. Return a list of [window_start, count] rows sorted by window start for nonempty windows only.",
    dict(WIDTH=91, ANCHOR=24),
    {},
    """
       result={}
       for t in timestamps:
           key=t-(t-ANCHOR)%WIDTH
           result[key]=result.get(key,0)+1
       return [[k,result[k]] for k in sorted(result)]
       """,
    [[[]], [[-67, -66, 23, 24, 114, 115, 115]]]
    + many(lambda: [rows(lambda: randint(-450, 750))]),
)
ticket(
    "next_owner(week, unavailable)",
    "The on-call team starts at zero-based slot (week + PHASE) modulo the length of ROTATION. Walk forward circularly from there and return the first name not in unavailable, or UNSTAFFED if everyone is unavailable.",
    dict(
        ROTATION=["Mia", "Al", "Teo", "Elle", "Rio"],
        PHASE=3,
        UNSTAFFED="staffing-needed",
    ),
    {},
    """
       for i in range(len(ROTATION)):
           who=ROTATION[(week+PHASE+i)%len(ROTATION)]
           if who not in unavailable:return who
       return UNSTAFFED
       """,
    [[0, []], [8, ["Mia", "Al", "Teo", "Elle", "Rio"]]]
    + many(
        lambda: [
            randint(0, 99),
            rng.sample(["Mia", "Al", "Teo", "Elle", "Rio"], randint(0, 5)),
        ]
    ),
)
ticket(
    "stale_nodes(last_seen, now)",
    "last_seen maps node names to their last integer heartbeat time. Return sorted names of nodes whose age exceeds MAX_AGE or that have a null heartbeat. Ignore any node whose name starts with an entry in SKIP_PREFIXES. Matching is case-sensitive.",
    dict(MAX_AGE=137),
    dict(SKIP_PREFIXES=["drain.", "canary-"]),
    """
       return sorted(k for k,v in last_seen.items() if not k.startswith(tuple(SKIP_PREFIXES)) and (v is None or now-v>MAX_AGE))
       """,
    [[{}, 0], [{"x": 63, "y": 62, "drain.k": None, "canary-k": 0, "z": None}, 200]]
    + many(
        lambda: [
            {
                k: pick([randint(0, 200), None])
                for k in ["drain.q", "canary-s", "s", "t", "u", "canary", "drainT"]
            },
            randint(135, 300),
        ]
    ),
)

# Quill data interchange
ticket(
    "select_columns(headers)",
    "Given string column names, trim whitespace and lowercase each one. Apply RENAME once per name, then discard empty names and names in OMIT. Deduplicate the resulting names in first-occurrence order.",
    dict(
        RENAME={
            "fn": "first_name",
            "id": "row_key",
            "ts": "moment",
            "secret": "internal",
        },
        OMIT=["debug", "internal"],
    ),
    {},
    """
       out=[]
       for h in headers:
           k=h.strip().lower()
           v=RENAME.get(k,k)
           if v and v not in OMIT and v not in out:out.append(v)
       return out
       """,
    [[[]], [[" ID ", "fn", "Ts", "debug", "Debug", " secret"]]]
    + many(
        lambda: [
            rows(
                lambda: pick(
                    [
                        "id",
                        " FN",
                        "fn",
                        "secret",
                        "ts",
                        "debug",
                        " ",
                        "ID",
                        "X",
                        "row_Key",
                        "internal",
                    ]
                )
            )
        ]
    ),
)
ticket(
    "serialize_rows(rows)",
    "Each row is a list of strings or nulls. Replace null with NULL_TEXT. In non-null values replace each occurrence of FIELD_SEP with ESCAPED_SEP. Join fields with FIELD_SEP and rows with ROW_SEP. No extra separators or quoting.",
    dict(FIELD_SEP="^", ROW_SEP="|~|"),
    dict(NULL_TEXT="@nil@", ESCAPED_SEP="%5E"),
    "return ROW_SEP.join(FIELD_SEP.join(NULL_TEXT if x is None else x.replace(FIELD_SEP,ESCAPED_SEP) for x in row) for row in rows)",
    [[[]], [[["", None], ["x^y", "^"]]]]
    + many(
        lambda: [
            rows(lambda: rows(lambda: pick([None, "", "a^b", "d", "^^", "r"]), 5), 5)
        ]
    ),
)
ticket(
    "blur(value)",
    "For a string with length at most LEFT + RIGHT return SHORT_TEXT. Otherwise retain LEFT leading and RIGHT trailing characters. Replace each intervening character with MASK. Return one string.",
    dict(LEFT=3, RIGHT=2),
    dict(SHORT_TEXT="[brief]", MASK="~"),
    """
       if len(value)<=LEFT+RIGHT:return SHORT_TEXT
       return value[:LEFT]+MASK*(len(value)-LEFT-RIGHT)+value[-RIGHT:]
       """,
    [[""], ["abcde"], ["abcdef"], ["xy zé 😀😄"]] + many(lambda: [words("abcde1😄ú")]),
)
ticket(
    "rekey(numbers)",
    "For each integer compute the remainder of (number times FACTOR + BIAS) divided by MODULUS. Remove remainders in RESERVED. Keep the order and duplicates of the remaining integer remainders.",
    dict(FACTOR=31, BIAS=14, MODULUS=97, RESERVED=[0, 12, 24, 55]),
    {},
    """
       vals=[(n*FACTOR+BIAS)%MODULUS for n in numbers]
       return [v for v in vals if v not in RESERVED]
       """,
    [[[]], [list(range(97))]] + many(lambda: [rows(lambda: randint(-100, 200))]),
)
ticket(
    "merge_tokens(parts)",
    "Concatenate string parts into groups without reordering or splitting. Insert CONNECTOR between successive parts of the same group. Start a new group when adding a part would make the group exceed MAX_CHARS including connectors. An oversize part is its own group. Empty strings count as parts. Return a list of group strings.",
    dict(CONNECTOR=" / ", MAX_CHARS=17),
    {},
    """
       out=[]
       for s in parts:
           if out and len(out[-1])+len(CONNECTOR)+len(s)<=MAX_CHARS:out[-1]+=CONNECTOR+s
           else:out.append(s)
       return out
       """,
    [[[]], [["", "", "alpha", "ab", "abcdefghij", ""]]]
    + many(lambda: [rows(lambda: words("xye"), 8)]),
)
ticket(
    "decode_flags(n)",
    "The nonnegative integer n encodes a set of flags. For each [mask, name] in FLAGS order, emit the name if every bit in mask is set. If no flag matched return a one-element list containing FALLBACK. Ignore unknown bits.",
    dict(FLAGS=[[16, "rail"], [2, "dock"], [9, "spire"], [1, "field"]]),
    dict(FALLBACK="untagged"),
    """
       return [name for mask,name in FLAGS if n&mask==mask] or [FALLBACK]
       """,
    [[i] for i in range(34)],
)
ticket(
    "column_kind(cells)",
    "Each cell is a string. Ignore cells in MISSING exactly. Return KIND_EMPTY for no remaining cells. If every remaining cell is a nonempty string of ASCII decimal digits return KIND_NUMBER. Otherwise return KIND_TEXT. Do not trim cells.",
    dict(MISSING=["", "??", "na", "NULL"]),
    dict(KIND_EMPTY="gap", KIND_NUMBER="uint", KIND_TEXT="label"),
    """
       kept=[x for x in cells if x not in MISSING]
       if not kept:return KIND_EMPTY
       return KIND_NUMBER if all(x.isascii() and x.isdecimal() for x in kept) else KIND_TEXT
       """,
    [[[]], [["", "na", "??", "NULL"]], [["1", "??", "004"]], [["１２"]], [["-1"]]]
    + many(
        lambda: [
            rows(
                lambda: pick(
                    ["??", "NULL", "na", "42", "0", " 1", "10.0", "null", "a"]
                ),
                6,
            )
        ]
    ),
)
ticket(
    "valid_sections(text)",
    "Split the string on literal SEPARATOR. For each piece, strip outer whitespace and keep it if it begins with START and ends with END. Remove exactly those delimiters from accepted pieces and return their inner strings in order, preserving whitespace inside the delimiters.",
    dict(START="[!", END="!]", SEPARATOR="//"),
    {},
    """
       result=[]
       for s in text.split(SEPARATOR):
           t=s.strip()
           if t.startswith(START) and t.endswith(END):result.append(t[len(START):len(t)-len(END)])
       return result
       """,
    [[""], [" [! yes !]//outside//[!go!]"]]
    + many(
        lambda: [
            "//".join(
                rows(
                    lambda: pick(
                        ["[!a!]", "[!!]", " x ", "[b]", "[! Z!] ", "[!xx", "[!x!]y"]
                    ),
                    7,
                )
            )
        ]
    ),
)

TARGET = 257950


def heading(project):
    return (
        "You are implementing one standalone Python function for the "
        + project
        + " project. Read the source snapshot. Only consider the exact file paths the ticket names at the end of the snapshot. "
        "The solution will be tested outside this project.\n\n"
    )


def request(q):
    paths = " and ".join(q["files"])
    return (
        "\n# End of source snapshot\n\nTicket\nImplement "
        + q["signature"]
        + " in Python 3. "
        "Read the settings from "
        + paths
        + ". Copy the required settings exactly into your solution. "
        + q["contract"]
        + "\n\nProvide complete standalone Python in one Python code block. "
        "Keep the signature, do not modify inputs, import only from the standard library and do not access files. "
        "Include any constants and helpers you need. No tests, prints or explanation."
    )


def noise(r, project, i):
    prefix = f"# File src/{project}/generated/rules_{i:05}.py\n"
    a, b, c, d, e = [r.randrange(3, 989) for _ in range(5)]
    name = sha(f"{project}-{i}".encode())[:9]
    if i % 5 == 0:
        return (
            prefix
            + f"""class Batch{i:05}:
    limit = {a}
    label = "{name}"
    def accept(self, row, seen):
        if row.disabled or row.seq < {b}:
            return False
        return row.source not in seen and seen.bytes + row.size <= self.limit

"""
        )
    if i % 5 == 1:
        return (
            prefix
            + f"""LABEL = "{name}"
STEP = {a}
BIAS = {c}

def poll_{i:05}(ticks, cursors):
    for tick in ticks:
        k = (tick.id + BIAS) % STEP
        if cursors.get(k, -1) < tick.rev:
            yield k, LABEL, tick.rev

"""
        )
    if i % 5 == 2:
        return (
            prefix
            + f"""from dataclasses import dataclass

@dataclass
class Window{i:05}:
    started: int
    width: int = {a}
    channel: str = "{name}"
    def contains(self, t):
        return self.started <= t < self.started + self.width

"""
        )
    if i % 5 == 3:
        return (
            prefix
            + f"""LIMIT = {a}
SHIFT = {b}
SUPPLIER = "{name}"
DEFAULT = {d}
WEIGHTS = [{a}, {b}, {c}, {d}, {e}]

def fold_{i:05}(rows):
    return sum(WEIGHTS[(r.key + SHIFT) % 5] for r in rows if r.valid)
\x20\x20\x20\x20
"""
        )
    return (
        prefix
        + f"""PREFIX = "{name}"
SLOTS = [{a}, {d}, {e}]
WIDTH = {c}
def export_{i:05}(row):
    fields = [row.name, str(row.timestamp + {b})]
    if row.pending:
        fields.append(PREFIX)
    return "-".join(fields)

"""
    )


def snapshot(j, batch):
    project = PROJECT[j]
    rng = random.Random(9873 + j)
    files = [(path, data) for q in batch for path, data in q["files"].items()]
    assert len(files) == len(set(p for p, _ in files)) == 12
    rng.shuffle(files)
    entries = []
    n = 0
    while n < TARGET + 2000:
        s = noise(rng, project, len(entries))
        entries.append(s)
        n += len(w.encode(s))
    for k, (_, text) in enumerate(files):
        entries[int((0.031 + 0.084 * k) * len(entries))] = text
    while len(w.encode("".join(entries))) < TARGET:
        entries.extend(noise(rng, project, len(entries)) for _ in range(25))
    full = "".join(entries)
    ids = w.encode(full)
    prefix = w.tok().decode(ids[:TARGET], skip_special_tokens=False)
    prefix = prefix[: prefix.rfind("# File ")]
    assert all(
        prefix.count(text) == 1 and prefix.count("# File " + path + "\n") == 1
        for path, text in files
    )
    info = {path: len(w.encode(prefix[: prefix.index(text)])) for path, text in files}
    print(project, len(w.encode(prefix)), min(info.values()), max(info.values()))
    return prefix, info


def assemble():
    assert len(scenarios) == 24
    packed = []
    short = []
    for j, project in enumerate(PROJECT):
        batch = [t for t in scenarios if t["project"] == project]
        full, info = snapshot(j, batch)
        order = batch[:]
        random.Random(726959 + j).shuffle(order)
        history = heading(project)
        for i, q in enumerate(order):
            suffix = request(q)
            brief = "".join(sorted(q["files"].values(), key=full.index))
            for out, prefix in [(packed, full), (short, brief)]:
                t = make_task(q["task_id"], history + prefix + suffix, 2048)
                t.update(
                    batch=j,
                    index=i,
                    project=project,
                    positions={
                        path: len(w.encode(history + prefix[: prefix.index(text)]))
                        for path, text in q["files"].items()
                    },
                )
                assert t["tokens"] + t["budget"] < 262144
                assert bool(t["tokens"] >= 257000) == (out is packed)
                out.append(t)
    dump("brief", scenarios, short)
    dump("context", scenarios, packed)


if __name__ == "__main__":
    assemble()
