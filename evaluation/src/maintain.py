"""Sixty local software maintenance tickets, developed independently of model answers."""

import ast
import datetime as dt
import json
import random
import textwrap

from prepare import BASE, make_task, sha

SEED = globals().get("CASE_SEED", 81737944)
g = random.Random(SEED)
randint = g.randint
pick = g.choice


def mixed(n=12, lo=-2, hi=8):
    return [randint(lo, hi) for _ in range(randint(0, n))]


def word(alphabet="abc", n=8):
    return "".join(pick(alphabet) for _ in range(randint(0, n)))


def rows(make, n=12):
    return [make() for _ in range(randint(0, n))]


def many(make, n=28):
    return [make() for _ in range(n)]


tickets = []


def C(sig, summary, bad, good, base, extra):
    name = sig.partition("(")[0]
    cat = ("collections", "operations", "text", "business", "time", "graphs")[
        len(tickets) // 10
    ]

    def body(s):
        return (
            f"def {sig}:\n" + textwrap.indent(textwrap.dedent(s).strip(), "    ") + "\n"
        )

    good = body(good)
    bad = body(bad)
    ast.parse(good)
    ast.parse(bad)
    inputs = {}
    for r in base + extra:
        assert len(r) == len(ast.parse(good).body[0].args.args)
        k = json.dumps(r, sort_keys=True, allow_nan=False)
        assert json.loads(k) == r
        inputs[k] = r
    assert len(inputs) >= 5
    tests = list(inputs.values())
    tickets.append(
        dict(
            task_id="Fix/" + name,
            category=cat,
            entry_point=name,
            signature=sig,
            issue=summary,
            broken=bad,
            canonical_solution=good,
            base_input=tests[: len(base)],
            plus_input=tests[len(base) :],
            pure=True,
        )
    )


# Ordered collections
C(
    "latest(rows)",
    "Each event is [key, revision, payload]. Keep the greatest revision for each key. On an equal revision keep the last event. Return the full rows in the order their keys first appeared, even if a later event wins.",
    "return list({r[0]: r for r in rows}.values())",
    """
  by_key = {}
  for r in rows:
      if r[0] not in by_key or by_key[r[0]][1] <= r[1]:
          by_key[r[0]]=r
  return list(by_key.values())
  """,
    [[[]], [[["z", 1, 0], ["a", 1, 0], ["z", 1, 2]]]],
    [[[["a", 3, "x"], ["a", 2, "y"]]]]
    + many(lambda: [rows(lambda: [pick("bca"), randint(-2, 4), randint(0, 9)])]),
)
C(
    "collapse(spans)",
    "The timeline uses half-open intervals [start, end). Drop intervals with start >= end. Return the sorted union as a list of [start, end] pairs. Coalesce real overlaps, including transitive ones. Keep abutting intervals separate.",
    """
  out = []
  for lo,hi in sorted(spans):
      if out and out[-1][1] >= lo:
          out[-1][1] = hi
      else:
          out.append([lo,hi])
  return out
  """,
    """
  out=[]
  for a,b in sorted([r for r in spans if r[0]<r[1]]):
      if out and a<out[-1][1]:
          out[-1][1]=max(out[-1][1],b)
      else:
          out.append([a,b])
  return out
  """,
    [[[]], [[[4, 7], [1, 2]]]],
    [[[[1, 10], [2, 3], [10, 17]]]]
    + many(lambda: [rows(lambda: [randint(0, 12), randint(0, 12)])]),
)
C(
    "after_cursor(rows, cursor, limit)",
    "Records are unique [timestamp, id] pairs. Return up to limit records in timestamp descending, id ascending order. A non-null cursor is a pair, possibly absent. Only return records strictly after it in that order. If limit is zero or negative return [].",
    """
  ordered=sorted(rows, key=lambda r:-r[0])
  if cursor is not None:
      ordered=[r for r in ordered if r[0]<cursor[0]]
  return ordered[:limit]
  """,
    """
  key=lambda r:(-r[0],r[1])
  return sorted((r for r in rows if cursor is None or key(r)>key(cursor)),key=key)[:max(0,limit)]
  """,
    [[[], None, 2], [[[1, 4], [2, 6]], None, 2]],
    [[[[3, 5], [3, 9], [3, 2]], [3, 2], 2]]
    + many(
        lambda: [
            [[randint(0, 3), i] for i in g.sample(range(15), randint(1, 12))],
            pick([None, [randint(0, 3), randint(0, 10)]]),
            randint(-1, 8),
        ]
    ),
)
C(
    "fair_take(queues, n)",
    "Take one item from each nonempty queue in input order each round. Return a single list of up to n items. Empty queues and queues that run out must not stop the others. n is a nonnegative integer.",
    "return [x for batch in zip(*queues) for x in batch][:n]",
    """
  out=[]
  for j in range(max(map(len,queues),default=0)):
      out.extend(q[j] for q in queues if j<len(q))
  return out[:n]
  """,
    [[[], 0], [[[1, 2], [3, 4]], 4]],
    [[[[1], [], [2, 3]], 5]]
    + many(lambda: [rows(lambda: mixed(7), 6), randint(0, 26)]),
)
C(
    "reconcile(wanted, shipped)",
    "Consume one matching shipment per requested item, processing requests left to right. Return [missing, surplus]. Missing items retain request order. Surplus items retain shipment order after removing the earliest available matching occurrences. Items are strings.",
    "return [[x for x in wanted if x not in shipped], [x for x in shipped if x not in wanted]]",
    """
  spare=list(shipped)
  missing=[]
  for x in wanted:
      if x in spare:
          spare.remove(x)
      else:
          missing.append(x)
  return [missing,spare]
  """,
    [[[], []], [["a", "b"], ["a", "c"]]],
    [[["x", "x"], ["x"]]] + many(lambda: [list(word(n=17)), list(word(n=18))]),
)
C(
    "overlay(defaults, override)",
    "Merge dictionaries recursively without modifying either input. A null override at any depth deletes the key if present. A dictionary patch always merges into the previous dictionary or into an empty one when the prior value was a scalar or missing. Other values, including lists and false, replace the previous value.",
    "return {**defaults, **{k:v for k,v in override.items() if v is not None}}",
    """
  out=defaults.copy()
  for k,v in override.items():
      if v is None:
          out.pop(k,None)
      elif isinstance(v,dict):
          prior=out.get(k)
          out[k]=overlay(prior if isinstance(prior,dict) else {},v)
      else:
          out[k]=v
  return out
  """,
    [[{}, {}], [{"e": 4}, {"d": []}]],
    [
        [{"db": {"writer": "a", "ro": "b"}}, {"db": {"writer": None}}],
        [{"x": "s"}, {"x": {"n": None, "j": False}}],
    ]
    + many(
        lambda: [
            {k: pick([None, 0, True, {"a": 4, "b": 1}]) for k in word()},
            {k: pick([None, False, [], {"a": None, "c": 3}]) for k in word()},
        ]
    ),
)
C(
    "tile(items, width, step)",
    "Return full windows of width starting at indices 0, step, 2*step and so on. Include the last exact fit, drop a partial final window and allow overlaps or gaps. Nonpositive width or step yields [].",
    "return [items[i:i+width] for i in range(0,len(items)-width,step)]",
    "return [] if width<1 or step<1 else [items[i:i+width] for i in range(0,len(items)-width+1,step)]",
    [[[], 3, 1], [[1, 2, 3, 4], 3, 2]],
    [[[1, 2, 3, 4], 2, 2]] + many(lambda: [mixed(18), randint(-1, 7), randint(-1, 6)]),
)
C(
    "rotate_to(items, focus, budget)",
    "Select at most budget entries from a circular playlist, beginning at the last occurrence of focus. If absent, start at index zero. Never include an index twice. A nonpositive budget returns []. Do not deduplicate repeated values.",
    """
  i=items.index(focus) if focus in items else 0
  return items[i:i+budget]
  """,
    """
  i=max((idx for idx,item in enumerate(items) if item==focus),default=0)
  return (items[i:]+items[:i])[:max(budget,0)]
  """,
    [[[], 1, 3], [[1, 2, 3], 2, 1]],
    [[[3, 4, 3, 5], 3, 3]]
    + many(lambda: [mixed(14, 0, 4), randint(0, 5), randint(-2, 14)]),
)
C(
    "transpose_sparse(table, fill)",
    "Transpose a ragged list of rows out to the longest row. Fill only absent cells with fill. Keep actual nulls, zeros and empty strings. An empty table or all empty rows yields [].",
    "return [list(col) for col in zip(*table)]",
    """
  from itertools import zip_longest
  return [list(col) for col in zip_longest(*table,fillvalue=fill)]
  """,
    [[[], 0], [[[1], [2]], 0]],
    [[[[None, 1], [], [0]], "x"]]
    + many(
        lambda: [
            rows(lambda: rows(lambda: pick([0, None, "", 1]), 6), 7),
            pick([None, "missing", -1]),
        ]
    ),
)
C(
    "group_total(rows, k)",
    "Rows are [name, delta]. Return at most k distinct [name, total] rows, including nonpositive totals, ordered by decreasing total. Break ties by the group's first occurrence in the input. A nonpositive k gives [].",
    """
  totals={}
  for name,n in rows:
      totals[name]=totals.get(name,0)+n
  return [[name,n] for name,n in sorted(totals.items(),key=lambda x:(-x[1],x[0]))[:k]]
  """,
    """
  totals={}
  for name,n in rows:
      totals[name]=totals.get(name,0)+n
  return [[x,totals[x]] for x in sorted(totals,key=lambda x:-totals[x])[:max(k,0)]]
  """,
    [[[], 4], [[["b", 2], ["a", 1]], 2]],
    [[[["z", 1], ["a", 1]], 1]]
    + many(lambda: [rows(lambda: [pick("dcba"), randint(-2, 2)]), randint(-1, 4)]),
)

# Operational state machines
C(
    "cache_hits(keys, capacity)",
    "Count LRU cache hits for an initially empty cache of distinct keys. A hit promotes the item to most recent. Every miss stores the key and evicts the least recently used if needed. A nonpositive capacity never stores anything.",
    """
  cache=[]
  hits=0
  for k in keys:
      if k in cache:
          hits+=1
      else:
          cache.append(k)
          if len(cache)>capacity:
              cache.pop(0)
  return hits
  """,
    """
  if capacity<=0:return 0
  from collections import OrderedDict
  cache=OrderedDict()
  hits=0
  for k in keys:
      if k in cache:
          hits+=1
          cache.move_to_end(k)
      else:
          cache[k]=True
          if len(cache)>capacity:cache.popitem(last=False)
  return hits
  """,
    [[[], 4], [list("abb"), 1]],
    [[list("abaca"), 2]] + many(lambda: [list(word("abcd", 30)), randint(-1, 5)]),
)
C(
    "admit(events, limit, period)",
    "Events are [time, client] in time order. Return a boolean per event. Admit if that client has fewer than limit previously admitted events in the open-left window (time-period, time], including preceding events at the same time. Refused events do not extend the window. period is positive.",
    """
  seen={}
  out=[]
  for t,c in events:
      seen[c]=[x for x in seen.get(c,[]) if x>=t-period]
      out.append(len(seen[c])<limit)
      seen[c].append(t)
  return out
  """,
    """
  seen={}
  out=[]
  for t,c in events:
      recent=[x for x in seen.get(c,[]) if t-x<period]
      ok=len(recent)<limit
      out.append(ok)
      if ok:recent.append(t)
      seen[c]=recent
  return out
  """,
    [[[], 2, 5], [[[1, "a"], [1, "b"]], 1, 3]],
    [[[[0, "x"], [1, "x"], [2, "x"]], 1, 2]]
    + many(
        lambda: [
            sorted(rows(lambda: [randint(0, 10), pick("abc")], 24)),
            randint(0, 4),
            randint(1, 6),
        ]
    ),
)
C(
    "ready_jobs(jobs, done, k)",
    "Jobs are [id, priority, prerequisite_ids] with unique ids. Return up to k unfinished job ids whose prerequisites are all in done. This is one scheduling tick, so newly selected ids do not satisfy prerequisites. Higher priority first. Resolve ties in input order. k is nonnegative.",
    """
  ids=set(done)
  out=[]
  for job,prio,deps in sorted(jobs,key=lambda j:-j[1]):
      if job not in ids and set(deps)<=ids and len(out)<k:
          out.append(job)
          ids.add(job)
  return out
  """,
    """
  avail=[row for row in jobs if row[0] not in done and all(d in done for d in row[2])]
  return [row[0] for row in sorted(avail,key=lambda j:-j[1])[:k]]
  """,
    [[[], [], 5], [[["x", 2, []]], [], 1]],
    [[[[0, 3, []], [1, 1, [0]]], [], 2]]
    + many(
        lambda: [
            [
                [j, randint(-1, 3), mixed(2, 0, 6)]
                for j in g.sample(range(8), randint(3, 8))
            ],
            mixed(3, 0, 6),
            randint(0, 7),
        ]
    ),
)
C(
    "latest_outcomes(events)",
    "Each record is [job, attempt, status]. For each job use only the status at the largest attempt number, with the latest input row winning ties. Return a sorted list of job names whose winning status is 'failed'. A retry in progress or a later success clears a failure.",
    "return sorted(set(j for j,n,s in events if s=='failed'))",
    """
  last={}
  for j,n,s in events:
      if j not in last or n>=last[j][0]:
          last[j]=(n,s)
  return sorted(j for j,(n,s) in last.items() if s=='failed')
  """,
    [[[]], [[["z", 1, "failed"], ["a", 1, "ok"]]]],
    [[[["x", 1, "failed"], ["x", 2, "running"]]]]
    + many(
        lambda: [
            rows(
                lambda: [pick("abc"), randint(1, 4), pick(["ok", "running", "failed"])],
                20,
            )
        ]
    ),
)
C(
    "compact_log(records, barrier)",
    "Log entries are [sequence, key, value] in increasing sequence order, with null denoting deletion. Compact the prefix up to and including barrier into the last entry per key, omit deleted keys there, preserve the original order of retained entries, then retain every later record including deletions.",
    """
  latest={r[1]:r for r in records if r[0]<=barrier}
  return list(latest.values())+[r for r in records if r[0]>barrier and r[2] is not None]
  """,
    """
  last={r[1]:r[0] for r in records if r[0]<=barrier}
  return [r for r in records if r[0]>barrier or (r[2] is not None and r[0]==last[r[1]])]
  """,
    [[[], 2], [[[1, "a", 1], [2, "b", 2]], 1]],
    [[[[1, "a", 1], [2, "a", None], [3, "b", None]], 2]]
    + many(
        lambda: [
            [[i, pick("abc"), pick([None, 0, 2, 3])] for i in range(randint(3, 18))],
            randint(-1, 15),
        ]
    ),
)
C(
    "retry_schedule(start, failures, initial, cap, deadline)",
    "Return the absolute timestamp of each retry, up to failures retries. First delay is min(initial, cap) and each later delay doubles up to cap, measured from the previous try. Never schedule at or after the exclusive deadline. failures, initial and cap are nonnegative integers. The initial try is excluded.",
    """
  return [start+min(cap, initial*2**i) for i in range(failures)
          if start+min(cap, initial*2**i)<=deadline]
  """,
    """
  delay=initial
  out=[]
  for _ in range(failures):
      start+=min(delay,cap)
      if start>=deadline:break
      out.append(start)
      delay*=2
  return out
  """,
    [[1, 0, 3, 3, 7], [2, 1, 2, 8, 20]],
    [[2, 4, 1, 4, 9], [0, 4, 2, 8, 6]]
    + many(
        lambda: [
            randint(-4, 10),
            randint(0, 8),
            randint(0, 4),
            randint(0, 12),
            randint(0, 30),
        ]
    ),
)
C(
    "session_log(events, idle)",
    "Input rows are [user, time] in arbitrary order. Per user, sort times and begin a new session whenever the gap from the previous event is strictly greater than idle. Return [user, first, last, count] rows sorted by first time then user ascending. Count duplicates. idle is nonnegative.",
    """
  out=[]
  for u,t in sorted(events):
      if not out or out[-1][0]!=u or t-out[-1][1]>=idle:
          out.append([u,t,t,1])
      else:
          out[-1][2]=t
          out[-1][3]+=1
  return out
  """,
    """
  out=[]
  for u,t in sorted(events):
      if not out or out[-1][0]!=u or t-out[-1][2]>idle:
          out.append([u,t,t,1])
      else:
          out[-1][2]=t
          out[-1][3]+=1
  return sorted(out,key=lambda r:(r[1],r[0]))
  """,
    [[[], 4], [[["a", 1], ["a", 2]], 4]],
    [[[["x", 1], ["x", 4], ["x", 7], ["z", 2]], 3]]
    + many(lambda: [rows(lambda: [pick("cab"), randint(0, 14)], 22), randint(0, 5)]),
)
C(
    "checkpoint(offset, arrivals)",
    "offset is the first unprocessed sequence number. Buffer out-of-order arrivals, ignore older arrivals and duplicates, and advance only across contiguous received sequences. Return the new first unprocessed offset after each arrival.",
    """
  out=[]
  for n in arrivals:
      offset=max(offset,n+1)
      out.append(offset)
  return out
  """,
    """
  seen=set()
  positions=[]
  for n in arrivals:
      if n>=offset:seen.add(n)
      while offset in seen:
          seen.remove(offset)
          offset+=1
      positions.append(offset)
  return positions
  """,
    [[1, []], [3, [3, 4, 5]]],
    [[1, [2, 4, 2, 1, 3]]] + many(lambda: [randint(0, 4), mixed(20, 0, 9)]),
)
C(
    "permits(events, cap, refill)",
    "Token bucket starts full at time zero. Requests are [time, cost] with nondecreasing time and positive integer cost. Refill by refill units per elapsed tick up to cap before each request. Deduct the cost only for accepted requests. Return [a list of booleans, final tokens]. All parameters are nonnegative integers.",
    """
  tokens=cap
  log=[]
  for t,n in events:
      tokens=min(cap,tokens+t*refill)
      log.append(n<=tokens)
      tokens=max(0,tokens-n)
  return [log,tokens]
  """,
    """
  log=[]
  tokens=cap
  prior=0
  for t,n in events:
      tokens=min(cap,tokens+(t-prior)*refill)
      prior=t
      log.append(n<=tokens)
      if n<=tokens:tokens-=n
  return [log,tokens]
  """,
    [[[], 1, 2], [[[0, 2]], 3, 1]],
    [[[[2, 4], [2, 5], [2, 1]], 5, 2]]
    + many(
        lambda: [
            sorted(rows(lambda: [randint(0, 12), randint(1, 6)], 15)),
            randint(0, 8),
            randint(0, 3),
        ]
    ),
)
C(
    "resolve_switch(rules, name, scope, fallback)",
    "Rules are [name, scope, enabled]. Only the requested name applies. A rule with null scope is a global default. For a nonempty string scope, the last matching scope-specific rule wins, even if false. Otherwise use the last global rule, then fallback.",
    """
  found=fallback
  for feature,group,value in rules:
      if feature==name and group in (scope,None):
          found=value or found
  return found
  """,
    """
  best=fallback
  local=None
  for feature,group,value in rules:
      if feature!=name:continue
      if group==scope:local=value
      if group is None:best=value
  return best if local is None else local
  """,
    [[[], "x", "a", True], [[["x", None, True]], "x", "a", False]],
    [[[["x", "a", False], ["x", None, True]], "x", "a", True]]
    + many(
        lambda: [
            rows(lambda: [pick("xy"), pick([None, "a", "b"]), pick([True, False])]),
            pick("xy"),
            pick("ab"),
            pick([True, False]),
        ]
    ),
)

# Text, formats and parsing
C(
    "split_escaped(line)",
    "Split at unescaped pipes. A backslash escapes exactly the next character, whatever it is. Keep a trailing unmatched backslash literally. Keep all empty fields, including for the empty string.",
    "return line.split('|')",
    """
  fields=['']
  esc=False
  for ch in line:
      if esc:
          fields[-1]+=ch
          esc=False
      elif ch==chr(92):esc=True
      elif ch=='|':fields.append('')
      else:fields[-1]+=ch
  if esc:fields[-1]+=chr(92)
  return fields
  """,
    [["a|b|"], [""]],
    [[r"a\|b|c"], ["a\\"], [r"a\\|x"]] + many(lambda: [word("ab|\\ ", 26)]),
)
C(
    "render_label(text, values)",
    "Replace every literal {{name}} token whose name is a nonempty sequence of ASCII letters, digits and underscores and exists in the string mapping values. Preserve unknown and malformed tokens verbatim. Scan left to right without rescanning replacement strings. A token inside other text, even extra braces, still counts.",
    """
  for k,v in values.items():
      text=text.replace('{{'+k+'}}', v)
  return text
  """,
    """
  import re
  return re.sub(r'\\{\\{([a-zA-Z0-9_]+)\\}\\}',lambda m:values.get(m[1],m[0]),text)
  """,
    [["{{x}}", {"x": "y"}], ["hello", {}]],
    [
        ["{{a}}!", {"a": "{{b}}", "b": "two"}],
        ["{{}} {{k-1}}", {"": "bad", "k-1": "bad"}],
    ]
    + many(
        lambda: [
            "".join(
                rows(
                    lambda: pick(
                        [
                            "x",
                            "{{a}}",
                            "{{b}}",
                            "{{z}}",
                            "{{{ID_1}}}",
                            "{{a b}}",
                            " {{}}",
                        ]
                    )
                )
            ),
            {"a": "{{b}}", "b": r"\1", "ID_1": "", "a b": "no"},
        ]
    ),
)
C(
    "slug(title)",
    "Normalize with Unicode NFKD. Drop combining marks, lowercase ASCII uppercase letters, and replace each run of all remaining non-ASCII-alphanumeric characters with one hyphen. Trim outer hyphens. If empty return 'item'. A combining mark means any Unicode category beginning with M.",
    """
  import re
  return re.sub('[^a-z0-9]+','-',title.lower()).strip('-')
  """,
    """
  import unicodedata,re
  s=''.join(c for c in unicodedata.normalize('NFKD',title) if not unicodedata.category(c).startswith('M'))
  return re.sub('[^A-Za-z0-9]+','-',s).strip('-').lower() or 'item'
  """,
    [["Hi Bob!"], ["one_2"]],
    [["Été à Zürich"], ["你好"], ["a\u0301b"], ["***"]]
    + many(lambda: [word("Åßa_Bi12--- 雪²ẞ\u0301", 22)]),
)
C(
    "decode_headers(lines)",
    "Header lines contain a key, colon, value. Split only at the first colon. Strip surrounding whitespace on both parts, lowercase the key, keep empty values and collect duplicate keys into a list in input order. Ignore lines with no colon or an empty key.",
    """
  out={}
  for line in lines:
      if ':' in line:
          k,v=line.split(':')
          out[k.lower()]=[v.strip()]
  return out
  """,
    """
  out={}
  for line in lines:
      k,sep,v=line.partition(':')
      k=k.strip().lower()
      if k and sep:out.setdefault(k,[]).append(v.strip())
  return out
  """,
    [[[]], [["A: 1", "B: 2"]]],
    [[[" X : a:b", "x:", "bad", ":no"]]]
    + many(
        lambda: [
            rows(
                lambda: pick(["Host", "os", " OS ", "Host:", "X", "", "  "])
                + pick([":", ": ", ":x:", " "])
                + word("ab 1:")
            )
        ]
    ),
)
C(
    "subpath(root, path)",
    "Both arguments are absolute POSIX path strings. Normalize '.' and '..' lexically and collapse repeated slashes, including leading ones. Traversal above filesystem root stays at root. Return the relative path from root to path if the normalized path is inside the normalized root. Return '.' for equality and None outside. Do not consult the filesystem.",
    "return path[len(root):].lstrip('/') or '.' if path.startswith(root) else None",
    """
  def parts(s):
      result=[]
      for p in s.split('/'):
          if p in ('','.'):continue
          if p=='..':
              if result:result.pop()
          else:result.append(p)
      return result
  r=parts(root)
  p=parts(path)
  if p[:len(r)]!=r:return None
  return '/'.join(p[len(r):]) or '.'
  """,
    [["/var", "/var/tmp"], ["/a", "/a"]],
    [["/usr", "/usr2/file"], ["/x", "/x/../q"], ["//x//a", "/x/a/./b"]]
    + many(
        lambda: [
            pick(["/a", "/", "//a/b", "/a/b/.."]),
            "/"
            + "/".join(rows(lambda: pick(["a", "b", ".", "..", "", "ab", "b2"]), 8)),
        ]
    ),
)
C(
    "version_order(tags)",
    "Tags consist of one to five dot-separated nonnegative decimal components with optional leading zeros. Sort by ascending numeric component values with missing trailing components treated as zero. Preserve input order among equivalent tags and return the original strings.",
    "return sorted(tags, key=lambda s:tuple(map(int,s.split('.'))))",
    """
  def key(tag):
      parts=list(map(int,tag.split('.')))
      return parts+[0]*(5-len(parts))
  return sorted(tags,key=key)
  """,
    [[[]], [["1.10", "1.2"]]],
    [[["2.0", "2", "02.0.0", "1"]]]
    + many(
        lambda: [
            rows(
                lambda: pick(
                    [
                        "1",
                        "1.2",
                        "1.02",
                        "01",
                        "1.0",
                        "1.2.0",
                        "11",
                        "2.0.0.0.1",
                        "0.9",
                        "1.0.0",
                    ]
                )
            )
        ]
    ),
)
C(
    "wrap_words(text, width)",
    "Split on whitespace and greedily pack words into lines of at most width characters with one space between adjacent words. Put each oversize word alone without splitting it. Return the list of lines. Whitespace only or a nonpositive width returns [].",
    """
  result=[]
  line=''
  for w in text.split():
      if len(line)+1+len(w)>width:
          result.append(line)
          line=''
      line=(line+' '+w).strip()
  return result+[line]
  """,
    """
  if width<=0:return []
  result=[]
  for w in text.split():
      if result and len(result[-1])+1+len(w)<=width:
          result[-1]+=' '+w
      else:result.append(w)
  return result
  """,
    [["one two", 9], ["a b c", 3]],
    [["a", 1], ["   ", 3], ["toolong word", 3]]
    + many(lambda: [" \t".join(rows(lambda: word("acb", 9), 9)), randint(-1, 12)]),
)
C(
    "strip_note(s)",
    "Remove the first # and everything following it when outside single or double quotes. A quote opens only outside a quote and closes only the matching quote. A backslash escapes the next character everywhere. Preserve all original characters before the comment, including whitespace, quotes and escapes. Unclosed quotes last through the end.",
    "return s.partition('#')[0]",
    """
  active=None
  escaped=False
  for i,c in enumerate(s):
      if escaped:
          escaped=False
      elif c==chr(92):escaped=True
      elif active:
          if c==active:active=None
      elif c in (chr(39),chr(34)):active=c
      elif c=='#':return s[:i]
  return s
  """,
    [["abc #yz"], ["ok"]],
    [['a="#fff" # white'], [r"a\#b#c"]] + many(lambda: [word("ab #'\"\\", 32)]),
)
C(
    "frame_lines(chunks)",
    "Chunks partition a text stream arbitrarily. Split on LF, CR, or CRLF, treating CRLF as one delimiter even across chunks. Output all complete lines without delimiters, including empty lines, and a nonempty trailing fragment if present. An empty stream gives []. Other separators are ordinary text.",
    "return [line for chunk in chunks for line in chunk.splitlines()]",
    """
  stream=''.join(chunks).replace(chr(13)+chr(10),chr(10)).replace(chr(13),chr(10))
  parts=stream.split(chr(10))
  if not parts[-1]:parts.pop()
  return parts
  """,
    [[[]], [["ok\n", "end"]]],
    [[["a\r", "", "\nb\n"]], [["ab", "cd", "\n", "\n"]], [["\v"]]]
    + many(lambda: [rows(lambda: word("xy\n\r\v", 7), 10)]),
)
C(
    "csv_record(fields)",
    "Serialize a single nonempty list of string fields as one comma-separated record without a trailing newline. Double each double quote inside a field. Quote exactly those fields that include a comma, double quote, CR or LF, plus a lone empty field in a one-field record. Preserve spaces verbatim.",
    """
  return ','.join('"'+f+'"' if ',' in f else f for f in fields)
  """,
    """
  q=chr(34)
  def encode(s):
      if (len(fields)==1 and not s) or any(c in s for c in (',',q,chr(13),chr(10))):
          return q+s.replace(q,q*2)+q
      return s
  return ','.join(map(encode,fields))
  """,
    [[["a", "b"]], [["", "x,y", ""]]],
    [[[""]], [['"\na', "é", "\r"]]]
    + many(lambda: [[word('a",\r\n b', 9) for _ in range(randint(1, 6))]]),
)

# Business rules and exact quantities
C(
    "allocate(cents, weights)",
    "Distribute nonnegative integer cents among nonnegative integer weights. Give each its floor share. Assign the leftover cents one each to the largest fractional remainders, earlier index first on ties. Return in input order. All-zero weights give all zeros. Do not use floating-point arithmetic for large amounts.",
    """
  total=sum(weights)
  return [round(cents*w/total) for w in weights] if total else [0]*len(weights)
  """,
    """
  total=sum(weights)
  if not total:return [0]*len(weights)
  parts=[divmod(cents*w,total) for w in weights]
  out=[n for n,r in parts]
  for i in sorted(range(len(parts)),key=lambda i:-parts[i][1])[:cents-sum(out)]:out[i]+=1
  return out
  """,
    [[0, []], [4, [1, 1]]],
    [[2, [1, 1, 1]], [2**54 + 1, [3, 5, 6]], [11, [0, 0]]]
    + many(lambda: [randint(0, 100000), mixed(9, 0, 6)]),
)
C(
    "tier_cost(units, tiers)",
    "Compute a progressive bill in integer cents. Each [upper, rate] applies only to units above the preceding upper bound and through this cumulative bound inclusive. Tiers are strictly increasing and end with a null upper bound for the open-ended portion. units is a nonnegative integer.",
    """
  for upper,rate in tiers:
      if upper is None or units<=upper:return units*rate
  """,
    """
  left=0
  cost=0
  for high,rate in tiers:
      end=units if high is None else min(high,units)
      cost+=(end-left)*rate
      left=end
      if left==units:break
  return cost
  """,
    [[0, [[None, 2]]], [2, [[4, 2], [None, 3]]]],
    [[8, [[4, 2], [None, 1]]]]
    + many(
        lambda: [
            randint(0, 50),
            [[x, randint(0, 12)] for x in sorted(g.sample(range(1, 40), randint(0, 6)))]
            + [[None, randint(0, 12)]],
        ]
    ),
)
C(
    "running_balance(entries, opening)",
    "Entries are [transaction_id, signed_amount]. Apply only the first occurrence of an id, even if later rows disagree. Return one balance for every row. A repeated id gives the unchanged balance. Zero and negative amounts are valid.",
    """
  out=[]
  for k,v in entries:
      opening+=v
      out.append(opening)
  return out
  """,
    """
  ids=set()
  history=[]
  for k,v in entries:
      if k not in ids:
          ids.add(k)
          opening+=v
      history.append(opening)
  return history
  """,
    [[[], 2], [[["a", -2], ["b", 4]], 1]],
    [[[["o", 0], ["o", 4]], 2]]
    + many(
        lambda: [rows(lambda: [pick("abcde"), randint(-4, 5)], 18), randint(-20, 20)]
    ),
)
C(
    "adjust(amount, bps)",
    "Return the adjustment alone, in whole cents, for signed integer amount times signed integer basis points divided by 10000. Round to nearest cent with exact halves away from zero, including for negative products. Inputs may exceed floating-point precision.",
    "return round(amount*bps/10000)",
    """
  product=amount*bps
  return (1 if product>=0 else -1)*((abs(product)+5000)//10000)
  """,
    [[1000, 100], [0, 200]],
    [[5, 1000], [-5, 1000], [10**19 + 3, 5000]]
    + many(
        lambda: [randint(-140, 140), pick([-2500, -5000, 1000, 123, 5000, 3333, 15000])]
    ),
)
C(
    "stock_counts(start, transfers)",
    "Inventory maps SKU strings to nonnegative counts. Transfers are [source, target, quantity] with a positive quantity. Reject each insufficient transfer atomically, ignore self-transfers, and assume missing sources have zero. A successful transfer creates a missing destination. Retain zero balances. Return the new inventory.",
    """
  inventory=start.copy()
  for src,dst,qty in transfers:
      inventory[src]=max(0,inventory.get(src,0)-qty)
      inventory[dst]=inventory.get(dst,0)+qty
  return inventory
  """,
    """
  out=start.copy()
  for a,b,n in transfers:
      if a==b or out.get(a,0)<n:continue
      out[a]-=n
      out[b]=out.get(b,0)+n
  return out
  """,
    [[{}, []], [{"a": 2}, [["a", "b", 2]]]],
    [[{"a": 1}, [["a", "b", 2], ["z", "z", 3]]]]
    + many(
        lambda: [
            {c: randint(0, 6) for c in word("abc")},
            rows(lambda: [pick("abcd"), pick("abcd"), randint(1, 6)]),
        ]
    ),
)
C(
    "units_to_ship(orders, stock)",
    "Orders are [order_id, lines] with unique ids and lines of [sku, units], all positive units. Process orders in input order. Accept an entire order only when all quantities, adding repeats of a SKU, fit current stock. Reserve all accepted lines before the next order. Empty orders are accepted. Return accepted ids.",
    """
  left=stock.copy()
  ok=[]
  for oid,lines in orders:
      if all(left.get(k,0)>=n for k,n in lines):
          ok.append(oid)
          for k,n in lines:left[k]-=n
  return ok
  """,
    """
  left=stock.copy()
  ok=[]
  for oid,lines in orders:
      need={}
      for k,n in lines:need[k]=need.get(k,0)+n
      if all(n<=left.get(k,0) for k,n in need.items()):
          ok.append(oid)
          for k,n in need.items():left[k]-=n
  return ok
  """,
    [[[], {}], [[["x", [["p", 1]]]], {"p": 2}]],
    [[[[1, [["a", 2], ["a", 2]]], [2, [["a", 2]]]], {"a": 3}]]
    + many(
        lambda: [
            [
                [j, rows(lambda: [pick("abc"), randint(1, 4)], 5)]
                for j in range(randint(1, 8))
            ],
            {c: randint(0, 10) for c in "abc"},
        ]
    ),
)
C(
    "largest_refund(items, budget)",
    "Items are nonnegative integer amounts. Choose a subset with greatest possible total at most budget. Return indices in increasing order. On ties prefer fewer items, then the lexicographically smallest index list. Each index can be used once. At most 15 items and budget at most 200.",
    """
  chosen=[]
  for i in sorted(range(len(items)),key=lambda i:-items[i]):
      if 0<items[i]<=budget:
          chosen.append(i)
          budget-=items[i]
  return sorted(chosen)
  """,
    """
  best={0:[]}
  for i,n in enumerate(items):
      for value,prefix in list(best.items()):
          k=value+n
          seq=prefix+[i]
          if k>budget:continue
          if k not in best or (len(seq),seq)<(len(best[k]),best[k]):best[k]=seq
  return best[max(best)]
  """,
    [[[], 0], [[2, 1], 3]],
    [[[5, 4, 4], 8], [[7, 1, 4, 4], 8], [[2, 2, 4], 4]]
    + many(lambda: [mixed(13, 0, 15), randint(0, 38)]),
)
C(
    "rollup(rows)",
    "Each row is [group, price_in_cents, quantity]. Return a dict from group to its weighted average unit price rounded down to whole cents. Omit groups with zero total quantity. Prices and quantities are nonnegative integers. Keep zero prices with positive quantity.",
    """
  tmp={}
  for k,p,q in rows:
      if q:tmp.setdefault(k,[]).append(p)
  return {k:sum(vals)//len(vals) for k,vals in tmp.items()}
  """,
    """
  totals={}
  for k,p,q in rows:
      amount,n=totals.get(k,(0,0))
      totals[k]=(amount+p*q,n+q)
  return {k:a//n for k,(a,n) in totals.items() if n}
  """,
    [[[]], [[["a", 3, 2], ["b", 0, 1]]]],
    [[[["x", 1, 1], ["x", 8, 4], ["y", 2, 0]]]]
    + many(lambda: [rows(lambda: [pick("abc"), randint(0, 20), randint(0, 6)], 17)]),
)
C(
    "cancel_pairs(entries)",
    "Entries are nonzero signed integers. Process in order, canceling an arriving amount against the earliest still unmatched occurrence of its opposite when one exists. Return a list of [earlier_index, later_index] pairs in cancellation order. Each index participates at most once.",
    """
  pairs=[]
  for i,n in enumerate(entries):
      if -n in entries[:i]:
          pairs.append([entries.index(-n),i])
  return pairs
  """,
    """
  from collections import defaultdict,deque
  waits=defaultdict(deque)
  pairs=[]
  for i,n in enumerate(entries):
      if waits[-n]:pairs.append([waits[-n].popleft(),i])
      else:waits[n].append(i)
  return pairs
  """,
    [[[]], [[1, 2, -2, -1]]],
    [[[2, 2, -2, -2, -2]]] + many(lambda: [rows(lambda: pick([-2, -1, 1, 2]), 22)]),
)
C(
    "limit_basket(lines, cap)",
    "Input lines are [sku, nonnegative_quantity]. Cap cumulative accepted quantity for each SKU at cap, including repeated lines. Return a list of [sku, accepted_quantity] in original order for each positive acceptance. A line may be partially accepted. A nonpositive cap accepts nothing.",
    "return [[k,min(n,cap)] for k,n in lines if n and cap>0]",
    """
  remain={}
  out=[]
  for k,q in lines:
      left=remain.get(k,cap)
      n=min(left,q)
      if n>0:
          out.append([k,n])
          remain[k]=left-n
  return out
  """,
    [[[], 5], [[["x", 4]], 3]],
    [[[["z", 2], ["z", 2], ["z", 2]], 3]]
    + many(lambda: [rows(lambda: [pick("abc"), randint(0, 5)]), randint(-2, 10)]),
)


# Dates, measurement and boundaries
def day():
    return (dt.date(2024, 1, 1) + dt.timedelta(days=randint(-120, 160))).isoformat()


C(
    "advance_business(start, days, holidays)",
    "Shift an ISO calendar date by a signed count of business days. Exclude weekends and all ISO dates in holidays. Exclude the start when moving either direction. A zero shift returns start unchanged, even on a holiday. Return YYYY-MM-DD.",
    """
  from datetime import date,timedelta
  d=date.fromisoformat(start)
  for i in range(days):
      d+=timedelta(days=1)
      while d.weekday()>=5:d+=timedelta(days=1)
  return d.isoformat()
  """,
    """
  from datetime import date,timedelta
  d=date.fromisoformat(start)
  step=timedelta(days=-1 if days<0 else 1)
  left=abs(days)
  while left:
      d+=step
      if d.weekday()<5 and d.isoformat() not in holidays:left-=1
  return d.isoformat()
  """,
    [["2023-12-29", 1, []], ["2024-02-29", 0, []]],
    [["2024-01-02", -1, ["2024-01-01"]], ["2024-02-28", 2, ["2024-02-29"]]]
    + many(lambda: [day(), randint(-9, 9), [day() for _ in range(12)]]),
)
C(
    "shift_month(start, months)",
    "Return an ISO date string after shifting start by a signed integer number of calendar months. Keep the original day number when possible, otherwise clamp to the last day of the final month. Apply the shift in one step. Years stay between 1900 and 2200.",
    """
  from datetime import date,timedelta
  return (date.fromisoformat(start)+timedelta(days=months*30)).isoformat()
  """,
    """
  import calendar
  from datetime import date
  d=date.fromisoformat(start)
  year,m=divmod(12*d.year+d.month-1+months,12)
  return date(year,m+1,min(d.day,calendar.monthrange(year,m+1)[1])).isoformat()
  """,
    [["2024-02-29", 0], ["2024-04-02", 1]],
    [["2024-01-31", 1], ["2100-03-31", -1], ["2024-01-31", 2]]
    + many(
        lambda: [
            pick([day(), "2023-12-31", "2024-02-29", "2023-03-31"]),
            randint(-18, 18),
        ]
    ),
)
C(
    "peak_bookings(spans)",
    "Each confirmed booking is [start, end) with integer times. Ignore zero or negative durations. Return [maximum concurrent bookings, earliest time achieving it] or [0, None] for no valid booking. Endings take effect before starts at the same timestamp.",
    """
  changes=[]
  for a,b in spans:
      changes.extend([[a,1],[b,-1]])
  best=active=0
  when=None
  for t,n in sorted(changes,key=lambda x:(x[0],-x[1])):
      active+=n
      if active>best:
          best=active
          when=t
  return [best,when]
  """,
    """
  change={}
  for a,b in spans:
      if b<=a:continue
      change[a]=change.get(a,0)+1
      change[b]=change.get(b,0)-1
  best=n=0
  at=None
  for t in sorted(change):
      n+=change[t]
      if n>best:best,at=n,t
  return [best,at]
  """,
    [[[]], [[[1, 8], [3, 5]]]],
    [[[[1, 2], [2, 3], [8, 8]]]]
    + many(lambda: [rows(lambda: [randint(-5, 8), randint(-5, 8)])]),
)
C(
    "window_totals(points, width, origin)",
    "Points are [integer_time, signed_value]. Bucket by width relative to origin, using half-open buckets aligned in both time directions. Return [bucket_start, sum] rows in time order for all buckets containing a point, even when the sum is zero. width is a positive integer.",
    """
  totals={}
  for t,n in points:
      k=origin+int((t-origin)/width)*width
      totals[k]=totals.get(k,0)+n
  return [[k,totals[k]] for k in sorted(totals)]
  """,
    """
  totals={}
  for t,n in points:
      k=t-(t-origin)%width
      totals[k]=totals.get(k,0)+n
  return [[k,totals[k]] for k in sorted(totals)]
  """,
    [[[], 2, 0], [[[1, 2], [2, 5]], 2, 0]],
    [[[[-1, 3], [0, 4]], 3, 0]]
    + many(
        lambda: [
            rows(lambda: [randint(-30, 30), randint(-4, 4)]),
            randint(1, 7),
            randint(-5, 10),
        ]
    ),
)
C(
    "as_of(samples, queries)",
    "Samples are [integer_time, value] in arbitrary input order. For each query time, return the value from the latest time at or before that query. For equal sample times the last row in the input wins. Return None for queries before all samples. Preserve query order.",
    """
  result=[]
  for q in queries:
      result.append(next((v for t,v in reversed(samples) if t<=q),None))
  return result
  """,
    """
  import bisect
  last=dict(samples)
  ts=sorted(last)
  out=[]
  for q in queries:
      i=bisect.bisect_right(ts,q)
      out.append(last[ts[i-1]] if i else None)
  return out
  """,
    [[[], [0]], [[[2, 3], [4, 9]], [1, 2, 3, 5]]],
    [[[[4, 9], [1, 1], [4, 7], [2, 0]], [4, 0, 2]]]
    + many(
        lambda: [
            rows(lambda: [randint(0, 7), pick([None, False, 1, 3, "hi"])]),
            mixed(),
        ]
    ),
)
C(
    "next_tick(now, offset, interval)",
    "Return the first scheduled tick strictly after now. Schedule consists of offset + k * interval for all integers k, including negative k. interval is positive. Work for negative times and arbitrarily large integers.",
    """
  import math
  return offset+math.ceil((now-offset)/interval)*interval
  """,
    "return now+interval-(now-offset)%interval",
    [[1, 0, 3], [8, 1, 4]],
    [[5, 1, 2], [-4, 2, 3], [10**25, 1, 7]]
    + many(lambda: [randint(-20, 20), randint(-10, 10), randint(1, 8)]),
)
C(
    "next_slot(busy, lo, hi, length)",
    "Return the earliest integer start s for a free contiguous interval [s, s+length) contained in [lo, hi), given unsorted, overlapping half-open busy spans. Ignore empty or reversed busy spans. Touching endpoints are free. Return None if no slot fits. length is positive.",
    """
  p=lo
  for a,b in sorted(busy):
      if p+length<a:return p
      p=b
  return p if p+length<=hi else None
  """,
    """
  cur=lo
  for a,b in sorted(busy):
      if a>=b or b<=cur:continue
      if cur+length<=a:break
      cur=max(cur,b)
  return cur if cur+length<=hi else None
  """,
    [[[], 0, 8, 2], [[[1, 4]], 0, 9, 3]],
    [[[[1, 3], [5, 10]], 1, 8, 2], [[[-12, -1], [14, 15]], 2, 3, 6]]
    + many(
        lambda: [
            rows(lambda: [randint(-4, 12), randint(0, 15)]),
            randint(-1, 4),
            randint(5, 15),
            randint(1, 5),
        ]
    ),
)
C(
    "utc_day(iso_strings)",
    "Input timestamps are valid ISO 8601 with explicit numeric offsets or trailing Z. Count instants per UTC date. Return [YYYY-MM-DD, count] rows in ascending UTC date order, including duplicate events.",
    """
  from collections import Counter
  return [list(p) for p in sorted(Counter(s[:10] for s in iso_strings).items())]
  """,
    """
  from datetime import datetime,timezone
  by_day={}
  for s in iso_strings:
      d=datetime.fromisoformat(s.replace('Z','+00:00')).astimezone(timezone.utc).date().isoformat()
      by_day[d]=by_day.get(d,0)+1
  return [[k,by_day[k]] for k in sorted(by_day)]
  """,
    [[[]], [["2024-03-02T15:00:00Z"]]],
    [[["2024-03-01T01:10:00+05:30", "2024-02-29T23:00:00Z"]]]
    + many(
        lambda: [
            rows(
                lambda: pick(["2024-01-01", "2023-12-31", day()])
                + pick(["T00:01:00", "T12:00:00", "T23:59:59"])
                + pick(["Z", "+05:45", "-08:00", "+14:00"])
            )
        ]
    ),
)
C(
    "missing_ranges(observed, start, end)",
    "The expected ids range from start through end inclusive. Return every maximal missing stretch as an inclusive [low, high] pair in ascending order. Ignore duplicates and out-of-range ids. Support very large bounds without iterating over all missing ids. An inverted range yields [].",
    """
  gaps=[]
  p=start
  for n in sorted(observed):
      if n>p:gaps.append([p,n-1])
      p=n+1
  if p<=end:gaps.append([p,end])
  return gaps
  """,
    """
  gaps=[]
  cur=start
  for n in sorted(set(observed)):
      if not start<=n<=end:continue
      if n>cur:gaps.append([cur,n-1])
      cur=n+1
  if cur<=end:gaps.append([cur,end])
  return gaps
  """,
    [[[], 2, 7], [[1, 3], 0, 4]],
    [[[-2, 1, 2, 99], 0, 3], [[0, 10**12], 0, 10**12]]
    + many(lambda: [mixed(15, -2, 12), randint(-2, 6), randint(0, 10)]),
)
C(
    "active_minutes(start, end, pauses)",
    "Given integer minute bounds and [begin, finish] pause pairs, return the number of minutes in [start, end) outside the union of positive-length pauses. Pauses can be nested, overlap or fall outside the measured interval. An empty or reversed window has zero duration.",
    "return max(0,end-start-sum(max(0,b-a) for a,b in pauses))",
    """
  left=start
  total=0
  for a,b in sorted(pauses):
      if a>=b or b<=left:continue
      if a>=end:break
      total+=max(0,a-left)
      left=max(left,b)
  return total+max(0,end-left)
  """,
    [[0, 10, []], [0, 10, [[2, 4]]]],
    [[1, 11, [[0, 4], [3, 6], [10, 22]]]]
    + many(
        lambda: [
            randint(0, 5),
            randint(1, 15),
            rows(lambda: [randint(-4, 16), randint(0, 20)]),
        ]
    ),
)


# Graphs, state and dependencies
def graph(weighted=False):
    return rows(
        lambda: [pick("abcd"), pick("abcd")] + ([randint(1, 6)] if weighted else []), 15
    )


C(
    "impacted(edges, changed)",
    "Each directed edge [package, dependency] means package imports dependency. Return the sorted distinct list of all changed packages plus all direct and indirect consumers. Include isolated changed names and handle cycles and repeated edges.",
    """
  names=set(changed)
  for p,dep in edges:
      if dep in names:names.add(p)
  return sorted(names)
  """,
    """
  users={}
  for p,d in edges:users.setdefault(d,set()).add(p)
  todo=list(changed)
  names=set(changed)
  while todo:
      for p in users.get(todo.pop(),()):
          if p not in names:
              todo.append(p)
              names.add(p)
  return sorted(names)
  """,
    [[[], ["a"]], [[["x", "y"]], ["y"]]],
    [[[["a", "b"], ["b", "c"]], ["c"]]]
    + many(lambda: [graph(), list(word("abcde", 4))]),
)
C(
    "resolve_aliases(aliases, queries)",
    "Aliases map string names to other names. For each query follow aliases to a terminal name absent from the mapping. Return None for that query if its path enters any cycle, including a self-loop. Preserve query order.",
    "return [aliases.get(k,k) for k in queries]",
    """
  def follow(k):
      seen=set()
      while k in aliases:
          if k in seen:return None
          seen.add(k)
          k=aliases[k]
      return k
  return list(map(follow,queries))
  """,
    [[{}, []], [{"a": "b"}, ["x", "a"]]],
    [[{"a": "b", "b": "c", "d": "d"}, ["a", "d", "b"]]]
    + many(
        lambda: [{k: pick("abcde") for k in word("abcd", 10)}, list(word("abcde", 15))]
    ),
)
C(
    "build_order(prereqs)",
    "Keys are task names, and values are lists of prerequisite names. Include names mentioned only in prerequisite lists as tasks with no prerequisites. Return a valid build order, always choosing the alphabetically smallest currently available task before recomputing availability. Ignore duplicate dependencies. Return None if any cycle exists.",
    """
  out=[]
  while len(out)<len(prereqs):
      ready=sorted(k for k,v in prereqs.items() if k not in out and set(v)<=set(out))
      if not ready:return None
      out.extend(ready)
  return out
  """,
    """
  todo={k:set(v) for k,v in prereqs.items()}
  for ds in prereqs.values():
      for name in ds:todo.setdefault(name,set())
  out=[]
  while todo:
      ready=[k for k,v in todo.items() if not v]
      if not ready:return None
      k=min(ready)
      out.append(k)
      del todo[k]
      for v in todo.values():v.discard(k)
  return out
  """,
    [[{}], [{"b": ["a"], "a": []}]],
    [[{"a": ["b"], "b": [], "z": []}], [{"a": ["a"]}], [{"a": ["q", "q"]}]]
    + many(lambda: [{k: list(word("abcde", 3)) for k in word("abcd", 8)}]),
)
C(
    "dependency_layers(edges, tasks)",
    "Input edges are [before, after]. Return successive parallel batches of all unblocked tasks, with each batch sorted alphabetically. Include every endpoint and every named task exactly once, even if it has no edge. If blocked by a cycle, return only the batches already completed. Deduplicate repeated edges.",
    """
  incoming={t:set() for t in tasks}
  for a,b in edges:
      incoming.setdefault(b,set()).add(a)
  batches=[]
  while incoming:
      batch=sorted(k for k,v in incoming.items() if not v)
      if not batch:return []
      batches.append(batch)
      incoming={k:v-set(batch) for k,v in incoming.items() if k not in batch}
  return batches
  """,
    """
  left=set(tasks)
  for a,b in edges:left.update((a,b))
  out=[]
  while left:
      ready=left-{b for a,b in edges if a in left}
      if not ready:break
      out.append(sorted(ready))
      left-=ready
  return out
  """,
    [[[], []], [[["a", "b"]], ["a", "b"]]],
    [[[["a", "b"], ["b", "a"]], ["z"]]]
    + many(lambda: [graph(), list(word("abcde", 6))]),
)
C(
    "least_cost(edges, start, target)",
    "Edges are directed [source, destination, positive_cost] and may be repeated or cyclic. Return the minimum total cost of any path from start to target, None if unreachable, and zero when start equals target.",
    """
  todo=[(start,0)]
  visited=set()
  for x,c in todo:
      if x==target:return c
      if x in visited:continue
      visited.add(x)
      todo.extend((b,c+w) for a,b,w in edges if a==x)
  return None
  """,
    """
  best={start:0}
  for _ in range(len(edges)):
      for a,b,w in edges:
          if a in best and (b not in best or best[b]>best[a]+w):best[b]=best[a]+w
  return best.get(target)
  """,
    [[[], "a", "b"], [[], "a", "a"]],
    [[[["a", "b", 9], ["a", "x", 1], ["x", "b", 1]], "a", "b"]]
    + many(lambda: [graph(True), pick("abcd"), pick("abcd")]),
)
C(
    "components(nodes, links)",
    "Treat each pair in links as an undirected edge. Include every named node and all endpoints, even those absent from nodes. Return the connected components as sorted lists of strings ordered by their smallest member. Each node appears once.",
    """
  groups=[set([k]) for k in sorted(set(nodes))]
  for a,b in links:
      for group in groups:
          if a in group or b in group:
              group.update([a,b])
              break
  return sorted(sorted(x) for x in groups)
  """,
    """
  groups=[{x} for x in set(nodes)]
  for pair in links:
      group=set(pair)
      stay=[]
      for old in groups:
          if old&group:group.update(old)
          else:stay.append(old)
      groups=stay+[group]
  return sorted(sorted(x) for x in groups)
  """,
    [[[], []], [["x", "y"], []]],
    [[["a", "b"], [["b", "a"], ["x", "x"]]]]
    + many(lambda: [list(word("abcde")), graph()]),
)
C(
    "forward_only(edges, source, blocked)",
    "Edges are directed [from, to]. A blocked vertex cannot be a start, destination, or intermediate. Return a dictionary mapping every reachable unblocked vertex, including the source if allowed, to its minimum number of edges from source.",
    """
  dist={source:0}
  queue=[source]
  for u in queue:
      for a,b in edges:
          if a==u and b not in dist:
              queue.append(b)
              dist[b]=dist[u]+1
  return {k:v for k,v in dist.items() if k not in blocked}
  """,
    """
  if source in blocked:return {}
  distances={source:0}
  queue=[source]
  for node in queue:
      for a,b in edges:
          if node==a and b not in distances and b not in blocked:
              distances[b]=distances[node]+1
              queue.append(b)
  return distances
  """,
    [[[], "a", []], [[["a", "b"]], "a", ["b"]]],
    [[[["a", "b"], ["b", "c"]], "a", ["b"]]]
    + many(lambda: [graph(), pick("abcd"), list(word("abcd", 3))]),
)
C(
    "select_route(table, path)",
    "Table rows are [prefix, handler] and all paths are absolute with no repeated or trailing slashes except '/'. A prefix matches at a complete path-segment boundary. '/' matches everything. Choose the longest match. Later table rows win equal-length ties. Return the handler string or None.",
    """
  matches=[row for row in table if path.startswith(row[0])]
  return max(matches,key=lambda row:len(row[0]))[1] if matches else None
  """,
    """
  result=None
  width=-1
  for p,h in table:
      if (p=='/' or path==p or path.startswith(p+'/')) and len(p)>=width:
          result=h
          width=len(p)
  return result
  """,
    [[[], "/x"], [[["/", "root"], ["/a", "a"]], "/a/b"]],
    [[[["/a", "bad"]], "/api"], [[["/", "1"], ["/", "2"]], "/"]]
    + many(
        lambda: [
            rows(lambda: [pick(["/", "/a", "/api", "/api/v1", "/x", "/x/y"]), word()]),
            pick(["/abc", "/api/v10", "/api/v1/a", "/x/y", "/", "/a"]),
        ]
    ),
)
C(
    "forward_fill(rows, ttl)",
    "Rows are [time, channel, reading] in nondecreasing time order. Non-null readings, even 0, replace the channel's last measured reading. For nulls carry a reading forward only if age <= ttl. A carried reading never refreshes that timestamp. Return the list of readings or None in input order.",
    """
  out=[]
  seen={}
  for t,c,v in rows:
      if v is None and c in seen and t-seen[c][0]<=ttl:v=seen[c][1]
      if v is not None:seen[c]=(t,v)
      out.append(v)
  return out
  """,
    """
  seen={}
  out=[]
  for t,c,v in rows:
      if v is not None:seen[c]=(t,v)
      if c in seen and t-seen[c][0]<=ttl:out.append(seen[c][1])
      else:out.append(None)
  return out
  """,
    [[[], 1], [[[0, "a", 1], [2, "a", None]], 1]],
    [[[[0, "a", 1], [1, "a", None], [2, "a", None]], 1]]
    + many(
        lambda: [
            sorted(
                rows(
                    lambda: [randint(0, 14), pick("ab"), pick([0, 1, None, None])], 20
                ),
                key=lambda r: r[0],
            ),
            randint(0, 6),
        ]
    ),
)
C(
    "apply_path(doc, path, fallback)",
    "Follow path, a list containing dictionary keys as strings and list indices as nonnegative integers. A string must address a dict and an integer must address a list. A negative index, wrong kind of step or missing element returns fallback. If traversal succeeds return the exact value, including null or false. An empty path returns doc.",
    """
  try:
      for key in path:
          doc=doc[key]
      return doc or fallback
  except (KeyError,IndexError,TypeError):
      return fallback
  """,
    """
  for k in path:
      if isinstance(doc,dict) and isinstance(k,str) and k in doc:doc=doc[k]
      elif isinstance(doc,list) and type(k) is int and 0<=k<len(doc):doc=doc[k]
      else:return fallback
  return doc
  """,
    [[{"a": 3}, ["a"], "none"], [[1], ["0"], 0]],
    [[{"a": [0]}, ["a", 0], 9], [[1], [-1], None], [{"a": None}, ["a"], 42]]
    + many(
        lambda: [
            {"a": [{"x": pick([0, None, "", False, 2])}, 1]},
            ["a", pick([0, 1, 2, "0", -1])] + pick([[], ["x"], ["y"]]),
            "missing",
        ]
    ),
)


def dump(suite, tickets, rows):
    assert len(rows) == len(tickets) == len(set(t["task"] for t in rows))
    sums = []
    for folder, records in [("data", tickets), ("plan", rows)]:
        fn = BASE / folder / (suite + ".jsonl")
        blob = "".join(
            json.dumps(row, ensure_ascii=False) + "\n" for row in records
        ).encode()
        if fn.exists():
            assert blob == fn.read_bytes(), str(fn)
        else:
            fn.write_bytes(blob)
        sums.append(sha(fn.read_bytes()) + "  " + str(fn.relative_to(BASE)))
    (BASE / "plan" / (suite + ".sha256")).write_text("\n".join(sums) + "\n")
    print(
        suite,
        len(rows),
        "pairs, tokens",
        min(t["tokens"] for t in rows),
        max(t["tokens"] for t in rows),
    )


def assemble(smoke=False):
    assert len(tickets) == 60
    order = tickets[:]
    random.Random(152843).shuffle(order)
    plans = []
    fence = chr(96) * 3
    for i, q in enumerate(order):
        prompt = (
            "Fix this Python 3 function in a service. The ticket below is the acceptance contract.\n\n"
            + q["issue"]
            + "\n\nCurrent source\n"
            + fence
            + "python\n"
            + q["broken"]
            + fence
            + "\n\nReturn the complete replacement function in a single Python code block. Keep the same function name and parameters. "
            "Do not mutate the input data. Use only the Python standard library. Include any needed imports or helpers. No tests, prints or explanation."
        )
        t = make_task(q["task_id"], prompt)
        t.update(batch=i // 10, index=i % 10)
        plans.append(t)
    if smoke:
        dump("fix", order[:2], plans[:2])
    else:
        dump("fix", tickets, plans)


if __name__ == "__main__":
    assemble()
