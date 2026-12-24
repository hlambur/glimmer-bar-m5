"""In-memory exact edit tickets with explicit expected values, no model-generated tests."""

import random
import textwrap

from maintain import dump
from prepare import make_task

problems = []


def E(sig, issue, bad, good, *tests):
    name = sig.partition("(")[0]

    def wrap(body):
        return (
            "function "
            + sig
            + " {\n"
            + textwrap.indent(textwrap.dedent(body).strip(), "  ")
            + "\n}\n"
        )

    assert len(tests) >= 4
    problems.append(
        dict(
            task_id="Edit/" + name,
            entry_point=name,
            ticket=issue,
            broken=wrap(bad),
            fixed=wrap(good),
            cases=list(tests),
        )
    )


# Defaults and the data model
E(
    "display(user)",
    "Keep any explicitly supplied displayName, even false, zero or the empty string. When absent or null, use name, then 'guest' if name is also missing or null. The user itself may be null.",
    "return user.displayName || user.name || 'guest';",
    "return user?.displayName ?? user?.name ?? 'guest';",
    [[{"name": "Al"}], "Al"],
    [[{"displayName": False, "name": "Y"}], False],
    [[{"displayName": ""}], ""],
    [[{"name": 0}], 0],
    [[None], "guest"],
    [[{"displayName": None}], "guest"],
)
E(
    "readFlag(prefs, key, fallback)",
    "Return an own property of prefs even if its value is null or false. For absent keys return fallback, including names of inherited properties. prefs may be null.",
    "return prefs && prefs[key] || fallback;",
    "return prefs !== null && Object.prototype.hasOwnProperty.call(prefs, key) ? prefs[key] : fallback;",
    [[{}, "key", 1], 1],
    [[{"x": None}, "x", 1], None],
    [[{}, "toString", "no"], "no"],
    [[None, "k", False], False],
    [[{"hasOwnProperty": 0}, "hasOwnProperty", 1], 0],
)
E(
    "nextCount(raw)",
    "Return the next integer after the input. Accept safe integers or strings made entirely of ASCII digits with optional outer whitespace, no signs on strings. The result must also be a safe integer. Return null for any other input.",
    "return parseInt(raw, 10) + 1;",
    """
  let n = raw;
  if (typeof raw === 'string' && /^[0-9]+$/.test(raw.trim())) n = Number(raw.trim());
  return Number.isSafeInteger(n) && Number.isSafeInteger(n+1) ? n+1 : null;
  """,
    [[" 09 "], 10],
    [["7items"], None],
    [[""], None],
    [[False], None],
    [[-2], -1],
    [[9007199254740991], None],
    [["-2"], None],
    [[1.5], None],
)
E(
    "applyOverrides(base, patch)",
    "Return a new shallow copy of base with keys from patch. Null deletes the key. Every other value, including false, 0 and the empty string, must overwrite the original. Keep unrelated entries.",
    """
  const out = {...base};
  for (const [key,val] of Object.entries(patch)) {
    if (val) out[key] = val;
  }
  return out;
  """,
    """
  const out = {...base};
  for (const [key,val] of Object.entries(patch)) {
    if (val === null) delete out[key];
    else out[key] = val;
  }
  return out;
  """,
    [[{"x": 1}, {"x": 3}], {"x": 3}],
    [[{"x": 1, "a": 4}, {"x": None, "b": 0}], {"a": 4, "b": 0}],
    [[{}, {"k": "", "x": False}], {"k": "", "x": False}],
    [[{}, {}], {}],
)
E(
    "keepValues(items)",
    "Drop nulls and blank strings after trimming. Trim the remaining strings and leave numbers and booleans unchanged. Return a list preserving order.",
    "return items.filter(Boolean);",
    """
  return items.map(x=>typeof x==='string' ? x.trim() : x)
              .filter(x=>x!==null && x!=='');
  """,
    [[["a", None]], ["a"]],
    [[[0, False, " ", None, " X  "]], [0, False, "X"]],
    [[[]], []],
    [[["0", "", 1, " a b "]], ["0", 1, "a b"]],
)
E(
    "kindOf(x)",
    "Classify null as 'missing', arrays as 'array', other objects as 'map' and all remaining JSON values using their ordinary typeof result.",
    "return typeof x === 'object' ? 'map' : typeof x;",
    "return x === null ? 'missing' : Array.isArray(x) ? 'array' : typeof x==='object' ? 'map' : typeof x;",
    [[{}], "map"],
    [[[]], "array"],
    [[None], "missing"],
    [["abc"], "string"],
    [[False], "boolean"],
    [[2], "number"],
)
E(
    "walk(data, keys)",
    "Read a nested path of string keys, traversing only own properties of non-null objects and arrays. Return the actual value, including false or zero, or null when a step is invalid. An empty path returns data.",
    "return keys.reduce((v,k)=>v && v[k], data) || null;",
    """
  let x=data;
  for(const k of keys) {
    if(x===null || typeof x!=='object' || !Object.prototype.hasOwnProperty.call(x,k)) return null;
    x=x[k];
  }
  return x;
  """,
    [[{"a": {"x": 1}}, ["a", "x"]], 1],
    [[{"x": [0]}, ["x", "0"]], 0],
    [[{}, ["toString"]], None],
    [[False, []], False],
    [["abc", ["length"]], None],
    [[{"x": False}, ["x"]], False],
)
E(
    "asList(value)",
    "Normalize a value into a list. Null gives an empty list, arrays are returned unchanged, and every other JSON value becomes the sole member of a new list.",
    "return value ? Array.from(value) : [];",
    "return value === null ? [] : Array.isArray(value) ? value : [value];",
    [[[1, 2]], [1, 2]],
    [["id"], ["id"]],
    [[False], [False]],
    [[0], [0]],
    [[None], []],
    [[{"a": 1}], [{"a": 1}]],
)
# Ordering and selection
E(
    "topScores(values, limit)",
    "Return up to limit numbers in descending numeric order, preserving duplicates. A nonpositive limit gives an empty list. Avoid changing values.",
    "return values.sort().reverse().slice(0,limit);",
    "return [...values].sort((a,b)=>b-a).slice(0,Math.max(0,limit));",
    [[[4], 1], [4]],
    [[[3, 22, 4], 2], [22, 4]],
    [[[1, 1, 2], -1], []],
    [[[1, 1, 2], 3], [2, 1, 1]],
    [[[-1, -12, 0], 7], [0, -1, -12]],
)
E(
    "insertAfter(names, name, value)",
    "Insert value immediately after the last exact match of name. If it is absent append value. Return a new list and keep every original item.",
    """
  const out = names.slice();
  out.splice(names.indexOf(name)+1,0,value);
  return out;
  """,
    """
  const out = names.slice();
  const i = names.lastIndexOf(name);
  out.splice(i<0 ? out.length : i+1,0,value);
  return out;
  """,
    [[["x"], "x", "y"], ["x", "y"]],
    [[["a", "b"], "x", "y"], ["a", "b", "y"]],
    [[["a", "a", "c"], "a", "t"], ["a", "a", "t", "c"]],
    [[[], "x", "y"], ["y"]],
)
E(
    "dedupeLast(rows)",
    "Each row is [id, value]. Keep the last row per id, ordered by the retained rows' last positions. Numeric and string ids are distinct.",
    "return [...new Map(rows.map(x=>[x[0],x])).values()];",
    """
  const found=new Set();
  return rows.slice().reverse().filter(([id])=>{
    if(found.has(id)) return false;
    found.add(id);
    return true;
  }).reverse();
  """,
    [[[[1, "a"]]], [[1, "a"]]],
    [[[[1, "x"], [2, "y"], [1, "z"]]], [[2, "y"], [1, "z"]]],
    [[[[0, 1], ["0", 2], [0, 3]]], [["0", 2], [0, 3]]],
    [[[]], []],
)
E(
    "pageFor(items, page, size)",
    "page is one-based. Return up to size entries for that page. Invalid page numbers or sizes, including fractional values, give []. Never wrap out-of-bounds pages.",
    "return items.slice(page*size,(page+1)*size);",
    """
  if (!Number.isInteger(page)||!Number.isInteger(size)||page<1||size<1) return [];
  return items.slice((page-1)*size,page*size);
  """,
    [[[], 1, 1], []],
    [[[1, 2, 3], 1, 2], [1, 2]],
    [[[1, 2, 3], 2, 2], [3]],
    [[[1, 2, 3], 0, 2], []],
    [[[1, 2, 3], 1.5, 1], []],
    [[[1, 2, 3], 1, -2], []],
)
E(
    "lowerBound(nums, x)",
    "Given a nondecreasing list of numbers, return the insertion index before the first entry >= x. Return the length if none qualifies. Preserve logarithmic search.",
    """
  let lo=0, hi=nums.length;
  while (lo<hi) {
    const mid=Math.floor((lo+hi)/2);
    if(nums[mid]<=x) lo=mid+1;
    else hi=mid;
  }
  return lo;
  """,
    """
  let lo=0, hi=nums.length;
  while (lo<hi) {
    const mid=Math.floor((lo+hi)/2);
    if(nums[mid]<x) lo=mid+1;
    else hi=mid;
  }
  return lo;
  """,
    [[[1, 4], 3], 1],
    [[[2, 2, 2], 2], 0],
    [[[1, 3, 3, 4], 3], 1],
    [[[], 0], 0],
    [[[-3, 4], 9], 2],
)
E(
    "indexPairs(keys, values)",
    "Return [key,value] pairs in keys order. Fill missing values with null. Preserve false, zero and empty values. Ignore extra values.",
    "return keys.map((k,i)=>[k,values[i] || null]);",
    "return keys.map((k,i)=>[k,values[i] ?? null]);",
    [[["k"], ["v"]], [["k", "v"]]],
    [[["a", "b", "c"], [0, False]], [["a", 0], ["b", False], ["c", None]]],
    [[["q"], ["", "x"]], [["q", ""]]],
    [[[], ["z"]], []],
)
E(
    "bestByTeam(rows)",
    "Rows are [team, score, player]. Select the player with the largest score per team. Earlier row wins exact ties. Return player names in order teams first appeared. Scores may be negative.",
    """
  const best=new Map();
  for(const [team,score,player] of rows) {
    if(score >= (best.get(team)?.score || 0)) best.set(team,{score,player});
  }
  return Array.from(best.values(),r=>r.player);
  """,
    """
  const best=new Map();
  for(const [team,score,player] of rows) {
    if(!best.has(team) || score>best.get(team).score) best.set(team,{score,player});
  }
  return Array.from(best.values(),r=>r.player);
  """,
    [[[["a", 1, "A"]]], ["A"]],
    [[[["a", -2, "A"], ["b", -3, "B"], ["a", -1, "C"]]], ["C", "B"]],
    [[[["x", 0, "Q"], ["x", 0, "W"]]], ["Q"]],
    [[[]], []],
)
E(
    "gapRuns(xs)",
    "Given unsorted integers including repeats, return maximal consecutive runs as inclusive [low,high] pairs in numeric order. Ignore duplicate values.",
    """
  const out=[];
  for(const n of [...xs].sort()) {
    const r=out.at(-1);
    if(r && n===r[1]+1) r[1]=n;
    else out.push([n,n]);
  }
  return out;
  """,
    """
  const out=[];
  for(const n of [...new Set(xs)].sort((a,b)=>a-b)) {
    const r=out.at(-1);
    if(r && n===r[1]+1) r[1]=n;
    else out.push([n,n]);
  }
  return out;
  """,
    [[[2, 1, 5]], [[1, 2], [5, 5]]],
    [[[1, 1, 2, 9, 10]], [[1, 2], [9, 10]]],
    [[[-1, -2, 0, 3, 3]], [[-2, 0], [3, 3]]],
    [[[]], []],
)

# Text handling
E(
    "clip(text, limit)",
    "Return the first limit Unicode code points. Count an astral character once, with no grapheme clustering. Nonpositive limits yield an empty string.",
    "return text.slice(0, limit);",
    "return [...text].slice(0,Math.max(0,limit)).join('');",
    [["hello", 2], "he"],
    [["A🦋B", 2], "A🦋"],
    [["ab", -1], ""],
    [["é", 1], "e"],
    [["🦋", 0], ""],
)
E(
    "queryPairs(query)",
    "Read a URL query string with an optional leading question mark. Split on ampersands and split each pair only at its first equals sign. Ignore empty pairs. Bare names get an empty value. Keep repetitions, turn + into space then percent-decode each part. Percent encoding is valid.",
    "return query.replace(/^\\?/, '').split('&').map(p=>p.split('='));",
    """
  const decode = v => decodeURIComponent(v.split('+').join(' '));
  return query.replace(/^\\?/,'').split('&').filter(Boolean).map(p=>{
    const [k,...vs]=p.split('=');
    return [decode(k),decode(vs.join('='))];
  });
  """,
    [["?k=v"], [["k", "v"]]],
    [["k=a=b&x&k=c+d"], [["k", "a=b"], ["x", ""], ["k", "c d"]]],
    [["?"], []],
    [["?a%2Bb=%26%3D&&=X"], [["a+b", "&="], ["", "X"]]],
)
E(
    "subLiteral(text, search, replacement)",
    "Replace all non-overlapping literal matches of search from left to right. Treat replacement literally, including dollar signs. An empty search leaves text unchanged.",
    "return text.replace(new RegExp(search, 'g'),replacement);",
    "return search ? text.split(search).join(replacement) : text;",
    [["axaa", "a", "o"], "oxoo"],
    [["ab.cd", ".", "_"], "ab_cd"],
    [["aaa", "a", "$&"], "$&$&$&"],
    [["abc", "", "0"], "abc"],
    [["ttt", "tt", "!"], "!t"],
)
E(
    "extension(path)",
    "Return the lowercase extension of the last slash-separated path component before any ? or #. A missing extension, leading dot alone as in .env, empty name or trailing dot gives null.",
    "return path.split('.').pop().toLowerCase();",
    """
  const file=path.split(/[?#]/)[0].split('/').pop();
  const k=file.lastIndexOf('.');
  return k>0 && k+1<file.length ? file.slice(k+1).toLowerCase() : null;
  """,
    [["a.TXT"], "txt"],
    [["/tmp/a.x/README"], None],
    [["/.env"], None],
    [[".env.LOCAL?v=3#x"], "local"],
    [["z."], None],
    [["x.jpg#p.png"], "jpg"],
)
E(
    "joinBase(base, route)",
    "Join a nonempty URL base and a route using exactly one slash at the boundary. Remove all trailing slashes from base and all leading slashes from route. Preserve interior slashes including the scheme and a trailing separator for an empty route.",
    "return (base + '/' + route).replace(/\\/{2,}/g, '/');",
    "return base.replace(/\\/+$/, '') + '/' + route.replace(/^\\/+/, '');",
    [["abc", "def"], "abc/def"],
    [["https://site///", "//a//b"], "https://site/a//b"],
    [["https://x", ""], "https://x/"],
    [["/docs/", "/"], "/docs/"],
)
E(
    "fieldCount(line)",
    "Count comma-delimited CSV fields. Ignore commas inside quoted fields. A double quote inside a quoted field is escaped by a pair of double quotes. Inputs are valid single records. Include empty fields, even a lone empty one.",
    "return line.split(',').length;",
    """
  let quoted=false;
  let n=1;
  for (const c of line) {
    if(c==='"') quoted=!quoted;
    if(c===','&&!quoted) n++;
  }
  return n;
  """,
    [["a,,c"], 3],
    [['"a,b",,x'], 3],
    [[""], 1],
    [['"q""x,a","b,c"'], 2],
    [['x,"",'], 3],
)
E(
    "labels(input)",
    "Split on commas, trim each value and discard blank labels. Remove case-insensitive duplicates using lowercase spelling as the key, preserving the first original trimmed spelling and order.",
    "return [...new Set(input.split(',').map(x=>x.trim()))];",
    """
  const seen=new Set();
  return input.split(',').map(s=>s.trim()).filter(s=>{
    const k=s.toLowerCase();
    if(!s||seen.has(k)) return false;
    seen.add(k);
    return true;
  });
  """,
    [["x, y"], ["x", "y"]],
    [[" A, a ,B,,b, c"], ["A", "B", "c"]],
    [[""], []],
    [[" 0 , 0, hi , HI"], ["0", "hi"]],
)
E(
    "unpack(line)",
    "Read key=value lines. Split only on the first equals sign and trim both sides. Return the two strings as a list. Return null for a missing separator or an empty key. Empty values are allowed.",
    "return line.split('=').map(s=>s.trim());",
    """
  const i=line.indexOf('=');
  if(i<0 || !line.slice(0,i).trim()) return null;
  return [line.slice(0,i).trim(),line.slice(i+1).trim()];
  """,
    [[" k=v "], ["k", "v"]],
    [["x=q=a"], ["x", "q=a"]],
    [["x"], None],
    [[" ="], None],
    [["a="], ["a", ""]],
)
# Quantitative logic
E(
    "splitMinutes(total)",
    "Convert a signed integer total into [whole hours, remaining minutes]. The remainder must be between 0 and 59 even when total is negative.",
    "return [Math.trunc(total/60), total%60];",
    "return [Math.floor(total/60), ((total%60)+60)%60];",
    [[93], [1, 33]],
    [[-1], [-1, 59]],
    [[-125], [-3, 55]],
    [[0], [0, 0]],
    [[-180], [-3, 0]],
)
E(
    "meanCost(items)",
    "Each item is [unitCost, quantity]. Return sum of cost times quantity divided by total quantity, rounded down. Return null for zero total quantity. All inputs are small nonnegative integers.",
    "return Math.floor(items.reduce((s,[v])=>s+v,0)/items.length);",
    """
  const n=items.reduce((s,[v,q])=>s+q,0);
  return n ? Math.floor(items.reduce((s,[v,q])=>s+v*q,0)/n) : null;
  """,
    [[[[5, 2]]], 5],
    [[[[1, 3], [9, 1]]], 3],
    [[[]], None],
    [[[[0, 0], [1, 0]]], None],
    [[[[5, 2], [7, 1]]], 5],
)
E(
    "rankFor(scores)",
    "Return the one-based competition rank for each score in input order, highest first. Equal scores receive equal rank and cause the next rank to skip. Do not modify scores.",
    "return scores.map(x=>1+new Set(scores.filter(y=>y>x)).size);",
    "return scores.map(x=>1+scores.filter(y=>y>x).length);",
    [[[2, 4]], [2, 1]],
    [[[9, 9, 3]], [1, 1, 3]],
    [[[0, -1, 0, -1]], [1, 3, 1, 3]],
    [[[]], []],
)
E(
    "bounds(points)",
    "Return [smallest, largest] for a nonempty list of signed numbers. Empty lists yield null. Handle all-negative and all-positive lists.",
    """
  let lo=0, hi=0;
  for(const x of points) {
    lo=Math.min(lo,x);
    hi=Math.max(hi,x);
  }
  return [lo,hi];
  """,
    """
  if(!points.length) return null;
  let lo=points[0], hi=points[0];
  for(const x of points) {
    lo=Math.min(lo,x);
    hi=Math.max(hi,x);
  }
  return [lo,hi];
  """,
    [[[-1, 2]], [-1, 2]],
    [[[-3, -7]], [-7, -3]],
    [[[1, 2]], [1, 2]],
    [[[]], None],
)
E(
    "allocateSlots(count, capacity)",
    "Return an array of occupied slot sizes, filling each slot up to capacity before opening another. No empty trailing slot on exact fits. Nonpositive counts or capacities return []. Inputs are integers.",
    """
  if (capacity <= 0) return [];
  return Array(Math.floor(count/capacity)).fill(capacity).concat(count%capacity);
  """,
    """
  const out=[];
  if (capacity <= 0) return out;
  while(count>0) {
    out.push(Math.min(count,capacity));
    count-=capacity;
  }
  return out;
  """,
    [[7, 3], [3, 3, 1]],
    [[6, 3], [3, 3]],
    [[0, 2], []],
    [[-1, 2], []],
    [[2, 0], []],
    [[3, 5], [3]],
)
E(
    "medianLag(ms)",
    "Return the median of a numeric array, averaging the two central numbers for even lengths. Empty input returns null. Do not mutate ms.",
    """
  const a=[...ms].sort();
  return a[Math.floor(a.length/2)];
  """,
    """
  const a=[...ms].sort((x,y)=>x-y);
  if(!a.length) return null;
  return (a[Math.floor((a.length-1)/2)]+a[Math.floor(a.length/2)])/2;
  """,
    [[[2, 1, 3]], 2],
    [[[1, 3, 10, 12]], 6.5],
    [[[]], None],
    [[[-5, 10, 2]], 2],
    [[[1, 3]], 2],
)
E(
    "dayParts(seconds)",
    "Return [days, hours, minutes, seconds] for a nonnegative integer duration. Hours, minutes and seconds are remainders after the larger units.",
    "return [Math.floor(seconds/86400),Math.floor(seconds/3600),Math.floor(seconds/60),seconds%60];",
    "return [Math.floor(seconds/86400),Math.floor(seconds/3600)%24,Math.floor(seconds/60)%60,seconds%60];",
    [[91], [0, 0, 1, 31]],
    [[90061], [1, 1, 1, 1]],
    [[86400], [1, 0, 0, 0]],
    [[3660], [0, 1, 1, 0]],
)
E(
    "charge(cents, percent)",
    "Compute integer cents times integer percent divided by 100, rounded to whole cents. Round exact halves away from zero in both directions. Inputs are small signed integers.",
    "return Math.round(cents*percent/100);",
    "return Math.sign(cents*percent)*Math.round(Math.abs(cents*percent)/100);",
    [[5, 50], 3],
    [[-5, 50], -3],
    [[50, -1], -1],
    [[7, 20], 1],
    [[7, -20], -1],
)

# Stream state and structure
E(
    "packRuns(xs)",
    "Run-length encode consecutive values, returning [value, count] pairs in original run order. Use strict equality. Retain the last run and support empty input.",
    """
  let prev=xs[0], count=0;
  const out=[];
  for(const x of xs) {
    if(x!==prev) {
      out.push([prev,count]);
      count=0;
    }
    prev=x;
    count++;
  }
  return out;
  """,
    """
  const out=[];
  for(const x of xs) {
    if(out.length && out.at(-1)[0]===x) out.at(-1)[1]++;
    else out.push([x,1]);
  }
  return out;
  """,
    [[[]], []],
    [[[1, 1, 2, 1]], [[1, 2], [2, 1], [1, 1]]],
    [[[None, 0, False]], [[None, 1], [0, 1], [False, 1]]],
    [[["x"]], [["x", 1]]],
)
E(
    "seekPending(events)",
    "Each row is [job, status]. Keep only the latest status per job. Return all names ending in 'pending' status in the order the job names first appeared.",
    "return events.filter(([k,s])=>s==='pending').map(([k])=>k);",
    "return [...new Map(events)].filter(([k,s])=>s==='pending').map(([k])=>k);",
    [[[["a", "pending"]]], ["a"]],
    [[[["b", "pending"], ["b", "done"]]], []],
    [[[["x", "done"], ["b", "pending"], ["x", "pending"]]], ["x", "b"]],
    [[[]], []],
)
E(
    "streak(values)",
    "Return the longest consecutive run of true booleans. Only literal true counts, even if other values are truthy.",
    """
  let best=0,n=0;
  for(const v of values){
    if(v) n++; else n=0;
    best=Math.max(best,n);
  }
  return best;
  """,
    """
  let best=0,n=0;
  for(const v of values){
    if(v===true) n++; else n=0;
    best=Math.max(best,n);
  }
  return best;
  """,
    [[[True, True, False]], 2],
    [[[True, 1, True]], 1],
    [[["true", False, 42]], 0],
    [[[]], 0],
)
E(
    "repeatHours(hours, span)",
    "Each integer marks the start of an event. Return true if two distinct indices have timestamps separated by strictly less than span. Timestamps can be unordered or equal. A nonpositive span gives false.",
    "return hours.some((h,i)=>i>0 && h-hours[i-1]<=span);",
    """
  const ts=hours.slice().sort((a,b)=>a-b);
  return ts.some((h,i)=>i>0&&h-ts[i-1]<span);
  """,
    [[[1, 2], 2], True],
    [[[3, 1], 2], False],
    [[[7, 9], 2], False],
    [[[1, 1], 1], True],
    [[[1, 1], 0], False],
    [[[3], 10], False],
)
E(
    "pickSuffix(chunks, n)",
    "Return the last n elements from the one-level concatenation of the input arrays, in original order. Return all entries when n is larger than the total and none when n is nonpositive. Nested arrays within elements are preserved.",
    "return chunks.flat(Infinity).slice(-n);",
    "return n>0 ? chunks.flat().slice(-n) : [];",
    [[[[1, 2], [3]], 2], [2, 3]],
    [[[[1], [2]], 0], []],
    [[[[[1, 2]], [3]], 9], [[1, 2], 3]],
    [[[[1, 2]], -1], []],
)
E(
    "unionById(left, right)",
    "Merge arrays of objects by id, visiting left then right. Merge properties shallowly, with later records winning on conflicts even when null. Keep order of first appearance of each id. Numbers and strings are different ids.",
    "return [...new Map(left.concat(right).map(x=>[x.id,x])).values()];",
    """
  const byId=new Map();
  for(const row of left.concat(right)){
    byId.set(row.id,{...byId.get(row.id),...row});
  }
  return [...byId.values()];
  """,
    [[[{"id": 1}], []], [{"id": 1}]],
    [[[{"id": 2, "a": 1}], [{"id": 2, "b": 3}]], [{"id": 2, "a": 1, "b": 3}]],
    [
        [[], [{"id": "1", "a": 2}, {"id": 1}, {"id": "1", "a": None}]],
        [{"id": "1", "a": None}, {"id": 1}],
    ],
    [[[], []], []],
)
E(
    "countTags(rows)",
    "Each row is a list of strings. Count each tag at most once per row. Return [tag,count] pairs in first-appearance order across rows. Preserve case.",
    """
  const counts=new Map();
  for(const row of rows) {
    for(const tag of row) counts.set(tag,(counts.get(tag)||0)+1);
  }
  return [...counts];
  """,
    """
  const counts=new Map();
  for(const row of rows) {
    for(const tag of new Set(row)) counts.set(tag,(counts.get(tag)||0)+1);
  }
  return [...counts];
  """,
    [[[["a"], ["a", "b"]]], [["a", 2], ["b", 1]]],
    [[[["b", "b"], ["B", "b", "B"]]], [["b", 2], ["B", 1]]],
    [[[]], []],
    [[[["", ""]]], [["", 1]]],
)
E(
    "nextId(used)",
    "Return the smallest positive integer that does not occur in the array. Ignore zeros, negative values and repeats. Inputs are integers.",
    "return Math.max(0,...used)+1;",
    """
  const seen=new Set(used);
  let k=1;
  while(seen.has(k)) k++;
  return k;
  """,
    [[[1, 2]], 3],
    [[[1, 3]], 2],
    [[[0, -2, 2, 2]], 1],
    [[[]], 1],
    [[[5, 4, 1, 1, 2]], 3],
)


def main():
    assert len(problems) == 40
    order = problems[:]
    random.Random(790812).shuffle(order)
    plans = []
    for i, p in enumerate(order):
        prompt = (
            "Edit this JavaScript file. The edit is applied by exact string replacement.\n\n"
            + "Issue\n"
            + p["ticket"]
            + "\n\n"
            + "Keep the function name and parameters unchanged. Do not mutate any inputs or add dependencies. "
            + 'Return only one valid JSON object with exactly two string fields, "old" and "new". '
            + "The old string must be nonempty and occur exactly once in the original source including whitespace. "
            + "The new string is its replacement. A substring or the full function is fine. Escape JSON correctly. "
            + "No diff markers, comments outside the JSON or Markdown.\n\nFile below\n"
            + p["broken"]
        )
        t = make_task(p["task_id"], prompt)
        t.update(batch=i // 10, index=i % 10)
        plans.append(t)
    dump("edits", problems, plans)


if __name__ == "__main__":
    main()
