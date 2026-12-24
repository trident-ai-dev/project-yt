#!/usr/bin/env python3
"""Semantic bug scanner for project_yt.

pyflakes only catches undefined names. Every real defect found in this
codebase this session was SEMANTIC - a fallback inventing a number, a fix
sitting below an early return, an error swallowed whole. This encodes those
classes so the hunt is repeatable instead of ad hoc.

    python3 tools/bugscan.py [path ...]      # default: app server tools
Exit code 1 when findings exist, so it can gate a cycle.
"""
from __future__ import annotations
import ast, os, sys

FINDINGS: list[tuple[str, int, str, str]] = []


_ALLOW_CACHE: dict[str, list[str]] = {}


def _allows(path, lineno, code) -> bool:
    """`# bugscan:allow CODE - why` on the finding's line suppresses it.

    A suppression is a reviewed decision, not a mute button: it has to name
    the code and stays visible next to the line it excuses.
    """
    if path not in _ALLOW_CACHE:
        try:
            _ALLOW_CACHE[path] = open(path, encoding="utf-8").read().splitlines()
        except Exception:
            _ALLOW_CACHE[path] = []
    lines = _ALLOW_CACHE[path]
    if not (1 <= lineno <= len(lines)):
        return False
    tail = lines[lineno - 1].split("#", 1)
    if len(tail) < 2 or "bugscan:allow" not in tail[1]:
        return False
    return code in tail[1] or "bugscan:allow *" in tail[1]


def add(path, node, code, msg):
    lineno = getattr(node, "lineno", 0)
    if _allows(path, lineno, code):
        return
    FINDINGS.append((path, lineno, code, msg))


# ------------------------------------------------------------- check visitors

class V(ast.NodeVisitor):
    def __init__(self, path):
        self.path = path
        self.funcs: list[ast.AST] = []

    # 1. a fallback that INVENTS a quantity the plan depends on.
    #    `float(cand.get("duration") or 0) or seg_dur + 2` shipped a 16.5 s
    #    video for 51.6 s of narration: missing metadata became an estimate.
    # only quantities are dangerous: a missing *duration* that falls back to a
    # computed number silently over-plans footage. A missing *id* falling back
    # to a slug is ordinary string handling and not a defect.
    QUANTITY_HINTS = ("duration", "dur", "width", "height", "fps", "bitrate",
                      "count", "size", "secs", "seconds", "length", "bytes")

    def visit_BoolOp(self, node):
        if isinstance(node.op, ast.Or):
            for v in node.values[1:]:
                if isinstance(v, ast.BinOp) and isinstance(v.op, (ast.Add, ast.Mult)):
                    ctx = ast.get_source_segment(
                        open(self.path, encoding="utf-8").read(), node) or ""
                    if not any(h in ctx.lower() for h in self.QUANTITY_HINTS):
                        continue
                    add(self.path, node, "INVENTED_FALLBACK",
                        "a missing quantity falls back to a computed estimate; "
                        "measure it or fail instead")
        self.generic_visit(node)

    # 2. errors swallowed whole
    def visit_ExceptHandler(self, node):
        body = node.body
        # `continue` swallows an error exactly as hard as `pass` does
        silent = (len(body) == 1 and isinstance(body[0], (ast.Pass, ast.Continue))) or (
            len(body) == 1 and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant))
        if silent and node.type is None:
            add(self.path, node, "BARE_SILENT_EXCEPT", "bare except: pass")
        elif silent and isinstance(node.type, ast.Name) and node.type.id == "Exception":
            verb = "continue" if isinstance(body[0], ast.Continue) else "pass"
            add(self.path, node, "SILENT_EXCEPT", f"except Exception: {verb}")
        self.generic_visit(node)

    # 3. mutable default arguments
    def visit_FunctionDef(self, node):
        for d in node.args.defaults + [
                d for d in node.args.kw_defaults if d is not None]:
            if isinstance(d, (ast.List, ast.Dict, ast.Set)):
                add(self.path, node, "MUTABLE_DEFAULT",
                    f"{node.name}() has a mutable default argument")
        self.funcs.append(node)
        self.generic_visit(node)

    visit_AsyncFunctionDef = visit_FunctionDef

    # 4. .get() chain that is then subscripted -> TypeError on missing key
    def visit_Subscript(self, node):
        v = node.value
        if (isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute)
                and v.func.attr == "get"
                # .get(k, default)[i] cannot raise - only the no-default form can
                and len(v.args) < 2 and not v.keywords):
            add(self.path, node, "GET_THEN_SUBSCRIPT",
                "x.get(k)[i] raises when the key is absent")
        self.generic_visit(node)

    # 5. a variable assigned but never read in the same function: the usual
    #    signature of logic that was written and never wired up.
    def _dead_locals(self, node):
        assigned: dict[str, int] = {}
        read: set[str] = set()
        exempt: set[str] = set()
        for n in ast.walk(node):
            # `for x in ...` targets are conventionally named even when unused
            if isinstance(n, (ast.For, ast.AsyncFor)):
                for t in ast.walk(n.target):
                    if isinstance(t, ast.Name):
                        exempt.add(t.id)
            if isinstance(n, (ast.Nonlocal, ast.Global)):
                exempt.update(n.names)
            # class attributes are read polymorphically via self.<attr>
            if isinstance(n, ast.ClassDef):
                for st in n.body:
                    if isinstance(st, ast.Assign):
                        for t in st.targets:
                            if isinstance(t, ast.Name):
                                exempt.add(t.id)
        for n in ast.walk(node):
            if isinstance(n, ast.Name):
                if isinstance(n.ctx, ast.Store):
                    assigned.setdefault(n.id, n.lineno)
                else:
                    read.add(n.id)
            elif isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name):
                read.add(n.value.id)
        for name, ln in assigned.items():
            if (name in read or name in exempt or name.startswith("_")
                    or name in {"self", "cls"}):
                continue
            add(self.path, type("N", (), {"lineno": ln})(), "DEAD_LOCAL",
                f"'{name}' assigned but never used in {node.name}()")

    def visit_Module(self, node):
        for f in ast.walk(node):
            if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._dead_locals(f)
        self.generic_visit(node)

    # 6. an early return followed by code that sets state it should have used.
    #    Two separate defects this session: merge_chunks' single-draft branch
    #    and final_render's -c copy branch both skipped a fix below them.
    def _early_return_state(self, node):
        body = node.body
        first_ret = None
        for i, st in enumerate(body):
            if isinstance(st, (ast.Return, ast.Raise)):
                first_ret = i
                break
        if first_ret is None or first_ret >= len(body) - 1:
            return
        after = body[first_ret + 1:]
        targets = set()
        for st in after:
            for n in ast.walk(st):
                if isinstance(n, ast.Assign):
                    for t in n.targets:
                        if isinstance(t, ast.Name):
                            targets.add(t.id)
        used_before = set()
        for st in body[:first_ret + 1]:
            for n in ast.walk(st):
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                    used_before.add(n.id)
        for st in after:
            if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
                fn = st.value.func
                nm = fn.attr if isinstance(fn, ast.Attribute) else (
                    fn.id if isinstance(fn, ast.Name) else "")
                if nm in {"append", "extend", "add", "update", "emit"}:
                    add(self.path, st, "CODE_AFTER_EARLY_RETURN",
                        f"{node.name}() mutates state after an early return "
                        f"- check the early path needs it too")
                    return



# ------------------------------------------------- session-learned detectors


def _tests_pair(test, pair) -> bool:
    """Does this boolean expression test `base[key]` for truthiness?"""
    for sub in ast.walk(test):
        if isinstance(sub, ast.Subscript) and isinstance(sub.slice, ast.Constant) \
                and isinstance(sub.slice.value, str):
            if (_name(sub.value), sub.slice.value) == pair:
                return True
        # `sc.get("candidate")` - the common guard idiom
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) \
                and sub.func.attr == "get" and sub.args:
            a = sub.args[0]
            if isinstance(a, ast.Constant) and a.value == pair[1] \
                    and _name(sub.func.value) == pair[0]:
                return True
    return False


def _filtered_vars(tree):
    """VAR names built by a comprehension that filtered on ELEM[key].

    `drawable = [sc for sc in chunk["scenes"] if sc.get("candidate")]` makes
    every element of `drawable` have a truthy candidate, so a later
    `for sc in drawable` is already guarded. That safety is a data-flow
    property no single statement shows.
    """
    out: dict[str, set[tuple[str, str]]] = {}
    for n in ast.walk(tree):
        if not isinstance(n, ast.Assign) or len(n.targets) != 1:
            continue
        tgt = n.targets[0]
        if not isinstance(tgt, ast.Name):
            continue
        val = n.value
        if not isinstance(val, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            continue
        for g in val.generators:
            if not isinstance(g.target, ast.Name):
                continue
            for i in g.ifs:
                for sub in ast.walk(i):
                    if isinstance(sub, ast.Subscript) and \
                            isinstance(sub.slice, ast.Constant) and \
                            isinstance(sub.slice.value, str):
                        out.setdefault(tgt.id, set()).add(
                            (_name(sub.value), sub.slice.value))
                    if isinstance(sub, ast.Call) and \
                            isinstance(sub.func, ast.Attribute) and \
                            sub.func.attr == "get" and sub.args and \
                            isinstance(sub.args[0], ast.Constant):
                        out.setdefault(tgt.id, set()).add(
                            (_name(sub.func.value), sub.args[0].value))
    return out


_FILTERED: dict[str, set[tuple[str, str]]] = {}


def _is_guarded(n, pair) -> bool:
    """True when an enclosing filter / ternary / if already proved
    `base[key]` is truthy for this node, or the iterable being looped was
    itself built by such a filter.
    """
    anc = _parents.get(id(n))
    child = n
    while anc is not None:
        # `if x.get("k"):` / `... if x.get("k") else ...` guarding this node
        if isinstance(anc, (ast.If, ast.IfExp)):
            guarded_body = anc.body if isinstance(anc, ast.If) else anc.body
            if any(_contains(guarded_body, child) for _ in (0,)) \
                    and _tests_pair(anc.test, pair):
                return True
        # comprehension filter guarding its element expression
        if isinstance(anc, (ast.ListComp, ast.DictComp, ast.SetComp,
                            ast.GeneratorExp)):
            if any(_tests_pair(i, pair)
                   for g in anc.generators for i in g.ifs):
                return True
            # the `comprehension` node is a CHILD of the comp, not an
            # ancestor of its element, so the loop below never sees it
            for g in anc.generators:
                if isinstance(g.target, ast.Name) and isinstance(g.iter, ast.Name) \
                        and g.target.id == pair[0] \
                        and pair in _FILTERED.get(g.iter.id, set()):
                    return True
        # looping over a pre-filtered iterable re-binds the element safely
        if isinstance(anc, (ast.For,)) or isinstance(anc, ast.comprehension):
            tgt = anc.target
            it = anc.iter
            if isinstance(tgt, ast.Name) and isinstance(it, ast.Name):
                if pair in _FILTERED.get(it.id, set()) and tgt.id == pair[0]:
                    return True
        child, anc = anc, _parents.get(id(anc))
    par = _parents.get(id(n))
    return isinstance(par, ast.BoolOp) and isinstance(par.op, ast.Or)


def _contains(haystack, needle) -> bool:
    if isinstance(haystack, list):
        return any(_contains(h, needle) for h in haystack)
    return haystack is needle or any(
        _contains(c, needle) for c in ast.iter_child_nodes(haystack))


def check_none_chain(path, tree):
    """d["k"].get(...) where some code path assigns None to that same key.

    Killed a 4-minute run at 97% after 75 minutes: a scene whose synthetic
    fallback was declined carried candidate=None, and the timeline read
    sc["candidate"].get("duration").

    The first version flagged every d["k"].x in the codebase and produced
    hundreds of hits on perfectly safe code (rec["events"].append() after a
    setdefault, plain a[0] indexing). A detector that cries wolf is worse
    than none, so this only fires when the SAME key is assigned None
    somewhere in the same file - that is the actual precondition for the
    crash, and it is what made the timeline bug possible.
    """
    # (base name, key) pairs that some path can set to None.
    # Keying on the bare string alone flagged got["candidate"],
    # entry["candidate"] and got2["candidate"] off a single
    # `sc["candidate"] = None` - different dicts that merely share a key name.
    # The real crash needed the SAME variable, so require it. It is still
    # cross-function on purpose: the None was assigned in _apply_fallback and
    # read in stage_chunk_timeline.
    nullable: set[tuple[str, str]] = set()
    for n in ast.walk(tree):
        if not isinstance(n, ast.Assign):
            continue
        if not (isinstance(n.value, ast.Constant) and n.value.value is None):
            continue
        for t in n.targets:
            if isinstance(t, ast.Subscript) and isinstance(t.slice, ast.Constant) \
                    and isinstance(t.slice.value, str):
                nullable.add((_name(t.value), t.slice.value))
    if not nullable:
        return
    _FILTERED.clear()
    _FILTERED.update(_filtered_vars(tree))
    for n in ast.walk(tree):
        if not isinstance(n, (ast.Attribute, ast.Subscript)):
            continue
        v = n.value
        if not isinstance(v, ast.Subscript):
            continue
        sl = v.slice
        # ignore numeric indexing entirely (a[0], matrix[i][j])
        if not (isinstance(sl, ast.Constant) and isinstance(sl.value, str)):
            continue
        if (_name(v.value), sl.value) not in nullable:
            continue
        if _is_guarded(n, (_name(v.value), sl.value)):
            continue
        add(path, n, "NONE_DEREF",
            f'{_name(v)}["{sl.value}"] is dereferenced, but this file also '
            f'assigns None to "{sl.value}"')


def _off(src, node):
    ls = src.splitlines()
    return sum(len(l) + 1 for l in ls[:node.lineno - 1]) + node.col_offset


def _name(n):
    if isinstance(n, ast.Name):
        return n.id
    if isinstance(n, ast.Attribute):
        return _name(n.value) + "." + n.attr
    if isinstance(n, ast.Subscript):
        return _name(n.value)
    return "?"


def check_collapse_default(path, tree):
    """best, best_score = <literal>, 0 ... if score > best_score

    A 'pick the best match' loop whose default is a real value silently
    collapses every unmatched input onto that one value. _sfx_fallback_queries
    defaulted to "whoosh", so creak/whisper/heartbeat/breath/door all resolved
    to the same audio file and 17 effects sounded like 2.
    """
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        defaults = {}
        for n in ast.walk(fn):
            # `best, best_score = "whoosh", 0` is ONE target holding a Tuple,
            # not two targets - the first version of this detector checked
            # len(targets) == 2 and silently matched nothing.
            if isinstance(n, ast.Assign) and len(n.targets) == 1:
                t = n.targets[0]
                if (isinstance(t, ast.Tuple) and len(t.elts) == 2
                        and all(isinstance(e, ast.Name) for e in t.elts)
                        and isinstance(n.value, ast.Tuple)
                        and len(n.value.elts) == 2
                        and isinstance(n.value.elts[1], ast.Constant)
                        and n.value.elts[1].value == 0
                        # the default has to be a REAL value to collapse onto.
                        # `best, best_score = "", 0` cannot: an empty default
                        # means "no match yet" and the caller handles it.
                        and isinstance(n.value.elts[0], ast.Constant)
                        and n.value.elts[0].value):
                    defaults[t.elts[0].id] = (n.lineno, t.elts[1].id)
        if not defaults:
            continue
        # the actual best-match shape: `if score > best_score` compared against
        # the paired accumulator. `chapter, start = 1, 0.0` in heuristics.py is
        # a counter pair with no such comparison and used to match anyway.
        for name, (ln, score_name) in defaults.items():
            is_best_match = any(
                isinstance(n, ast.Compare) and isinstance(n.ops[0], ast.Gt)
                and any(isinstance(c, ast.Name) and c.id == score_name
                        for c in n.comparators)
                for n in ast.walk(fn))
            if is_best_match:
                add(path, type("N", (), {"lineno": ln})(), "COLLAPSE_DEFAULT",
                    f'"{name}" defaults to a real value in a best-match loop; '
                    f"every unmatched input silently collapses onto it")


def check_unbounded_dash_t(path, tree):
    """ffmpeg -t <duration> from a source whose length was never verified.

    42% of the clip cache was unprobeable and the rest were often shorter than
    the segment; -t ran past the end of the input and the fps= filter held the
    last frame. A 4-minute video shipped with freezes of 64.9s and 55.9s.
    """
    for n in ast.walk(tree):
        if not (isinstance(n, ast.Constant) and n.value == "-t"):
            continue
        parent = _parents.get(id(n))
        if parent is None:
            continue
        blob = ast.dump(parent)
        if "stream_loop" in blob:
            continue
        # Only a VIDEO render freezes. -t on audio simply truncates, and
        # ffprobe/measurement calls (-f null, -map 0:a) never draw frames.
        src_blob = blob.replace("'", "")
        is_video = ("fps=" in src_blob or "scale=" in src_blob
                    or "zoompan" in src_blob)
        # Bounded analysis samples are intentionally finite. The -t value is
        # a sampling limit when the same invocation writes rawvideo/null output;
        # it does not extend a render timeline.
        bounded_sample = ("rawvideo" in src_blob or "-frames:v" in src_blob
                          or '"null"' in src_blob)
        if not is_video or bounded_sample:
            continue
        add(path, n, "UNBOUNDED_DASH_T",
            "ffmpeg -t without -stream_loop: a source shorter than the "
            "duration freezes its last frame")


def check_relative_import_depth(path, tree, src_root="."):
    """`from ... import x` with more dots than the module has parent packages.

    Python resolves level N relative to the module's own package, so a module
    in `app.mcp` can use at most two dots; three raises
    "attempted relative import beyond top-level package" at import time. I
    added exactly that to heal_math.py and it only surfaced when a test
    imported the module - nothing static caught it.
    """
    rel = os.path.relpath(path, src_root)
    parts = rel.replace(os.sep, "/").split("/")
    if parts[-1] == "__init__.py":
        parts = parts[:-1]
    else:
        parts = parts[:-1]          # drop the filename -> package parts
    max_level = len(parts)
    for n in ast.walk(tree):
        if isinstance(n, (ast.ImportFrom,)) and n.level and n.level > max_level:
            add(path, n, "BAD_RELATIVE_IMPORT",
                f"{n.level} dots from a module {max_level} package(s) deep: "
                f"relative import beyond top-level package (ImportError at "
                f"import time)")


def _is_generator(fn) -> bool:
    """True if `fn` yields anywhere in its OWN body (nested functions excluded).

    A generator's implicit end-of-body is StopIteration, which is the correct
    protocol rather than a forgotten return - so it must not be flagged.
    """
    for node in ast.walk(fn):
        if node is not fn and isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        if isinstance(node, (ast.Yield, ast.YieldFrom)):
            # confirm the yield belongs to fn, not to a nested scope
            return True
    return False


def _terminates(stmt) -> bool:
    """True when executing `stmt` cannot fall through to the next statement."""
    if isinstance(stmt, (ast.Return, ast.Raise)):
        return True
    if isinstance(stmt, ast.If):
        # an `if` with no else can always fall through
        if not stmt.orelse:
            return False
        return _terminates(stmt.body[-1]) and _terminates(stmt.orelse[-1])
    if isinstance(stmt, ast.While):
        # `while True:` has no normal exit at all
        if isinstance(stmt.test, ast.Constant) and stmt.test.value:
            for n in ast.walk(stmt):
                if isinstance(n, ast.Break):
                    return False
            return True
    if isinstance(stmt, (ast.For, ast.While)):
        # a `break` anywhere inside is an exit that does not terminate
        for n in ast.walk(stmt):
            if isinstance(n, ast.Break):
                return False
        # body always terminates -> the loop can never complete normally
        if stmt.body and _terminates(stmt.body[-1]):
            return True
        return bool(stmt.orelse) and _terminates(stmt.orelse[-1])
    if isinstance(stmt, (ast.With, ast.AsyncWith)):
        return bool(stmt.body) and _terminates(stmt.body[-1])
    if isinstance(stmt, ast.Try):
        if not stmt.body:
            return False
        if not _terminates(stmt.body[-1]):
            return False
        # no handler: the exception propagates, which is a termination
        if not stmt.handlers:
            return True
        return all(h.body and _terminates(h.body[-1]) for h in stmt.handlers)
    return False


def check_fallthrough_return(path, tree):
    """A function annotated to return a value, with a path that returns None.

    acquire_footage_candidate is typed `-> tuple[dict, dict, dict]` and
    documented "Raises when nothing downloadable", but the exhausted-retry-budget
    branch did `break` out of the retry loop with nothing after it. Both call
    sites unpack three names, so the caller got "cannot unpack non-iterable
    NoneType": swallowed into a meaningless per-scene failure in stages.py,
    fatal in select.py.
    """
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        ret = fn.returns
        if ret is None or not fn.body:
            continue
        # @abstractmethod and `...`-bodied stubs have no implementation
        decs = {ast.unparse(d) for d in fn.decorator_list}
        if any("abstractmethod" in d for d in decs):
            continue
        if all(isinstance(b, ast.Pass) or b is Ellipsis
               or (isinstance(b, ast.Expr)
                   and isinstance(b.value, ast.Constant))
               for b in fn.body):
            continue
        ann = ast.unparse(ret)
        # functions that may legitimately return None
        if ann == "None" or "None" in [p.strip() for p in ann.split("|")]:
            continue
        # A generator falling off the end raises StopIteration - that IS the
        # protocol, not a missing return. This is what makes @contextmanager
        # work: `try: yield x finally: cleanup` is complete and correct, so
        # flagging it is a false positive on ordinary code.
        if _is_generator(fn):
            continue
        if _terminates(fn.body[-1]):
            continue
        add(path, fn, "FALLTHROUGH_RETURN",
            f'{fn.name}() is annotated `-> {ann}` but a code path reaches the '
            f"end of the body and returns None")


def check_unbound_in_handler(path, tree):
    """A name read in except/finally/else that the try block may never have bound.

    `res = ffmpeg.run(...)` followed by `except Exception: logger.error(res)`
    raises UnboundLocalError from inside the handler, so the original error is
    replaced by a confusing one and the real cause is lost from the log.
    """
    # For each statement list, record which names are already bound at each
    # position, so a `res = None` before the try suppresses the finding.
    def _bound_before(parent, tryn) -> set[str]:
        names: set[str] = set()
        for field in ("body", "orelse", "finalbody"):
            seq = getattr(parent, field, None)
            if not isinstance(seq, list):
                continue
            for stmt in seq:
                if stmt is tryn:
                    return names
                for t in ast.walk(stmt):
                    if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store):
                        names.add(t.id)
                    if isinstance(t, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        names.add(t.name)
        return names

    for tryn in ast.walk(tree):
        if not isinstance(tryn, ast.Try) or not tryn.body:
            continue
        parent = _parents.get(id(tryn))
        guaranteed = _bound_before(parent, tryn) if parent is not None else set()
        # `except Exception as exc` binds its own name
        for h in tryn.handlers:
            if h.name:
                guaranteed.add(h.name)
        # enclosing function parameters are bound on entry
        owner = parent
        while owner is not None and not isinstance(
                owner, (ast.FunctionDef, ast.AsyncFunctionDef)):
            owner = _parents.get(id(owner))
        if owner is not None:
            for a in list(owner.args.args) + list(owner.args.kwonlyargs) \
                    + list(owner.args.posonlyargs):
                guaranteed.add(a.arg)
        candidates = set()
        for stmt in tryn.body or []:
            for tgt in ast.walk(stmt):
                if isinstance(tgt, ast.Name) and isinstance(tgt.ctx, ast.Store):
                    candidates.add(tgt.id)
        risky = candidates - guaranteed
        if not risky:
            continue
        # NOTE: tryn.orelse is deliberately excluded - `try/else` runs only
        # when the try completed, so anything bound in the try is available.
        handlers = list(tryn.handlers) + \
            ([tryn.finalbody[0]] if tryn.finalbody else [])
        for h in handlers:
            for n in ast.walk(h):
                if not (isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
                        and n.id in risky):
                    continue
                # A handler/finally may bind the same name before reading it
                # (e.g. `for fut in pending`, or a local `msg = ...`). Such a
                # binding is guaranteed within this handler even when the
                # surrounding try failed earlier.
                bound_here = any(
                    isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store)
                    and x.id == n.id and getattr(x, "lineno", 0) <= getattr(n, "lineno", 0)
                    for x in ast.walk(h)
                )
                if bound_here:
                    continue
                add(path, n, "UNBOUND_IN_HANDLER",
                    f'"{n.id}" is read in an except/else/finally block but '
                    f"is only bound later in the try, so a failure before "
                    f"that line raises UnboundLocalError and hides the "
                    f"original error")
                risky.discard(n.id)
                break


MEDIA_TOOLS = ("ffmpeg", "ffprobe", "whisper", "sox", "convert")


def check_subprocess_unchecked(path, tree):
    """subprocess.run() on a media tool whose exit status is never inspected.

    A failed ffmpeg exits non-zero and leaves a truncated or empty file behind.
    If nobody reads returncode the pipeline carries on with that file, which is
    how black frames and missing audio reach the final render without an error
    anywhere in the log.
    """
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        blob = ast.unparse(fn).lower()
        for n in ast.walk(fn):
            if not isinstance(n, ast.Call):
                continue
            f = n.func
            fname = getattr(f, "attr", None) or getattr(f, "id", None)
            if fname not in ("run", "Popen", "call"):
                continue
            src = ast.unparse(n).lower()
            if not any(t in src for t in MEDIA_TOOLS):
                continue
            if "check=true" in src.replace(" ", ""):
                continue
            # was the result bound, and is returncode/stderr read in this func?
            parent = _parents.get(id(n))
            bound_to = None
            if isinstance(parent, ast.Assign) and parent.targets and \
                    isinstance(parent.targets[0], ast.Name):
                bound_to = parent.targets[0].id
            if bound_to is None:
                add(path, n, "SUBPROCESS_UNCHECKED",
                    f"{fname}() on a media tool discards its result: a non-zero "
                    f"exit leaves a truncated file that the pipeline keeps using")
                continue
            if f"{bound_to}.returncode" not in blob.replace(" ", "") and \
                    f"{bound_to}.stderr" not in blob.replace(" ", ""):
                add(path, n, "SUBPROCESS_UNCHECKED",
                    f'"{bound_to}" from {fname}() is never checked for a '
                    f"non-zero exit: a failed media tool is indistinguishable "
                    f"from success")


_parents: dict[int, ast.AST] = {}


def _index_parents(tree):
    _parents.clear()
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            _parents[id(child)] = node


def scan_file(path):
    try:
        src = open(path, encoding="utf-8").read()
    except Exception as exc:
        FINDINGS.append((path, 0, "UNREADABLE", str(exc)))
        return
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        FINDINGS.append((path, exc.lineno or 0, "SYNTAX", str(exc)))
        return
    v = V(path)
    v.visit(tree)
    for f in ast.walk(tree):
        if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef)):
            v._early_return_state(f)
    _index_parents(tree)
    check_none_chain(path, tree)
    check_collapse_default(path, tree)
    check_unbounded_dash_t(path, tree)
    check_fallthrough_return(path, tree)
    check_unbound_in_handler(path, tree)
    check_subprocess_unchecked(path, tree)
    check_relative_import_depth(path, tree)


def main(argv):
    # bootstrap/ holds the installer and doctor - code that really runs on
    # the phone. The original root list omitted it, so 3 broad
    # except-pass blocks there were never scanned.
    roots = argv[1:] or ["app", "server", "tools", "bootstrap", "scripts"]
    files = []
    for r in roots:
        if os.path.isfile(r):
            files.append(r)
        else:
            for dp, dn, fn in os.walk(r):
                dn[:] = [d for d in dn if d not in
                         {"__pycache__", ".git", "node_modules"}]
                files += [os.path.join(dp, f) for f in fn if f.endswith(".py")]
    for f in sorted(files):
        scan_file(f)
    # Nothing is informational any more: every SILENT_EXCEPT and DEAD_LOCAL
    # in the tree was either fixed or given a reasoned `bugscan:allow`.
    INFO = set()
    real = [f for f in FINDINGS if f[2] not in INFO]
    order = {"SYNTAX": 0, "UNREADABLE": 0, "INVENTED_FALLBACK": 1,
             "BARE_SILENT_EXCEPT": 1, "SILENT_EXCEPT": 2,
             "CODE_AFTER_EARLY_RETURN": 2, "GET_THEN_SUBSCRIPT": 3,
             "MUTABLE_DEFAULT": 3, "NONE_DEREF": 1, "COLLAPSE_DEFAULT": 1,
             "UNBOUNDED_DASH_T": 2, "FALLTHROUGH_RETURN": 1,
             "UNBOUND_IN_HANDLER": 2, "SUBPROCESS_UNCHECKED": 2,
             "BAD_RELATIVE_IMPORT": 0,
             "DEAD_LOCAL": 4}
    FINDINGS.sort(key=lambda x: (order.get(x[2], 9), x[0], x[1]))
    print(f"scanned {len(files)} files")
    for path, ln, code, msg in FINDINGS:
        print(f"  {code:24} {path}:{ln}  {msg}")
    print(f"\n{len(real)} defect(s), {len(FINDINGS) - len(real)} informational, "
          f"across {len(files)} files")
    return 1 if real else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
