"""Framework side of the decision engines: contract, registry, loader.

Engines themselves live in the top-level ``engine/`` directory, one independent file each.
Select one with ``--policy``:

    rules | llm | hybrid           -> engine/<name>.py (any file you drop in engine/ works the same way)
    path/to/my_engine.py           -> an engine file anywhere
    my_spec.json / '{"type": ...}' -> a composition of engines and combinators

THE CONTRACT. An engine file must provide ONE of (checked in this order):
    1. create(ctx, **cfg) -> policy        (ctx is optional in the signature)
    2. a class named Policy or Engine      (constructed like create)
    3. module-level functions decide / opener / final_word

The policy object must implement (all take the game ``state`` dict ``s`` and the chat list ``msgs``):
    decide(s, msgs)      -> {"input": <one of s["legal_actions"]["actions"][i]["input"]>, "reason": str} | None
    opener(s, msgs)      -> str, 1..50 words
    final_word(s, msgs)  -> str, 1..50 words (should name the player you vote for)
Optional (defaults are supplied if missing):
    vote_target(s, msgs) -> seat | None      commit(s, seat) -> None

The contract is verified when the engine is loaded: static signature checks plus a smoke test on synthetic
game states. Built-in engines skip the smoke test (set WEREWOLF_SKIP_SMOKE=1 to skip it for yours as well).
"""
import hashlib
import importlib.util
import inspect
import json
import os
import sys
from pathlib import Path

from . import brain

ENGINE_DIR = Path(os.environ.get("WEREWOLF_ENGINE_DIR") or Path(__file__).resolve().parent.parent / "engine")
BUILTIN_ENGINES = {"rules", "llm", "hybrid"}
REGISTRY = {}     # combinators: name -> factory(ctx, **cfg)


class PolicyContractError(Exception):
    pass


def register(name):
    """Decorator for framework-level factories (the combinators). Engines don't need it: just define create()."""
    def deco(fn):
        REGISTRY[name] = fn
        return fn
    return deco


# ---------------------------------------------------------------------------- base policy (rule defaults)
class BasePolicy:
    """Rule-based defaults. Subclass it and override only what you want to change."""

    def decide(self, s, msgs):
        return brain.decide(s, msgs)

    def opener(self, s, msgs):
        return brain.opener(s, msgs)

    def final_word(self, s, msgs):
        return brain.final_word(s, msgs)

    def vote_target(self, s, msgs):
        """Seat this policy would vote for today (None if unknown)."""
        return brain.vote_target(s, msgs)

    def commit(self, s, seat):
        """Told by a wrapper which seat the team committed to; default: ignore."""


HeuristicPolicy = BasePolicy


def day_key(s):
    """Cache key for per-day commitments: several seats of one session may run in one process."""
    return (s.get("session_id"), s.get("your_position"), (s.get("game_state") or {}).get("day"))


class Ctx:
    """What engines may need: a lazily created LLM client, a logger, and build() for sub-engines."""

    def __init__(self, backend=None, log=print):
        self.backend, self.log, self._llm = backend, log, None

    def llm_client(self):
        if self._llm is None:
            from .llm import make_client
            self._llm = make_client(self.backend)
        return self._llm

    def build(self, spec):
        return build(spec, self)


# ---------------------------------------------------------------------------- helpers shared by combinators
def _safe(fn, default=None, log=print, what="engine"):
    try:
        return fn()
    except Exception as e:  # a broken member must never stall the game
        log(f"{what} failed:", repr(e))
        return default


def _key(inp):
    return json.dumps(inp, sort_keys=True)


def sane(s, a, msgs=()):
    """Is legal action `a` (from brain.legal) acceptable for this seat? Mirrors the LLM guard rails."""
    info, me = brain.parse_observation(s.get("observation")), s.get("your_position")
    if a["seat"] is not None and a["seat"] == me and a["kind"] != "abstain":
        return False
    if info["role"] == "wolf" and a["seat"] in info["wolves"] and a["kind"] in ("kill", "vote to eliminate"):
        return False
    if a["kind"] == "investigate" and a["seat"] in info["checks"]:
        return False
    if a["kind"] == "vote to eliminate" and a["seat"] == brain.protected_seer(s, msgs):
        return False
    return True


# ---------------------------------------------------------------------------- contract validation
REQUIRED = {
    "decide": "decide(s, msgs) -> {'input': <a legal action input>, 'reason': str} | None",
    "opener": "opener(s, msgs) -> str (1..50 words)",
    "final_word": "final_word(s, msgs) -> str (1..50 words, names the vote)",
}
OPTIONAL = {"vote_target": "vote_target(s, msgs) -> seat | None", "commit": "commit(s, seat) -> None"}


def _accepts(fn, n):
    try:
        inspect.signature(fn).bind(*([None] * n))
        return True
    except TypeError:
        return False
    except ValueError:
        return True


def check_interface(p):
    problems = []
    for name, doc in REQUIRED.items():
        fn = getattr(p, name, None)
        if not callable(fn):
            problems.append(f"missing method: {doc}")
        elif not _accepts(fn, 2):
            problems.append(f"{name} must accept exactly (s, msgs)")
    for name, doc in OPTIONAL.items():
        fn = getattr(p, name, None)
        if fn is not None and (not callable(fn) or not _accepts(fn, 2)):
            problems.append(f"{name} must be callable with (s, msgs): {doc}")
    return problems


def synthetic_state(kind):
    n = 7
    roles = {
        "day_vote": ("Your role: VILLAGER\nYou do not know anyone else's role.", 1, ["Vote to eliminate"]),
        "night_wolf": ("Your role: WOLF\nYour fellow wolves: Player2", 1, ["Kill"]),
        "night_seer": ("Your role: SEER\nYou have not investigated anyone yet.", 1, ["Investigate"]),
    }
    obs, me, kinds = roles[kind]
    acts = []
    for k in kinds:
        for p in range(n):
            if p == me or (k == "Kill" and p == 2):
                continue
            acts.append({"action_id": str(p), "label": f"{k} Player{p}",
                         "input": {"session_id": "S", "action_id": str(p), "state_version": 5}})
    if "Vote to eliminate" in kinds:
        acts.append({"action_id": str(n), "label": "Abstain",
                     "input": {"session_id": "S", "action_id": str(n), "state_version": 5}})
    return {"session_id": "S", "state_version": 5, "phase": "moving", "observation": obs, "your_position": me,
            "players": [{"position": p, "name": f"n{p}", "agent_id": f"a{p}"} for p in range(n)],
            "game_state": {"day": 2, "phase": kind, "dead": [], "vote_history": [], "winner": None,
                           # like the real platform: players are NAMES, not seat numbers
                           "alive": [f"n{p} (Player{p}, Self-hosted)" for p in range(n)]},
            "legal_actions": {"actions": acts}, "messaging_seconds_left": None, "terminated_messaging": [],
            "eliminated": False, "is_terminal": False}


def smoke_test(p):
    problems = []
    msgs = [{"seq": 0, "sender": 3, "recipients": [], "type": "chat",
             "content": "I investigated Player0 and they are a villager."}]
    for kind in ("day_vote", "night_wolf", "night_seer"):
        s = synthetic_state(kind)
        legal_inputs = [a["input"] for a in s["legal_actions"]["actions"]]
        try:
            d = p.decide(s, msgs)
        except Exception as e:
            problems.append(f"decide raised {type(e).__name__} on a {kind} state: {e}")
            continue
        if d is None:
            continue
        if not isinstance(d, dict) or "input" not in d:
            problems.append(f"decide must return None or a dict with an 'input' key (got {type(d).__name__}) on {kind}")
        elif d["input"] not in legal_inputs:
            problems.append(f"decide returned an input that is not one of legal_actions[..]['input'] on {kind}")
    s = synthetic_state("day_vote")
    s["legal_actions"] = {"actions": []}              # discussion phase: speak first, nothing to click yet
    for name in ("opener", "final_word"):
        try:
            t = getattr(p, name)(s, msgs)
        except Exception as e:
            problems.append(f"{name} raised {type(e).__name__}: {e}")
            continue
        if not isinstance(t, str) or not t.strip():
            problems.append(f"{name} must return a non-empty str")
        elif len(t.split()) > 50:
            problems.append(f"{name} returned {len(t.split())} words; the platform allows at most 50")
    try:
        p.vote_target(s, msgs)
        p.commit(s, 3)
    except Exception as e:
        problems.append(f"vote_target/commit raised {type(e).__name__}: {e}")
    return problems


def validate_policy(p, smoke=True, source="engine"):
    problems = check_interface(p)
    if not problems and smoke and os.environ.get("WEREWOLF_SKIP_SMOKE") != "1":
        problems = smoke_test(p)
    if problems:
        raise PolicyContractError(
            f"{source} does not satisfy the policy contract:\n  - " + "\n  - ".join(problems)
            + "\nRequired: " + "; ".join(REQUIRED.values()))
    return p


class _Adapter:
    """Fills in the optional methods (vote_target, commit) and forwards everything else."""

    def __init__(self, inner, name):
        self._inner, self.name = inner, name

    def decide(self, s, msgs): return self._inner.decide(s, msgs)
    def opener(self, s, msgs): return self._inner.opener(s, msgs)
    def final_word(self, s, msgs): return self._inner.final_word(s, msgs)

    def vote_target(self, s, msgs):
        f = getattr(self._inner, "vote_target", None)
        return f(s, msgs) if callable(f) else brain.vote_target(s, msgs)

    def commit(self, s, seat):
        f = getattr(self._inner, "commit", None)
        if callable(f):
            f(s, seat)

    def __getattr__(self, item):
        return getattr(self._inner, item)


# ---------------------------------------------------------------------------- loading engine files
_MODULES = {}


def load_engine_module(path_or_name):
    """Execute an engine file (cached) and return its module. Accepts engine/<name>.py by bare name."""
    path = resolve_engine_path(path_or_name)
    if path is None:
        raise FileNotFoundError(f"no engine file for {path_or_name!r} (looked in {ENGINE_DIR})")
    key = str(path)
    if key not in _MODULES:
        root = str(path.parent.parent)
        if root not in sys.path:
            sys.path.insert(0, root)                  # so engine files can `import werewolf_agent`
        modname = "_ww_engine_" + hashlib.md5(key.encode()).hexdigest()[:8] + "_" + path.stem
        spec = importlib.util.spec_from_file_location(modname, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[modname] = mod
        try:
            spec.loader.exec_module(mod)
        except Exception as e:
            sys.modules.pop(modname, None)
            raise PolicyContractError(f"{path} failed to import: {type(e).__name__}: {e}") from e
        _MODULES[key] = mod
    return _MODULES[key]


def resolve_engine_path(name):
    p = Path(str(name))
    if p.suffix == ".py":
        return p.resolve() if p.is_file() else (ENGINE_DIR / p.name if (ENGINE_DIR / p.name).is_file() else None)
    f = ENGINE_DIR / f"{name}.py"
    return f.resolve() if f.is_file() else None


def list_engines():
    return sorted(f.stem for f in ENGINE_DIR.glob("*.py") if not f.name.startswith("_"))


def _call(factory, ctx, cfg):
    params = inspect.signature(factory).parameters
    kwargs = dict(cfg)
    if "ctx" in params:
        kwargs["ctx"] = ctx
    return factory(**kwargs)


def load_policy_file(path, ctx, cfg=None):
    path = resolve_engine_path(path)
    mod = load_engine_module(path)
    cfg = cfg or {}
    if callable(getattr(mod, "create", None)):
        obj = _call(mod.create, ctx, cfg)
    elif inspect.isclass(getattr(mod, "Policy", None)) or inspect.isclass(getattr(mod, "Engine", None)):
        cls = mod.Policy if inspect.isclass(getattr(mod, "Policy", None)) else mod.Engine
        obj = _call(cls, ctx, cfg)
    elif all(callable(getattr(mod, n, None)) for n in REQUIRED):
        obj = mod
    else:
        raise PolicyContractError(
            f"{path} defines no engine. Provide create(ctx, **cfg), or a class Policy/Engine, "
            f"or module-level decide/opener/final_word functions.")
    builtin = path.parent == ENGINE_DIR.resolve() and path.stem in BUILTIN_ENGINES
    problems = check_interface(obj)                  # required methods first, on the engine as written
    if problems:
        raise PolicyContractError(f"{path} does not satisfy the policy contract:\n  - " + "\n  - ".join(problems)
                                  + "\nRequired: " + "; ".join(REQUIRED.values()))
    if not (callable(getattr(obj, "vote_target", None)) and callable(getattr(obj, "commit", None))):
        obj = _Adapter(obj, path.stem)               # supply the optional methods, then smoke-test the result
    return validate_policy(obj, smoke=not builtin, source=str(path))


# ---------------------------------------------------------------------------- build from a spec
def _ensure_combinators():
    from . import combinators  # noqa: F401  (registers fallback/guarded/ensemble/split/by_role)


def load_spec(text):
    """Engine name / .py path -> {"type": ...}; a .json path or inline JSON -> that spec."""
    if text.lstrip().startswith("{"):
        return json.loads(text)
    if text.endswith(".json") and os.path.isfile(text):
        return json.load(open(text, encoding="utf-8"))
    return {"type": text}


def build(spec, ctx=None):
    ctx = ctx or Ctx()
    _ensure_combinators()
    if isinstance(spec, str):
        spec = load_spec(spec)
    typ, cfg = spec["type"], {k: v for k, v in spec.items() if k != "type"}
    if typ in REGISTRY:
        return REGISTRY[typ](ctx, **cfg)
    if resolve_engine_path(typ) is not None:
        return load_policy_file(typ, ctx, cfg)
    raise ValueError(f"unknown policy {typ!r}. Combinators: {sorted(REGISTRY)}. "
                     f"Engines in {ENGINE_DIR}: {list_engines()}. Or pass a path to your own .py file.")
