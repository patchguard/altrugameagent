import argparse, os
from .runtime import run, FatalError


def load_env(path=".env"):
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--match", action="store_true")
    p.add_argument("--tournament", action="store_true")
    p.add_argument("--llm", action="store_true", help="shortcut for --policy llm")
    p.add_argument("--policy", help="decision engine: a name in engine/ (rules, llm, hybrid, ...) | path/to/engine.py | spec.json | inline JSON")
    p.add_argument("--list-engines", action="store_true", help="list the engines in engine/ and the combinators, then exit")
    p.add_argument("--backend", choices=["anthropic", "claude-code", "openai"], help="LLM backend (default: LLM_BACKEND or anthropic)")
    p.add_argument("--llm-check", action="store_true", help="send a test prompt to the local LLM and exit")
    a = p.parse_args()
    load_env()
    if a.list_engines:
        from .engine_base import list_engines, ENGINE_DIR, _ensure_combinators, REGISTRY
        _ensure_combinators()
        print("engines in", ENGINE_DIR, ":", ", ".join(list_engines()))
        print("combinators:", ", ".join(sorted(REGISTRY)))
        return
    ctx = ({"testing"} if a.match else set()) | ({"tournament"} if a.tournament else set())
    policy = None
    if a.llm_check:
        from .llm import make_client
        c = make_client(a.backend)
        print(f"{type(c).__name__} model={c.model} base={c.base_url} ->", c.chat("You are terse.", "Say OK.", timeout=60, max_tokens=20))
        return
    spec = a.policy or ("llm" if a.llm else None)
    if spec:
        from .engine_base import build, Ctx, PolicyContractError
        try:
            policy = build(spec, Ctx(a.backend))
        except (PolicyContractError, ValueError, FileNotFoundError) as e:
            raise SystemExit(f"cannot load --policy {spec!r}: {e}")
        print("policy:", type(policy).__name__)
    if not (a.check or ctx):
        p.error("choose --check, --match and/or --tournament")
    try:
        run(ctx, check=a.check, policy=policy)
    except FatalError as e:
        raise SystemExit(f"fatal: {e}")
    except KeyboardInterrupt:
        pass


main()
