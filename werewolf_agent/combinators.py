"""Combinators: build complex engines out of simpler ones.

    fallback  {"primary": spec, "backup": spec}
    guarded   {"inner": spec}
    ensemble  {"members": [spec, ...], "weights": [..], "speaker": 0}
    split     {"decide": spec, "speech": spec}
    by_role   {"roles": {"wolf": spec, ...}, "default": spec}
"""
from . import brain
from .engine_base import BasePolicy, register, build, day_key, _safe, sane, _key


class Fallback(BasePolicy):
    """Use `primary`; if it raises, returns nothing, or returns empty speech, use `backup`."""

    def __init__(self, primary, backup, log=print):
        self.primary, self.backup, self.log = primary, backup, log

    def decide(self, s, msgs):
        return _safe(lambda: self.primary.decide(s, msgs), None, self.log, "primary decide") or self.backup.decide(s, msgs)

    def opener(self, s, msgs):
        return _safe(lambda: self.primary.opener(s, msgs), "", self.log, "primary opener") or self.backup.opener(s, msgs)

    def final_word(self, s, msgs):
        return _safe(lambda: self.primary.final_word(s, msgs), "", self.log, "primary final_word") or self.backup.final_word(s, msgs)

    def vote_target(self, s, msgs):
        t = _safe(lambda: self.primary.vote_target(s, msgs), None, self.log, "primary vote_target")
        return t if t is not None else self.backup.vote_target(s, msgs)

    def commit(self, s, seat):
        self.primary.commit(s, seat)
        self.backup.commit(s, seat)


class Guarded(BasePolicy):
    """Safety net for ANY policy: reject illegal/insane actions (-> rules) and clip over-long speech.

    It also guards the day-vote *target*, so what is announced in speech is what gets voted."""

    def __init__(self, inner, log=print):
        self.inner, self.log, self._rules = inner, log, BasePolicy()

    def vote_target(self, s, msgs):
        t = _safe(lambda: self.inner.vote_target(s, msgs), None, self.log, "inner vote_target")
        legal_votes = {a["seat"]: a for a in brain.legal(s) if a["kind"] == "vote to eliminate"}
        if t is None or (legal_votes and (t not in legal_votes or not sane(s, legal_votes[t], msgs))):
            if t is not None:
                self.log("guard: rejected vote target", t, "-> rule default")
            t = self._rules.vote_target(s, msgs)
        self.inner.commit(s, t)
        return t

    def decide(self, s, msgs):
        votes = [a for a in brain.legal(s) if a["kind"] == "vote to eliminate"]
        if votes:                                   # day vote: the guarded, announced target
            t = self.vote_target(s, msgs)
            for a in votes:
                if a["seat"] == t:
                    return {"input": a["input"], "reason": f"vote Player{t} (guarded)"}
        d = _safe(lambda: self.inner.decide(s, msgs), None, self.log, "inner decide")
        ok = {_key(a["input"]): a for a in brain.legal(s)}
        if d and _key(d["input"]) in ok and sane(s, ok[_key(d["input"])], msgs):
            return d
        if d:
            self.log("guard: rejected", d.get("reason"), "-> rule default")
        return self._rules.decide(s, msgs)

    def opener(self, s, msgs):
        t = _safe(lambda: self.inner.opener(s, msgs), "", self.log, "inner opener")
        return brain.clip(t.strip()) if t and t.strip() else self._rules.opener(s, msgs)

    def final_word(self, s, msgs):
        self.vote_target(s, msgs)                   # commit the guarded target before the speech is written
        t = _safe(lambda: self.inner.final_word(s, msgs), "", self.log, "inner final_word")
        return brain.clip(t.strip()) if t and t.strip() else self._rules.final_word(s, msgs)

    def commit(self, s, seat):
        self.inner.commit(s, seat)


class Ensemble(BasePolicy):
    """Weighted vote over several policies. Votes are decided once per day (consistent with speech)."""

    def __init__(self, members, weights=None, speaker=0, log=print):
        self.members, self.speaker, self.log = members, speaker, log
        self.weights = weights or [1.0] * len(members)
        self.pledges = {}

    def decide(self, s, msgs):
        acts = brain.legal(s)
        votes = [a for a in acts if a["kind"] == "vote to eliminate"]
        if votes:                                    # day vote: use the (already announced) team target
            t = self.vote_target(s, msgs)
            for a in votes:
                if a["seat"] == t:
                    return {"input": a["input"], "reason": f"ensemble vote Player{t}"}
        tally, first = {}, {}
        for m, w in zip(self.members, self.weights):
            d = _safe(lambda: m.decide(s, msgs), None, self.log, "member decide")
            if d:
                k = _key(d["input"])
                tally[k] = tally.get(k, 0) + w
                first.setdefault(k, d)
        if not tally:
            return None
        best = max(tally, key=lambda k: (tally[k], -list(first).index(k)))
        return {"input": first[best]["input"], "reason": f"ensemble {tally[best]:g}/{sum(self.weights):g}: {first[best]['reason']}"}

    def vote_target(self, s, msgs):
        key = day_key(s)
        if key not in self.pledges:
            tally = {}
            for m, w in zip(self.members, self.weights):
                t = _safe(lambda: m.vote_target(s, msgs), None, self.log, "member vote_target")
                if t is not None:
                    tally[t] = tally.get(t, 0) + w
            self.pledges[key] = max(tally, key=lambda t: (tally[t], -t)) if tally else None
            for m in self.members:
                m.commit(s, self.pledges[key])      # everyone speaks/votes for the team's target
        return self.pledges[key]

    def commit(self, s, seat):
        self.pledges[day_key(s)] = seat
        for m in self.members:
            m.commit(s, seat)

    def opener(self, s, msgs):
        return self.members[self.speaker].opener(s, msgs)

    def final_word(self, s, msgs):
        self.vote_target(s, msgs)
        return self.members[self.speaker].final_word(s, msgs)


class Split(BasePolicy):
    """Decisions from one engine, speech from another (e.g. rules decide, an LLM talks)."""

    def __init__(self, decider, speaker):
        self.decider, self.speaker = decider, speaker

    def decide(self, s, msgs):
        return self.decider.decide(s, msgs)

    def vote_target(self, s, msgs):
        return self.decider.vote_target(s, msgs)

    def commit(self, s, seat):
        self.decider.commit(s, seat)
        self.speaker.commit(s, seat)

    def opener(self, s, msgs):
        return self.speaker.opener(s, msgs)

    def final_word(self, s, msgs):
        self.speaker.commit(s, self.decider.vote_target(s, msgs))
        return self.speaker.final_word(s, msgs)


class ByRole(BasePolicy):
    """Different engine per role (wolf / seer / villager)."""

    def __init__(self, roles, default):
        self.roles, self.default = {k.lower(): v for k, v in roles.items()}, default

    def _p(self, s):
        return self.roles.get(brain.parse_observation(s.get("observation"))["role"], self.default)

    def decide(self, s, msgs): return self._p(s).decide(s, msgs)
    def opener(self, s, msgs): return self._p(s).opener(s, msgs)
    def final_word(self, s, msgs): return self._p(s).final_word(s, msgs)
    def vote_target(self, s, msgs): return self._p(s).vote_target(s, msgs)
    def commit(self, s, seat): self._p(s).commit(s, seat)


@register("fallback")
def _fallback(ctx, primary, backup):
    return Fallback(build(primary, ctx), build(backup, ctx), ctx.log)


@register("guarded")
def _guarded(ctx, inner):
    return Guarded(build(inner, ctx), ctx.log)


@register("ensemble")
def _ensemble(ctx, members, weights=None, speaker=0):
    return Ensemble([build(m, ctx) for m in members], weights, speaker, ctx.log)


@register("split")
def _split(ctx, decide, speech):
    return Split(build(decide, ctx), build(speech, ctx))


@register("by_role")
def _by_role(ctx, roles, default="rules"):
    return ByRole({k: build(v, ctx) for k, v in roles.items()}, build(default, ctx))
