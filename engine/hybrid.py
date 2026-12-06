"""Hybrid engine  (--policy hybrid)

guarded( fallback( ensemble([llm x N, rules], weights=[1, ..., rules_weight]), rules ) )

* ensemble: N independent LLM samples and the rule engine each propose a vote target / action; weights are
  added up and the largest total wins (2 agreeing LLMs = 2.0 beat the rules' 1.5; if the LLMs split, rules decide).
* fallback: if the whole ensemble fails, the plain rules play.
* guarded:  every move is checked once more (legal? not an ally? not a lone unrefuted seer?) and speech is clipped.

Note: sampling only averages out *random* LLM errors. Systematic bias (e.g. following a wolf-led pile-on) hits all
samples alike, which is why the hard guard rules matter more than N.

Config:  {"type": "hybrid", "llm_members": 2, "rules_weight": 1.5}
"""
from werewolf_agent.combinators import Ensemble, Fallback, Guarded


def create(ctx, llm_members=2, rules_weight=1.5, **llm_kw):
    llms = [ctx.build({"type": "llm", **llm_kw}) for _ in range(llm_members)]
    ensemble = Ensemble(llms + [ctx.build("rules")], [1.0] * llm_members + [rules_weight], log=ctx.log)
    return Guarded(Fallback(ensemble, ctx.build("rules"), ctx.log), ctx.log)
