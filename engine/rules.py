"""Rules engine  (--policy rules)

No LLM, no network: deterministic and instant. Decisions come from werewolf_agent.brain (evidence scores over
seer claims, votes and checks); speech uses templates. This is the baseline every other engine falls back to.
"""
from werewolf_agent.engine_base import BasePolicy


class RulesPolicy(BasePolicy):
    """BasePolicy already *is* the rules engine; subclass it and override a method to customise."""


def create(ctx):
    return RulesPolicy()
