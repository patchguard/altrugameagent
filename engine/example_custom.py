"""Example custom engine: rules, but it never abstains and always speaks in the first person plural.

Run it with:  python -m werewolf_agent --match --policy example_custom
"""
from werewolf_agent import brain
from werewolf_agent.engine_base import BasePolicy


class Policy(BasePolicy):
    def decide(self, s, msgs):
        d = brain.decide(s, msgs)
        if d and any(a["kind"] == "abstain" and a["input"] == d["input"] for a in brain.legal(s)):
            t = self.vote_target(s, msgs)                        # rules abstained: pick the top suspect instead
            for a in brain.legal(s):
                if a["seat"] == t and a["kind"] == "vote to eliminate":
                    return {"input": a["input"], "reason": f"never abstain: vote Player{t}"}
        return d

    def opener(self, s, msgs):
        return "Let's share what we each know and decide together."
