"""TEMPLATE for your own engine. Copy to engine/my_engine.py, edit, run:  --policy my_engine

Files starting with "_" are not listed as engines. See werewolf_agent/engine_base.py for the full contract.
The contract is checked when the engine loads (signatures + a smoke test on synthetic game states).
"""
from werewolf_agent import brain
from werewolf_agent.engine_base import BasePolicy


class Policy(BasePolicy):          # BasePolicy gives rule-based defaults; override what you need
    def decide(self, s, msgs):
        # s: game state dict; msgs: chat list.  brain.legal(s) lists the legal actions:
        #    [{"kind": "vote to eliminate"|"kill"|"investigate"|"abstain", "seat": int|None, "input": {...}}]
        # Return one of their ["input"] dicts (never invent one), or None to let the framework fall back.
        return brain.decide(s, msgs)            # <- replace with your own logic

    def opener(self, s, msgs):
        return "Morning everyone. Let's hear claims before we vote."     # 1..50 words

    def final_word(self, s, msgs):
        t = self.vote_target(s, msgs)                                    # keep speech and vote consistent
        return f"I vote Player{t}." if t is not None else "I will vote by the evidence."


# Alternatives the loader also accepts:  def create(ctx, **cfg): ...  or module-level decide/opener/final_word.
