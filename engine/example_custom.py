"""TUTORIAL ENGINE - "Follow the Seer".  Read this file top to bottom, then copy it to engine/my_engine.py.

    python -m werewolf_agent --check --policy example_custom      # loads it and runs the contract checks
    python -m werewolf_agent --match --policy example_custom      # plays real games with it

This file is complete and self-contained: it imports nothing from the framework. The only things the framework
needs from you are the 5 steps below. Everything else (how you read the board, what you value, what you say) is yours.

  STEP 1  The contract     what the framework calls, what it expects back
  STEP 2  Read the board   turn the game-state dict into the few facts your strategy needs
  STEP 3  decide()         pick ONE legal action
  STEP 4  Speech           opener() / final_word(): <= 50 words, and the vote you announce must be the vote you cast
  STEP 5  create()         the entry point the loader calls

The strategy (deliberately simple, so the structure stays visible):
  seer      check the lowest-numbered unchecked player; vote any checked wolf
  wolf      never touch an ally; kill / vote the lowest-numbered other player
  villager  follow a seer's "wolf" result if someone reported one, else join the most-announced vote, else Player0
  all       never abstain
"""
import re

# =====================================================================================================
# STEP 1 - THE CONTRACT
# =====================================================================================================
# The framework calls these on your policy object. `s` is the game state (a dict), `msgs` the chat so far.
#
#   decide(s, msgs)      -> {"input": <exactly one of s["legal_actions"]["actions"][i]["input"]>, "reason": str}
#                           or None (None = "no opinion", the framework then plays a safe default)
#   opener(s, msgs)      -> str, 1..50 words. Said early in the day discussion.
#   final_word(s, msgs)  -> str, 1..50 words. Said just before voting: name who you vote for.
#
# Optional extras (leave them out and the framework supplies defaults):
#   vote_target(s, msgs) -> int seat | None    who you would vote for today
#   commit(s, seat)      -> None               a wrapper tells you which seat the whole team settled on
#   kill_target(s, msgs) -> int seat | None    wolf night target, used for the private wolf chat
#
# The loader checks all of this BEFORE a game starts (signatures + a smoke test on made-up states), and tells
# you exactly what is wrong if the file does not comply.
#
# What `s` looks like (the parts used here):
#   s["your_position"]            my seat number (0-based int)
#   s["observation"]              text: "Your role: WOLF", "Your fellow wolves: Player2",
#                                 "Your investigations: Player3 is wolf, Player2 is villager", "Day 2 ..."
#   s["game_state"]["alive"]      players still alive - NAMES like "x (Player3, Self-hosted)", resolve with seat_of()
#   s["legal_actions"]["actions"] [{"label": "Vote to eliminate Player4", "input": {...}}, ...]
#                                 labels: "Kill PlayerN" / "Investigate PlayerN" / "Vote to eliminate PlayerN" / "Abstain"
# msgs: [{"sender": seat, "type": "chat"|"terminate", "content": str, ...}, ...]
SEAT = re.compile(r"Player\s*(\d+)", re.I)
LABEL = re.compile(r"^(Kill|Investigate|Vote to eliminate)\s+Player\s*(\d+)$", re.I)
SEER_REPORT = re.compile(r"\bI\s+(?:investigated|checked)\s+Player\s*(\d+)\b[^.!?\n]{0,40}?\b(?:is|are)\s+(?:a\s+)?(wolf|werewolf)",
                         re.I)
ANNOUNCED_VOTE = re.compile(r"\bvote\s+(?:for\s+)?Player\s*(\d+)", re.I)


def seat_of(x):
    """Turn whatever the platform uses to name a player into a seat number.

    Careful: s["game_state"]["alive"] holds player NAMES like "patchguard (Player0, Self-hosted)", not ints.
    Never format such an entry straight into your speech - always resolve it to a seat first.
    """
    if isinstance(x, int):
        return x
    m = re.search(r"Player\s*(\d+)", str(x))
    return int(m.group(1)) if m else (int(x) if str(x).isdigit() else None)


class Policy:
    def __init__(self):
        self.pledge = {}      # (session, my seat, day) -> seat I announced; keeps speech and vote consistent

    # =================================================================================================
    # STEP 2 - READ THE BOARD
    # =================================================================================================
    def facts(self, s, msgs):
        """Boil the state down to what the strategy needs. Keep this small and explicit."""
        obs = s.get("observation") or ""
        role = (re.search(r"Your role:\s*(\w+)", obs) or [None, ""])[1].lower()          # wolf / seer / villager
        line = re.search(r"Your fellow wolves:\s*(.*)", obs)
        allies = [int(x) for x in SEAT.findall(line.group(1))] if line else []
        checked = {}                                                                     # seat -> "wolf"/"villager"
        if "Your investigations:" in obs:
            text = obs.split("Your investigations:")[1].splitlines()[0]
            for seat, kind in re.findall(r"Player\s*(\d+)\s+is\s+(wolf|villager)", text, re.I):
                checked[int(seat)] = kind.lower()
        me = s["your_position"]
        reported_wolves = []                                    # wolves named by someone who says they are the seer
        for m in msgs:
            if isinstance(m.get("sender"), int) and m["sender"] != me:
                reported_wolves += [int(x) for x, _ in SEER_REPORT.findall(m.get("content") or "")]
        announced = {}                                          # seat -> how many others announced voting for it
        for m in msgs:
            if isinstance(m.get("sender"), int) and m["sender"] != me:
                for x in ANNOUNCED_VOTE.findall(m.get("content") or ""):
                    announced[int(x)] = announced.get(int(x), 0) + 1
        gs = s.get("game_state") or {}
        return {"me": me, "role": role, "allies": allies, "checked": checked, "reported_wolves": reported_wolves,
                "announced": announced, "day": gs.get("day"),
                "alive": [x for x in (seat_of(a) for a in gs.get("alive") or []) if x is not None]}

    def legal(self, s):
        """[(kind, seat, input)] for every legal action; kind is kill / investigate / vote to eliminate / abstain."""
        out = []
        for a in (s.get("legal_actions") or {}).get("actions", []):
            m = LABEL.match((a.get("label") or "").strip())
            kind = m.group(1).lower() if m else ("abstain" if "abstain" in (a.get("label") or "").lower() else "other")
            out.append((kind, int(m.group(2)) if m else None, a["input"]))
        return out

    # =================================================================================================
    # STEP 3 - DECIDE: choose a seat, then return the matching legal action
    # =================================================================================================
    def pick_vote(self, f, seats):
        """Which of `seats` to vote for. This is the whole strategy - replace it with your own idea."""
        seats = [p for p in seats if p != f["me"]]
        if f["role"] == "wolf":
            seats = [p for p in seats if p not in f["allies"]]          # rule 1: wolves never hit their own side
        known_wolves = [p for p, k in f["checked"].items() if k == "wolf" and p in seats]
        if f["role"] == "seer" and known_wolves:                         # rule 2: a seer trusts its own checks
            return known_wolves[0]
        if f["role"] == "villager":
            named = [p for p in f["reported_wolves"] if p in seats]
            if named:                                                    # rule 3: follow a reported wolf
                return named[0]
            popular = sorted(seats, key=lambda p: (-f["announced"].get(p, 0), p))
            return popular[0] if popular else None                       # rule 4: join the crowd, else lowest seat
        return min(seats) if seats else None

    def decide(self, s, msgs):
        f, acts = self.facts(s, msgs), self.legal(s)
        if not acts:
            return None

        def action_for(kind, seat):
            return next((i for k, p, i in acts if k == kind and p == seat), None)

        investigate = [p for k, p, _ in acts if k == "investigate" and p not in f["checked"] and p != f["me"]]
        if investigate:                                                  # night, I am the seer
            seat = min(investigate)
            return {"input": action_for("investigate", seat), "reason": f"investigate Player{seat}"}

        kills = [p for k, p, _ in acts if k == "kill" and p not in f["allies"] and p != f["me"]]
        if kills:                                                        # night, I am a wolf
            seat = min(kills)
            return {"input": action_for("kill", seat), "reason": f"kill Player{seat}"}

        voteable = [p for k, p, _ in acts if k == "vote to eliminate"]
        if voteable:                                                     # day vote
            seat = self.pledge.get(self.key(s))                          # what I said I would vote, if I spoke yet
            if seat not in voteable:
                seat = self.pick_vote(f, voteable)
            if seat is not None:
                return {"input": action_for("vote to eliminate", seat), "reason": f"vote Player{seat}"}
        return {"input": acts[0][2], "reason": "fallback: first legal action"}      # never return an illegal input

    # =================================================================================================
    # STEP 4 - SPEECH: short, honest to your role, and consistent with your vote
    # =================================================================================================
    def key(self, s):
        return (s.get("session_id"), s.get("your_position"), (s.get("game_state") or {}).get("day"))

    def vote_target(self, s, msgs):
        f = self.facts(s, msgs)
        return self.pledge.get(self.key(s)) or self.pick_vote(f, [p for k, p, _ in self.legal(s) if k == "vote to eliminate"]
                                                               or f["alive"] or [])

    def commit(self, s, seat):
        if seat is not None:
            self.pledge[self.key(s)] = seat

    def opener(self, s, msgs):
        f = self.facts(s, msgs)
        if f["role"] == "seer" and f["checked"]:
            seat, kind = list(f["checked"].items())[-1]
            return f"I am the seer. I investigated Player{seat} and Player{seat} is a {kind}."
        # A wolf must never talk like a wolf: no role words, no hints about allies.
        return "Let's hear every claim and follow the evidence before we vote."

    def final_word(self, s, msgs):
        seat = self.vote_target(s, msgs)
        if seat is None:
            return "I will vote by the evidence."
        self.commit(s, seat)                  # the vote cast later reads this pledge, so words and vote always agree
        return f"I vote Player{seat}. Please join me so the vote does not split."


# =====================================================================================================
# STEP 5 - THE ENTRY POINT
# =====================================================================================================
# The loader looks for create(ctx, **cfg) first. `ctx` offers ctx.llm_client() if you want a language model, and
# ctx.build("rules") to reuse another engine as a building block. Settings from a --policy JSON spec arrive as
# keyword arguments:  --policy '{"type": "example_custom"}'
def create(ctx=None):
    return Policy()
