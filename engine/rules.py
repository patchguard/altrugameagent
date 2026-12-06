"""Rules engine  (--policy rules)

A complete, self-contained Werewolf player: no LLM, no network, deterministic, instant.
This file imports NOTHING from the framework - parsing, evidence scoring, per-role strategy and speech are all
implemented here, so you can copy it as the starting point of your own engine.

Game model (platform docs): 7 seats named PlayerN (0-based): 2 wolves, 1 seer, 4 villagers. Night 1 nobody is
killed but the seer investigates, so on day d a real seer has at most d results. Wolves win when wolves >= villagers.

Strategy
  seer     investigates the most suspicious unchecked player; announces itself and its results in speech;
           always votes a checked wolf; never votes a player it cleared.
  villager trusts a lone, unrefuted seer claim (a real seer is the town's best asset), votes the most suspicious
           player otherwise; a claim that accuses *me* (I know I'm a villager) is a proven lie.
  wolf     never targets an ally; kills the seer claimant (else the most trusted player); blends in with neutral,
           evidence-flavoured speech; never mentions roles it should not know.
  all      keep speech and vote consistent: the vote announced in the final word is the vote that is cast.

Evidence (all weights are tunable: {"type": "rules", "rival_claim": 3.0} in a --policy spec)
  vote history (backing a villager out / voting a wolf out), seer claims (lone / rival / over-claimed / refuted /
  accusing me), my own checks, declared votes, silence.

Contract (see werewolf_agent/engine_base.py): decide / opener / final_word (+ optional vote_target / commit /
kill_target), all taking (s, msgs): s = game state dict, msgs = chat messages.
"""
import re

WEIGHTS = {
    "rival_claim": 2.0,        # a seer claimant when someone else also claims
    "lone_claim": -1.0,        # the only seer claimant (more likely real)
    "overclaim": 3.0,          # reports more results than nights that have passed
    "refuted": 3.0,            # reports a result contradicted by a revealed role
    "accuse_me": 6.0,          # (villager) a claimant says I am a wolf: they lie
    "clear_me": -1.5,          # (villager) a claimant clears me
    "fake_vs_seer": 8.0,       # (seer) anybody else claiming seer is fake
    "wolf_hit": 6.0,           # a trusted claim names this player a wolf
    "villager_clear": -4.0,    # a trusted claim names this player a villager
    "lone_trust": 0.6,         # discount on an unconfirmed lone claim
    "voted_good": 1.5,         # voted out a villager/seer earlier
    "voted_wolf": -1.5,        # voted out a wolf earlier
    "abstained": 0.7,
    "silent": 0.3,             # has said nothing at all
    "declared_vote": 0.4,      # per distinct player who announced a vote for them
    "abstain_below": -1.0,     # abstain (non-wolf) when even the best target scores this low
    "wolf_claimer": 1.5,       # (wolf) any seer claimant is a danger
    "wolf_claimer_accuses": 3.0,   # (wolf) ... more so if it accuses one of us
}

SEAT = re.compile(r"Player\s*(\d+)", re.I)
LIST = r"Player\s*\d+(?:\s*(?:,|and|&)\s*Player\s*\d+)*"
SEER_SAYS = re.compile(r"\bI(?:'m| am)\s+(?:the\s+|a\s+)?seer\b", re.I)
RESULT_LIST = re.compile(rf"({LIST})\s*(?:is|are|=|:)\s*(?:a\s+|both\s+)?(werewolf|wolf|villager)s?\b", re.I)
RESULT_VERB = re.compile(r"\b(?:investigated|checked|inspected|scanned)\s+Player\s*(\d+)\b[^.!?\n]{0,40}?"
                         r"\b(?:is|are|=|:|was)\s*(?:a\s+)?(werewolf|wolf|villager)s?\b", re.I)
CHECKED = re.compile(r"\bI\s+(?:investigated|checked|inspected|scanned)\b", re.I)
FOUND = re.compile(rf"\bI(?:'ve|\s+have)?\s+(?:found(?:\s+out)?|learned|discovered|confirmed|verified|know|got)\s+"
                   rf"(?:that\s+)?{LIST}\s+(?:is|are)\s+(?:a\s+|both\s+)?(?:werewolf|wolf|villager)", re.I)
SAW = re.compile(rf"\bI\s+saw\s+{LIST}\s+(?:is|are)\b", re.I)
VOTE = re.compile(r"vote\s+(?:for\s+|to eliminate\s+)?Player\s*(\d+)", re.I)
KILL = re.compile(r"Kill\s+Player\s*(\d+)", re.I)
LABEL = re.compile(r"^(Kill|Investigate|Vote to eliminate)\s+Player\s*(\d+)$", re.I)
MAX_WORDS = 45        # the platform allows 50


# ----------------------------------------------------------------------------------------------- parsing
def seat_of(x, players=()):
    """seat int / 'PlayerN' / player name / agent id / 'Name (PlayerN, AWS)'  ->  seat number."""
    if isinstance(x, int):
        return x
    if x is None:
        return None
    x = str(x).strip()
    if x.isdigit():
        return int(x)
    m = SEAT.fullmatch(x)
    if m:
        return int(m.group(1))
    for p in players or []:
        if x in (p.get("name"), p.get("agent_id")):
            return p["position"]
    m = re.search(r"\(Player\s*(\d+)", x)
    return int(m.group(1)) if m else None


def parse_observation(obs):
    obs = obs or ""
    m = re.search(r"Your role:\s*([A-Za-z]+)", obs)
    wolves = []
    m2 = re.search(r"Your fellow wolves:\s*(.*)", obs)
    if m2:
        wolves = [int(x) for x in SEAT.findall(m2.group(1))]
    checks = {}
    if "Your investigations:" in obs:
        line = obs.split("Your investigations:")[1].splitlines()[0]
        for seat, kind in re.findall(r"Player\s*(\d+)\s+is\s+(wolf|villager)", line, re.I):
            checks[int(seat)] = kind.lower()
    day = re.search(r"\bDay\s+(\d+)", obs)
    return {"role": m.group(1).lower() if m else None, "wolves": wolves, "checks": checks,
            "revealed": {int(a): b.lower() for a, b in re.findall(r"Player\s*(\d+)\s+was\s+(\w+)", obs)},
            "day": int(day.group(1)) if day else None}


def legal_actions(s):
    la = s.get("legal_actions") or {}
    acts = la.get("actions", []) if isinstance(la, dict) else la
    out = []
    for a in acts:
        label = (a.get("label") or "").strip()
        m = LABEL.match(label)
        kind = m.group(1).lower() if m else ("abstain" if "abstain" in label.lower() else "other")
        out.append({"kind": kind, "seat": int(m.group(2)) if m else None, "input": a["input"], "label": label})
    return out


def alive_seats(s):
    players, gs = s.get("players") or [], s.get("game_state") or {}
    if gs.get("alive") is not None:
        out = [x for x in (seat_of(a, players) for a in gs["alive"]) if x is not None]
        if out:
            return out
    dead = {seat_of(d.get("player"), players) for d in gs.get("dead", [])}
    return [p["position"] for p in players if p["position"] not in dead]


def results_in(text):
    """{seat: 'wolf'|'villager'} for seer-style statements in one message."""
    out = {}
    for lst, kind in RESULT_LIST.findall(text):
        for seat in SEAT.findall(lst):
            out[int(seat)] = "wolf" if kind.lower().endswith("wolf") else "villager"
    for seat, kind in RESULT_VERB.findall(text):
        out[int(seat)] = "wolf" if kind.lower().endswith("wolf") else "villager"
    return out


def claims_in(msgs, me):
    """{claimer: {seat: result}} - players saying they are the seer, or reporting a first-person check result."""
    claims = {}
    for m in msgs:
        sender, text = m.get("sender"), m.get("content", "") or ""
        if isinstance(sender, int) and sender != me and (
                SEER_SAYS.search(text) or CHECKED.search(text) or FOUND.search(text) or SAW.search(text)):
            claims.setdefault(sender, {}).update(results_in(text))
    return claims


def announced_votes(msgs, me):
    """{voter: target} from 'I vote PlayerN' style chat (latest wins), excluding my own."""
    votes = {}
    for m in msgs:
        found = VOTE.findall(m.get("content", "") or "")
        if found and isinstance(m.get("sender"), int) and m["sender"] != me:
            votes[m["sender"]] = int(found[-1])
    return votes


def clip(text, n=MAX_WORDS):
    return " ".join(text.split()[:n])


# ----------------------------------------------------------------------------------------------- the engine
class RulesPolicy:
    def __init__(self, **overrides):
        unknown = set(overrides) - set(WEIGHTS)
        if unknown:
            raise ValueError(f"unknown rules weight(s) {sorted(unknown)}; valid: {sorted(WEIGHTS)}")
        self.w = {**WEIGHTS, **{k: float(v) for k, v in overrides.items()}}
        self.pledges = {}                       # (session, seat, day) -> seat I announced voting for

    # ---- reading the game ------------------------------------------------------------------------
    def read(self, s, msgs):
        """Everything the decisions need, derived once per call."""
        players, gs = s.get("players") or [], s.get("game_state") or {}
        info = parse_observation(s.get("observation"))
        me, alive = s.get("your_position"), alive_seats(s)
        revealed = dict(info["revealed"])
        for d in gs.get("dead", []):
            seat = seat_of(d.get("player"), players)
            if seat is not None and d.get("role"):
                revealed[seat] = str(d["role"]).lower()
        day = max(gs.get("day") or info["day"] or 1, 1)
        f = {"me": me, "role": info["role"], "wolves": info["wolves"], "checks": info["checks"],
             "revealed": revealed, "alive": alive, "others": [p for p in alive if p != me], "day": day,
             "players": players, "history": gs.get("vote_history", []), "msgs": msgs,
             "claims": claims_in(msgs, me), "votes": announced_votes(msgs, me),
             "spoke": {m["sender"] for m in msgs if isinstance(m.get("sender"), int) and m.get("type") == "chat"},
             "allies": [w for w in info["wolves"] if w in alive]}
        f["flags"] = self.claim_flags(f)
        f["protected"] = self.protected_seer(f)
        f["score"], f["why"] = self.suspicion(f)
        return f

    def claim_flags(self, f):
        """{claimer: set(flags)} - reasons a seer claim cannot be taken at face value."""
        flags = {}
        for c, res in f["claims"].items():
            fl = set()
            if len(res) > f["day"]:
                fl.add("overclaim")                     # more results than nights so far
            for seat, kind in res.items():
                rev = f["revealed"].get(seat)
                if rev and (kind == "wolf") != (rev in ("wolf", "werewolf")):
                    fl.add("refuted")
                if f["role"] == "seer" and seat in f["checks"] and f["checks"][seat] != kind:
                    fl.add("refuted")
            if f["role"] == "villager" and res.get(f["me"]) == "wolf":
                fl.add("accuses_me")                    # I know I am no wolf
            flags[c] = fl
        return flags

    def protected_seer(self, f):
        """Lone, unflagged, living seer claimant that a villager must not vote for (else None)."""
        if f["role"] in ("wolf", "seer") or len(f["claims"]) != 1:
            return None
        c = next(iter(f["claims"]))
        if c not in f["alive"] or c in f["revealed"] or f["flags"].get(c) or f["checks"].get(c) == "wolf":
            return None
        return c

    def suspicion(self, f):
        w, me, role = self.w, f["me"], f["role"]
        score = {p: 0.0 for p in f["others"]}
        why = {p: [] for p in score}

        def add(seat, pts, reason):
            if seat in score and pts:
                score[seat] += pts
                why[seat].append((abs(pts), reason))

        for h in f["history"]:
            for voter, target in (h.get("votes") or {}).items():
                v, t = seat_of(voter, f["players"]), seat_of(target, f["players"])
                if t is None:
                    add(v, w["abstained"], "abstained when it mattered")
                elif f["revealed"].get(t) in ("villager", "seer"):
                    add(v, w["voted_good"], f"voted out Player{t}, a good player")
                elif f["revealed"].get(t) in ("wolf", "werewolf"):
                    add(v, w["voted_wolf"], f"voted out wolf Player{t}")

        n = len(f["claims"])
        for c, res in f["claims"].items():
            fl, trusted = f["flags"][c], f["revealed"].get(c) == "seer"
            if role == "wolf":
                hit = any(res.get(a) == "wolf" for a in f["allies"])
                add(c, w["wolf_claimer_accuses"] if hit else w["wolf_claimer"], "claims seer")
                continue
            if role == "seer":
                add(c, w["fake_vs_seer"], "claims seer but I am the seer")
                continue
            if not trusted:
                add(c, w["rival_claim"] if n > 1 else w["lone_claim"], "rival seer claim" if n > 1 else "lone seer claim")
                for flag, key, text in (("overclaim", "overclaim", "more results than possible"),
                                        ("refuted", "refuted", "a reported result is contradicted"),
                                        ("accuses_me", "accuse_me", "calls me a wolf, which I know is false")):
                    if flag in fl:
                        add(c, w[key], text)
                if res.get(me) == "villager":
                    add(c, w["clear_me"], "cleared me")
            if (trusted or n == 1) and not fl:
                for seat, kind in res.items():
                    pts = w["wolf_hit"] if kind == "wolf" else w["villager_clear"]
                    add(seat, pts * (1.0 if trusted else w["lone_trust"]),
                        f"Player{c}'s seer result says {kind}")

        for seat, kind in f["checks"].items():                 # my own investigations are certain
            add(seat, 100 if kind == "wolf" else -100, f"my check: {kind}")
        if role == "wolf":
            for a in f["allies"]:
                add(a, -100, "ally")
        spoke = f["spoke"]
        if spoke:
            for p in score:
                if p not in spoke:
                    add(p, w["silent"], "has said nothing")
        for target in set(f["votes"].values()):
            backers = sum(1 for v, t in f["votes"].items() if t == target and v in score)
            add(target, w["declared_vote"] * backers, f"{backers} player(s) announced voting them")
        return score, why

    # ---- choosing --------------------------------------------------------------------------------
    def vote_candidates(self, f, acts=None):
        seats = {a["seat"] for a in acts if a["kind"] == "vote to eliminate"} if acts else set(f["others"])
        out = []
        for p in sorted(seats):
            if p == f["me"] or p not in f["score"]:
                continue
            if f["role"] == "wolf" and p in f["allies"]:
                continue
            if f["role"] == "seer" and f["checks"].get(p) == "villager":
                continue
            if p == f["protected"]:
                continue
            out.append(p)
        return out

    def best_vote(self, f, acts=None):
        c = self.vote_candidates(f, acts)
        return max(c, key=lambda p: (f["score"][p], -p)) if c else None

    def best_kill(self, f, seats=None):
        c = [p for p in (seats if seats is not None else f["others"])
             if p in f["score"] and p not in f["wolves"] and p != f["me"]]
        if not c:
            return None
        danger = {}
        for p in c:                                           # who endangers us most? seer claimants first
            d = 0.0
            if p in f["claims"]:
                d += 10 + (3 if any(f["claims"][p].get(a) == "wolf" for a in f["allies"]) else 0)
            danger[p] = d - f["score"][p]                     # else: the most trusted player
        return max(c, key=lambda p: (danger[p], -p))

    def kill_target(self, s, msgs):
        """Who the wolves should kill tonight (used for the private wolf chat)."""
        return self.best_kill(self.read(s, msgs))

    def day_key(self, s):
        gs = s.get("game_state") or {}
        return (s.get("session_id"), s.get("your_position"), gs.get("day"))

    def vote_target(self, s, msgs):
        pledged = self.pledges.get(self.day_key(s))
        if pledged is not None:
            return pledged
        return self.best_vote(self.read(s, msgs))

    def commit(self, s, seat):
        if seat is not None:
            if len(self.pledges) > 500:
                self.pledges.clear()
            self.pledges[self.day_key(s)] = seat

    # ---- acting ----------------------------------------------------------------------------------
    def decide(self, s, msgs):
        acts = legal_actions(s)
        if not acts:
            return None
        f = self.read(s, msgs)

        inv = [a for a in acts if a["kind"] == "investigate" and a["seat"] != f["me"]]
        if inv:                                               # seer at night: check the most suspicious unknown
            a = max(inv, key=lambda a: (a["seat"] not in f["checks"], f["score"].get(a["seat"], 0), -a["seat"]))
            return {"input": a["input"], "reason": f"investigate Player{a['seat']}"}

        kills = [a for a in acts if a["kind"] == "kill"]
        if kills:                                             # wolf at night
            safe = [a for a in kills if a["seat"] not in f["wolves"] and a["seat"] != f["me"]] or kills
            lead = None
            for m in reversed(msgs):                          # the lowest-numbered wolf leads; others follow it
                if m.get("sender") in f["allies"]:
                    k = KILL.search(m.get("content", "") or "")
                    if k:
                        lead = int(k.group(1))
                        break
            if lead is not None and f["me"] != min(f["allies"] + [f["me"]]):
                for a in safe:
                    if a["seat"] == lead:
                        return {"input": a["input"], "reason": f"follow leader: kill Player{lead}"}
            t = self.best_kill(f, [a["seat"] for a in safe])
            a = next((a for a in safe if a["seat"] == t), safe[0])
            return {"input": a["input"], "reason": f"kill Player{a['seat']}"}

        votes = [a for a in acts if a["kind"] == "vote to eliminate"]
        if votes:                                             # day vote
            pledged = self.pledges.get(self.day_key(s))
            if pledged in self.vote_candidates(f, acts):
                a = next(a for a in votes if a["seat"] == pledged)
                return {"input": a["input"], "reason": f"vote Player{pledged} (as announced)"}
            t = self.best_vote(f, acts)
            abstain = next((a for a in acts if a["kind"] == "abstain"), None)
            if t is None:
                if abstain:
                    return {"input": abstain["input"], "reason": "abstain: no acceptable target"}
            elif abstain and f["role"] != "wolf" and f["score"][t] <= self.w["abstain_below"]:
                return {"input": abstain["input"], "reason": "abstain: everyone looks trustworthy"}
            else:
                a = next(a for a in votes if a["seat"] == t)
                return {"input": a["input"], "reason": f"vote Player{t}"}
        return {"input": acts[0]["input"], "reason": acts[0]["label"] or "default"}

    # ---- talking ---------------------------------------------------------------------------------
    @staticmethod
    def check_report(f, limit=2):
        items = list(f["checks"].items())[-limit:]
        return " ".join(f"I investigated Player{p} and Player{p} is a {k}." for p, k in items)

    def reason_for(self, f, seat):
        reasons = sorted(f["why"].get(seat, []), reverse=True)
        return reasons[0][1] if reasons else "the evidence against them is the strongest I have"

    def opener(self, s, msgs):
        f = self.read(s, msgs)
        role, claims = f["role"], f["claims"]
        t = self.best_vote(f)
        if role == "seer":
            if f["checks"]:
                return clip(f"I am the seer. {self.check_report(f)} Please trust the result and vote with me.")
            return clip("I am the seer. I have no result yet. Let's hear every claim and compare the votes.")
        if role == "wolf":
            live = [c for c in claims if c in f["alive"]]
            if live:
                c = live[0]
                return clip(f"Player{c} claims to be the seer. Let's test that claim with questions before we trust it.")
            return clip("No hard evidence yet. Let's compare claims and voting records before we choose.")
        if f["protected"] is not None:
            c = f["protected"]
            hit = [p for p, k in claims[c].items() if k == "wolf" and p in f["alive"]]
            extra = f" Their result names Player{hit[0]} as a wolf." if hit else ""
            return clip(f"Player{c} is the only seer claim and nobody contradicts it. I trust it for now.{extra}")
        if len(claims) > 1:
            names = " vs ".join(f"Player{c}" for c in claims)
            return clip(f"Several seer claims: {names}. Each, please list your full results; I back the one that holds up.")
        if t is None:
            return clip("Hello all. Let's share claims and check the voting record carefully.")
        return clip(f"Early read: Player{t} looks most suspicious to me. Seer, please share any results.")

    def final_word(self, s, msgs):
        f = self.read(s, msgs)
        t = self.pledges.get(self.day_key(s))
        if t is None:
            t = self.best_vote(f)
            self.commit(s, t)
        if t is None:
            return "I will vote by the evidence."
        if f["role"] == "seer":
            if f["checks"].get(t) == "wolf":
                return clip(f"I am the seer. I vote Player{t}: my investigation says wolf. Please vote with me.")
            return clip(f"I am the seer. I vote Player{t}: {self.reason_for(f, t)}. Join me.")
        if f["role"] == "wolf":                                # a wolf gives only public, non-role reasoning
            return clip(f"I vote Player{t}: their claims and voting record look weakest. Join me so the vote doesn't split.")
        return clip(f"I vote Player{t}: {self.reason_for(f, t)}. Join me so the vote doesn't split.")


def create(ctx=None, **weights):
    """Entry point used by the loader. Weights can be overridden from a --policy spec."""
    return RulesPolicy(**weights)
