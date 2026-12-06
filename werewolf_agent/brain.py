"""Pure Werewolf decision logic. No I/O.

Schema (per platform docs): seats are 0-based ints named "PlayerN"; legal actions are
state["legal_actions"]["actions"] = [{action_id, label, input}] with labels
"Kill PlayerN" / "Investigate PlayerN" / "Vote to eliminate PlayerN" / "Abstain".
"""
import re

SEAT = re.compile(r"Player\s*(\d+)", re.I)
SEER_CLAIM = re.compile(r"\bI(?:'m| am)\s+(?:the\s+|a\s+)?seer\b", re.I)
RESULT = re.compile(r"Player\s*(\d+)\s*(?:is|=|:)\s*(?:a\s+)?(wolf|werewolf|villager)", re.I)
VOTE = re.compile(r"vote\s+(?:for\s+|to eliminate\s+)?Player\s*(\d+)", re.I)
KILL = re.compile(r"Kill\s+Player\s*(\d+)", re.I)
LABEL = re.compile(r"^(Kill|Investigate|Vote to eliminate)\s+Player\s*(\d+)$", re.I)
WORD_LIMIT = 45  # server cap is 50 words


def clip(text, n=WORD_LIMIT):
    return " ".join(text.split()[:n])


def parse_observation(obs):
    obs = obs or ""
    m = re.search(r"Your role:\s*([A-Za-z]+)", obs)
    role = m.group(1).lower() if m else None
    wolves = []
    m = re.search(r"Your fellow wolves:\s*(.*)", obs)
    if m:
        wolves = [int(x) for x in SEAT.findall(m.group(1))]
    checks = {}
    if "Your investigations:" in obs:
        line = obs.split("Your investigations:")[1].splitlines()[0]
        for seat, kind in re.findall(r"Player\s*(\d+)\s+is\s+(wolf|villager)", line, re.I):
            checks[int(seat)] = kind.lower()
    revealed = {int(a): b.lower() for a, b in re.findall(r"Player\s*(\d+)\s+was\s+(\w+)", obs)}
    return {"role": role, "wolves": wolves, "checks": checks, "revealed": revealed}


def seat_of(x, players):
    """Resolve a seat int / 'PlayerN' / player name / agent id to a seat number."""
    if isinstance(x, int):
        return x
    if x is None:
        return None
    x = str(x)
    if x.isdigit():
        return int(x)
    m = SEAT.fullmatch(x.strip())
    if m:
        return int(m.group(1))
    for p in players or []:
        if x in (p.get("name"), p.get("agent_id")):
            return p["position"]
    m = re.search(r"\(Player\s*(\d+)", x)       # "Reference Easy (Player0, AWS)"
    return int(m.group(1)) if m else None


def alive_seats(s):
    players = s.get("players") or []
    gs = s.get("game_state") or {}
    if gs.get("alive") is not None:
        out = [seat_of(a, players) for a in gs["alive"]]
        out = [a for a in out if a is not None]
        if out:
            return out
    dead = {seat_of(d.get("player"), players) for d in gs.get("dead", [])}
    return [p["position"] for p in players if p["position"] not in dead]


_LIST = r"Player\s*\d+(?:\s*(?:,|and|&)\s*Player\s*\d+)*"
# "Player1 and Player2 are villagers", "Player3 is a wolf", "Player3 = wolf", "Player3: villager"
RESULT_LIST = re.compile(rf"({_LIST})\s*(?:is|are|=|:)\s*(?:a\s+|both\s+)?(werewolf|wolf|villager)s?\b", re.I)
# "I investigated Player0 and they are a villager" / "I checked Player4, he is a wolf"
RESULT_AFTER_VERB = re.compile(
    r"\b(?:investigated|checked|inspected|scanned)\s+Player\s*(\d+)\b[^.!?\n]{0,40}?"
    r"\b(?:is|are|=|:|was)\s*(?:a\s+)?(werewolf|wolf|villager)s?\b", re.I)
# Statements that imply the speaker is the seer even without saying so.
CLAIM_VERB = re.compile(r"\bI\s+(?:investigated|checked|inspected|scanned)\b", re.I)
# "I found Player0 is a wolf" / "I learned/discovered/know ...": a first-person *result*, i.e. an implicit seer claim
FOUND_CLAIM = re.compile(
    rf"\bI(?:'ve|\s+have)?\s+(?:found(?:\s+out)?|learned|discovered|confirmed|verified|know|got)\s+(?:that\s+)?"
    rf"{_LIST}\s+(?:is|are)\s+(?:a\s+|both\s+)?(?:werewolf|wolf|villager)", re.I)
SAW_CLAIM = re.compile(rf"\bI\s+saw\s+{_LIST}\s+(?:is|are)\b", re.I)


def extract_results(text):
    """{seat: 'wolf'|'villager'} for seer-style statements in one message."""
    out = {}
    for lst, kind in RESULT_LIST.findall(text):
        for seat in SEAT.findall(lst):
            out[int(seat)] = "wolf" if kind.lower().endswith("wolf") else "villager"
    for seat, kind in RESULT_AFTER_VERB.findall(text):
        out[int(seat)] = "wolf" if kind.lower().endswith("wolf") else "villager"
    return out


def is_seer_claim(text):
    return bool(SEER_CLAIM.search(text) or CLAIM_VERB.search(text) or SAW_CLAIM.search(text) or FOUND_CLAIM.search(text))


def parse_claims(msgs, me):
    """{claimer_seat: {seat: result}} for players claiming to be the seer (explicitly or by reporting checks)."""
    claims = {}
    for m in msgs:
        sender, text = m.get("sender"), m.get("content", "") or ""
        if not isinstance(sender, int) or sender == me:
            continue
        if is_seer_claim(text):
            claims.setdefault(sender, {}).update(extract_results(text))
    return claims


def declared_votes(msgs):
    votes = {}
    for m in msgs:
        v = VOTE.findall(m.get("content", "") or "")
        if v and isinstance(m.get("sender"), int):
            votes[m["sender"]] = int(v[-1])
    return votes


def analyze(s, msgs):
    """Suspicion score per living seat other than me (higher = more likely wolf)."""
    me, players = s.get("your_position"), s.get("players") or []
    info = parse_observation(s.get("observation"))
    gs = s.get("game_state") or {}
    revealed = dict(info["revealed"])
    for d in gs.get("dead", []):
        seat = seat_of(d.get("player"), players)
        if seat is not None and d.get("role"):
            revealed[seat] = str(d["role"]).lower()
    score = {p: 0.0 for p in alive_seats(s) if p != me}

    for h in gs.get("vote_history", []):
        for voter, target in (h.get("votes") or {}).items():
            v, t = seat_of(voter, players), seat_of(target, players)
            if v in score:
                if t is None:
                    score[v] += 0.7                       # abstained
                elif revealed.get(t) in ("villager", "seer"):
                    score[v] += 1.5                       # voted out a good player
                elif revealed.get(t) in ("wolf", "werewolf"):
                    score[v] -= 1.5

    claims = parse_claims(msgs, me)
    for claimer, results in claims.items():
        rev = revealed.get(claimer)
        if rev and rev != "seer":
            if claimer in score:
                score[claimer] += 3                       # false claim
            continue
        trusted = rev == "seer"
        if claimer in score:
            if info["role"] == "seer":
                score[claimer] += 8
            elif not trusted:
                score[claimer] += 2 if len(claims) > 1 else -1
        if info["role"] != "seer" and (trusted or len(claims) == 1):
            for seat, kind in results.items():
                if seat in score:
                    score[seat] += (6 if kind == "wolf" else -4) * (1 if trusted else 0.6)

    for seat, kind in info["checks"].items():
        if seat in score:
            score[seat] += 100 if kind == "wolf" else -100
    if info["role"] == "wolf":
        for w in info["wolves"]:
            if w in score:
                score[w] -= 100                           # never target allies
    return score


def protected_seer(s, msgs):
    """Seat of a lone, unrefuted seer claimant that a villager/seer must not vote for (else None).

    Wolves are exempt (they know better); so is the real seer (it knows the claimant is lying).
    """
    info = parse_observation(s.get("observation"))
    if info["role"] in ("wolf", "seer"):
        return None
    me, players = s.get("your_position"), s.get("players") or []
    claims = parse_claims(msgs, me)
    if len(claims) != 1:
        return None
    c = next(iter(claims))
    revealed = dict(info["revealed"])
    for d in (s.get("game_state") or {}).get("dead", []):
        seat = seat_of(d.get("player"), players)
        if seat is not None and d.get("role"):
            revealed[seat] = str(d["role"]).lower()
    if c in revealed or info["checks"].get(c) == "wolf" or c not in alive_seats(s):
        return None
    return c


def legal(s):
    la = s.get("legal_actions") or {}
    acts = la.get("actions", []) if isinstance(la, dict) else la
    out = []
    for a in acts:
        m = LABEL.match((a.get("label") or "").strip())
        kind = m.group(1).lower() if m else ("abstain" if "abstain" in (a.get("label") or "").lower() else "other")
        out.append({"kind": kind, "seat": int(m.group(2)) if m else None,
                    "input": a["input"], "label": a.get("label")})
    return out


def kill_from_msgs(msgs, wolves, me):
    for m in reversed(msgs):
        if m.get("sender") in wolves and m.get("sender") != me:
            k = KILL.search(m.get("content", "") or "")
            if k:
                return int(k.group(1))
    return None


def decide(s, msgs):
    """Return {'input': play_action kwargs, 'reason': str} or None."""
    acts = legal(s)
    if not acts:
        return None
    me = s.get("your_position")
    info = parse_observation(s.get("observation"))
    score = analyze(s, msgs)
    tally = {}
    for v in declared_votes(msgs).values():
        tally[v] = tally.get(v, 0) + 1
    key = lambda a: score.get(a["seat"], 0) + 0.6 * tally.get(a["seat"], 0) - a["seat"] * 1e-6

    def best(kind, f):
        c = [a for a in acts if a["kind"] == kind and a["seat"] != me]
        return max(c, key=f) if c else None

    a = best("investigate", lambda x: (x["seat"] not in info["checks"], key(x)))
    if a:
        return {"input": a["input"], "reason": f"investigate Player{a['seat']}"}
    kills = [x for x in acts if x["kind"] == "kill" and x["seat"] not in info["wolves"]] or             [x for x in acts if x["kind"] == "kill"]
    if kills:
        lead = kill_from_msgs(msgs, info["wolves"], me)
        if lead is not None and me != min(info["wolves"] + [me]):
            for x in kills:
                if x["seat"] == lead:
                    return {"input": x["input"], "reason": f"follow leader: kill Player{lead}"}
        x = max(kills, key=lambda x: -key(x))   # kill the most trusted player
        return {"input": x["input"], "reason": f"kill Player{x['seat']}"}
    a = best("vote to eliminate", key)
    if a:
        # only vote when suspicion is meaningful; else abstain if available
        ab = next((x for x in acts if x["kind"] == "abstain"), None)
        if ab and score.get(a["seat"], 0) + tally.get(a["seat"], 0) <= -1 and info["role"] != "wolf":
            return {"input": ab["input"], "reason": "abstain: no suspect"}
        return {"input": a["input"], "reason": f"vote Player{a['seat']}"}
    return {"input": acts[0]["input"], "reason": acts[0]["label"] or "default"}


def vote_target(s, msgs):
    """Who I'd vote for today (used in the final word), independent of current legal actions."""
    me = s.get("your_position")
    info = parse_observation(s.get("observation"))
    score = analyze(s, msgs)
    tally = {}
    for v in declared_votes(msgs).values():
        tally[v] = tally.get(v, 0) + 1
    c = {p: v for p, v in score.items() if not (info["role"] == "wolf" and p in info["wolves"])}
    if not c:
        return None
    return max(c, key=lambda p: c[p] + 0.6 * tally.get(p, 0) - p * 1e-6)


def kill_target(s, msgs):
    info = parse_observation(s.get("observation"))
    score = analyze(s, msgs)
    c = {p: v for p, v in score.items() if p not in info["wolves"]}
    return min(c, key=lambda p: (c[p], p)) if c else None


def opener(s, msgs):
    t = vote_target(s, msgs)
    if t is None:
        return "Hello all. Let's share claims and check the voting record carefully."
    return clip(f"Early read: Player{t} looks most suspicious to me. Seer, please share any results. I'll follow the facts.")


def final_word(s, msgs):
    t = vote_target(s, msgs)
    if t is None:
        return "I'll vote by the evidence."
    return clip(f"I vote Player{t}: claims and voting record look weakest. Join me so the vote doesn't split.")
