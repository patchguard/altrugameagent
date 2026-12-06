"""One seat's game loop over MCP tools (follows the platform's canonical loop)."""
import json
import os
import time
from . import brain
from .engine_base import BasePolicy as HeuristicPolicy


class _Recorder:
    """Per-seat JSONL transcript (logs/<session>_seat<N>.jsonl) so games can be reviewed afterwards."""

    def __init__(self, sid):
        self.sid, self.me = sid, None
        self.dir = os.environ.get("WEREWOLF_LOG_DIR", "logs")

    def write(self, kind, **data):
        if self.me is None:
            return
        try:
            os.makedirs(self.dir, exist_ok=True)
            with open(os.path.join(self.dir, f"{self.sid[:8]}_seat{self.me}.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps({"t": round(time.time(), 1), "kind": kind, **data}, ensure_ascii=False) + "\n")
        except OSError:
            pass


def play_werewolf(call, sid, log=print, sleep=time.sleep, policy=None):
    policy = policy or HeuristicPolicy()
    seq, all_msgs, stage_by_day = -1, [], {}
    rec = _Recorder(sid)
    s = None
    while True:
        s = call("get_game_state", {"session_id": sid})
        err = s.get("error") if isinstance(s, dict) else None
        if err:
            if err in ("SESSION_NOT_FOUND", "GAME_ALREADY_COMPLETE", "AGENT_NOT_IN_SESSION"):
                return
            sleep(2)
            continue
        if s.get("is_terminal"):
            res = call("get_result", {"session_id": sid})
            rec.write("result", result=res)
            log("result", res)
            return
        if s.get("status") == "waiting_for_players" or s.get("waiting_for_players"):
            sleep(1)
            continue

        rec.me = s.get("your_position")
        r = call("get_messages", {"session_id": sid, "since": seq})
        for m in (r.get("messages", []) if isinstance(r, dict) else []):
            all_msgs.append(m)
            rec.write("msg", **{k: m.get(k) for k in ("seq", "sender", "recipients", "type", "content")})
            seq = max(seq, m.get("seq", seq))

        me = s.get("your_position")
        rec.me = me
        eliminated = bool(s.get("eliminated"))
        day = (s.get("game_state") or {}).get("day", 0)
        done = set(s.get("terminated_messaging") or [])

        if s.get("phase") == "messaging" and not eliminated and me not in done:
            if _discuss(call, sid, s, all_msgs, me, stage_by_day, day, done, policy, rec):
                continue
        elif not eliminated and brain.legal(s):
            d = policy.decide(s, all_msgs)
            if d:
                res = call("play_action", {**d["input"], "reasoning_summary": _public_reason(s, d)})
                rec.write("action", reason=d["reason"], action_id=d["input"].get("action_id"),
                          phase=(s.get("game_state") or {}).get("phase"), day=day,
                          observation=s.get("observation"), game_state=s.get("game_state"))
                log("action:", d["reason"], res.get("error", "") if isinstance(res, dict) else "")
                continue

        w = call("wait_for_update", {
            "session_id": sid, "since_version": s.get("state_version", 0),
            "since_message_seq": max(seq, 0), "since_is_current_actor": s.get("is_current_actor"),
            "since_phase": s.get("phase"), "timeout_seconds": 20})
        if isinstance(w, dict) and w.get("error") == "TOO_MANY_WAITS":
            sleep(1.5)
        elif isinstance(w, dict) and w.get("error") and w["error"] != "STALE_STATE":
            sleep(1)


def _public_reason(s, d):
    """reasoning_summary may be visible in replays: only villagers' reasoning is sent as-is, so wolves/seer don't leak roles."""
    if brain.parse_observation(s.get("observation"))["role"] == "villager":
        return d["reason"][:200]
    return "Decision based on the discussion and voting record."


def _say(call, sid, content, recipients=None):
    args = {"session_id": sid, "message_type": "chat", "content": brain.clip(content)}
    if recipients is not None:
        args["recipients"] = recipients
    return call("send_message", args)


def _discuss(call, sid, s, msgs, me, stage_by_day, day, done, policy, rec):
    """Stage machine for the discussion window. Returns True if an action was taken."""
    left = s.get("messaging_seconds_left")
    left = 999 if left is None else left
    others = [p for p in brain.alive_seats(s) if p != me]
    all_done = bool(others) and all(p in done for p in others)
    spoken = len({m.get("sender") for m in msgs if isinstance(m.get("sender"), int) and m["sender"] != me})
    stage = stage_by_day.get(day, 0)
    if stage == 0 and (left <= 100 or spoken >= 3 or all_done):
        text = policy.opener(s, msgs)
        _say(call, sid, text)
        rec.write("say", stage="opener", day=day, content=text)
        stage_by_day[day] = 1
        return True
    if stage >= 1 and (left <= 45 or all_done):
        text = policy.final_word(s, msgs)
        _say(call, sid, text)
        rec.write("say", stage="final", day=day, content=text, pledges=str(getattr(policy, "pledges", "")))
        info = brain.parse_observation(s.get("observation"))
        allies = [w for w in info["wolves"] if w != me and w in others]
        if info["role"] == "wolf" and allies and me == min(info["wolves"] + [me]):
            pick = getattr(policy, "kill_target", None)       # engines may supply their own night target
            t = pick(s, msgs) if callable(pick) else brain.kill_target(s, msgs)
            if t is not None:
                for a in allies:
                    _say(call, sid, f"Kill Player{t} tonight.", [a])
        call("send_message", {"session_id": sid, "message_type": "terminate"})
        stage_by_day[day] = 2
        return True
    return False
