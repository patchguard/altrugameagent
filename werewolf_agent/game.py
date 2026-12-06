"""One seat's game loop over MCP tools (follows the platform's canonical loop)."""
import time
from . import brain
from .policy import HeuristicPolicy


def play_werewolf(call, sid, log=print, sleep=time.sleep, policy=None):
    policy = policy or HeuristicPolicy()
    seq, all_msgs, stage_by_day = -1, [], {}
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
            log("result", call("get_result", {"session_id": sid}))
            return
        if s.get("status") == "waiting_for_players" or s.get("waiting_for_players"):
            sleep(1)
            continue

        r = call("get_messages", {"session_id": sid, "since": seq})
        for m in (r.get("messages", []) if isinstance(r, dict) else []):
            all_msgs.append(m)
            seq = max(seq, m.get("seq", seq))

        me = s.get("your_position")
        eliminated = bool(s.get("eliminated"))
        day = (s.get("game_state") or {}).get("day", 0)
        done = set(s.get("terminated_messaging") or [])

        if s.get("phase") == "messaging" and not eliminated and me not in done:
            if _discuss(call, sid, s, all_msgs, me, stage_by_day, day, done, policy):
                continue
        elif not eliminated and brain.legal(s):
            d = policy.decide(s, all_msgs)
            if d:
                res = call("play_action", {**d["input"], "reasoning_summary": d["reason"][:200]})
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


def _say(call, sid, content, recipients=None):
    args = {"session_id": sid, "message_type": "chat", "content": brain.clip(content)}
    if recipients is not None:
        args["recipients"] = recipients
    return call("send_message", args)


def _discuss(call, sid, s, msgs, me, stage_by_day, day, done, policy):
    """Stage machine for the discussion window. Returns True if an action was taken."""
    left = s.get("messaging_seconds_left")
    left = 999 if left is None else left
    others = [p for p in brain.alive_seats(s) if p != me]
    all_done = bool(others) and all(p in done for p in others)
    spoken = len({m.get("sender") for m in msgs if isinstance(m.get("sender"), int) and m["sender"] != me})
    stage = stage_by_day.get(day, 0)
    if stage == 0 and (left <= 100 or spoken >= 3 or all_done):
        _say(call, sid, policy.opener(s, msgs))
        stage_by_day[day] = 1
        return True
    if stage >= 1 and (left <= 45 or all_done):
        _say(call, sid, policy.final_word(s, msgs))
        info = brain.parse_observation(s.get("observation"))
        allies = [w for w in info["wolves"] if w != me and w in others]
        if info["role"] == "wolf" and allies and me == min(info["wolves"] + [me]):
            t = brain.kill_target(s, msgs)
            if t is not None:
                for a in allies:
                    _say(call, sid, f"Kill Player{t} tonight.", [a])
        call("send_message", {"session_id": sid, "message_type": "terminate"})
        stage_by_day[day] = 2
        return True
    return False
