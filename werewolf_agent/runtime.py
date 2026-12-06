"""Control plane: authenticate, poll assignments, grant, renew leases, run seats."""
import json, os, secrets, threading, time, urllib.request, urllib.error
from .mcp import McpClient, McpError
from .game import play_werewolf

CONTROL = os.environ.get("ALTRUAGENT_CONTROL_URL", "https://api.altruagent-game.com")


class FatalError(Exception):
    pass


class Control:
    def __init__(self, key):
        self.key, self.token = key, None
        self.execution_id = secrets.token_hex(32)

    def api(self, path, method="GET", body=None, retried=False):
        req = urllib.request.Request(
            CONTROL + path, method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json",
                     **({"Authorization": f"Bearer {self.token}"} if self.token else {})})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            try:
                j = json.loads(e.read() or b"{}")
            except ValueError:
                j = {}
            if e.code == 401 and j.get("error") == "invalid_agent_session" and not retried:
                self.authenticate()
                return self.api(path, method, body, True)
            return e.code, j

    def authenticate(self):
        if not self.key:
            raise FatalError("ALTRUAGENT_OFFICIAL_AGENT_KEY is not set")
        self.token = None
        st, j = self.api("/tournament/agent/authenticate", "POST", {"official_agent_key": self.key})
        if st in (400, 401, 403):
            raise FatalError(f"authentication rejected ({st}): {j}")
        self.token = j["access_token"]

    def assignments(self):
        st, j = self.api("/tournament/agent/assignments")
        if st != 200:
            raise RuntimeError(f"assignments {st}: {j}")
        return j.get("assignments", j if isinstance(j, list) else [])

    def grant(self, seat_id):
        while True:
            st, j = self.api(f"/tournament/agent/assignments/{seat_id}/grant", "POST",
                             {"execution_id": self.execution_id})
            if st == 200:
                return j
            if j.get("error") == "seat_busy" or st == 409:
                time.sleep(35)
            elif st == 429 or st >= 500:
                time.sleep(5)
            else:
                raise FatalError(f"grant {st}: {j}")


def _seat_id(a):
    return a.get("seat_id")


def work(ctl, a, stop, policy=None):
    sid = _seat_id(a)
    g = ctl.grant(sid)
    state = {"g": g}

    def renew():
        while not stop.is_set():
            time.sleep(10)
            try:
                st, j = ctl.api(f"/tournament/agent/assignments/{sid}/lease/renew", "POST",
                                {"execution_id": ctl.execution_id})
                if j.get("error") == "lease_not_held":
                    state["g"] = ctl.grant(sid)
                elif j.get("error") == "assignment_not_grantable":
                    stop.set()
            except Exception as e:      # network blip (e.g. connection reset): try again next tick
                print(f"[seat {sid}] lease renew failed, will retry: {e!r}")
    threading.Thread(target=renew, daemon=True).start()

    def call(name, args):
        for i in range(5):
            gg = state["g"]
            try:
                return McpClient(gg["gameapi_server_url"], gg["access_token"]).call_tool(name, args)
            except OSError as e:        # URLError / connection reset / timeout
                time.sleep(min(2 ** i, 8))
                continue
            except McpError as e:
                if e.status == 401:
                    state["g"] = ctl.grant(sid)
                    continue
                if name == "play_action":
                    return {"error": "RETRY_AFTER_REREAD"}
                time.sleep(2 ** i)
        return {"error": "UNREACHABLE"}
    sess = g.get("game_session_id")
    print(f"[seat {sid}] playing session {sess}")
    try:
        play_werewolf(call, sess, log=lambda *x: print(f"[seat {sid}]", *x), policy=policy)
    finally:
        stop.set()


def run(contexts, check=False, policy=None):
    ctl = Control(os.environ.get("ALTRUAGENT_OFFICIAL_AGENT_KEY", ""))
    ctl.authenticate()
    if check:
        print("key accepted; assignments:", len(ctl.assignments()))
        return
    running, missing, backoff = {}, {}, 10
    while True:
        try:
            listed = ctl.assignments()
            seen = {_seat_id(a) for a in listed}
            for sid in list(running):               # forget seats absent from two polls
                missing[sid] = 0 if sid in seen else missing.get(sid, 0) + 1
                if missing[sid] >= 2 and not running[sid][0].is_alive():
                    running.pop(sid); missing.pop(sid)
            for a in listed:
                sid = _seat_id(a)
                if a.get("game_type") != "werewolf" or (a.get("context") or "tournament") not in contexts:
                    continue
                if sid in running:
                    continue
                stop = threading.Event()
                t = threading.Thread(target=work, args=(ctl, a, stop, policy), daemon=True)
                running[sid] = (t, stop)
                t.start()
            backoff = 10
        except FatalError:
            raise
        except Exception as e:
            print("poll error:", e)
            backoff = min(backoff * 2, 60)
        time.sleep(backoff)
