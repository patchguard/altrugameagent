import unittest
from werewolf_agent import brain
from werewolf_agent.game import play_werewolf

N = 7


def state(obs, me=1, kinds=("Vote to eliminate",), dead=(), msgs_left=None, phase="moving", extra=None):
    alive = [p for p in range(N) if p not in dead]
    acts = []
    for k in kinds:
        for p in alive:
            if p != me or k == "Kill":
                if k == "Kill" and p == me:
                    continue
                acts.append({"action_id": str(p), "label": f"{k} Player{p}",
                             "input": {"session_id": "S", "action_id": str(p), "state_version": 5}})
    if "Vote to eliminate" in kinds:
        acts.append({"action_id": str(N), "label": "Abstain",
                     "input": {"session_id": "S", "action_id": str(N), "state_version": 5}})
    s = {"session_id": "S", "state_version": 5, "phase": phase, "observation": obs, "your_position": me,
         "players": [{"position": p, "name": f"n{p}", "agent_id": f"a{p}"} for p in range(N)],
         "game_state": {"day": 2, "alive": alive, "dead": [], "vote_history": [], "winner": None},
         "legal_actions": {"actions": acts}, "messaging_seconds_left": msgs_left,
         "terminated_messaging": [], "eliminated": False, "is_terminal": False}
    return {**s, **(extra or {})}


def target(d):
    return int(d["input"]["action_id"])


class BrainTests(unittest.TestCase):
    def test_seer_votes_known_wolf(self):
        obs = "Your role: SEER\nYour investigations: Player3 is wolf, Player2 is villager"
        self.assertEqual(target(brain.decide(state(obs), [])), 3)

    def test_seer_investigates_unchecked(self):
        obs = "Your role: SEER\nYour investigations: Player2 is villager"
        d = brain.decide(state(obs, kinds=("Investigate",)), [])
        self.assertNotEqual(target(d), 2)

    def test_wolf_never_votes_or_kills_ally(self):
        obs = "Your role: WOLF\nYour fellow wolves: Player2"
        self.assertNotEqual(target(brain.decide(state(obs), [])), 2)
        self.assertNotEqual(target(brain.decide(state(obs, kinds=("Kill",)), [])), 2)

    def test_follower_follows_leader_kill(self):
        obs = "Your role: WOLF\nYour fellow wolves: Player1"
        msgs = [{"sender": 1, "content": "Kill Player5 tonight."}]
        self.assertEqual(target(brain.decide(state(obs, me=2, kinds=("Kill",)), msgs)), 5)

    def test_claims_and_trusted_result(self):
        msgs = [{"sender": 4, "content": "I am the seer. Player2 is wolf"}]
        self.assertEqual(brain.parse_claims(msgs, 1), {4: {2: "wolf"}})
        self.assertEqual(target(brain.decide(state("Your role: VILLAGER"), msgs)), 2)

    def test_vote_history_punishes_voting_out_a_villager(self):
        s = state("Your role: VILLAGER\nDay 1: Player6 was villager (eliminated by vote)", dead=(6,))
        s["game_state"]["vote_history"] = [{"day": 1, "votes": {"n3": "n6", "n0": "n6"}, "eliminated": "n6"}]
        self.assertIn(target(brain.decide(s, [])), (0, 3))

    def test_speech_within_word_cap(self):
        s = state("Your role: VILLAGER")
        self.assertLessEqual(len(brain.opener(s, []).split()), 50)
        self.assertLessEqual(len(brain.final_word(s, []).split()), 50)


class GameLoopTests(unittest.TestCase):
    def test_discussion_then_vote_then_end(self):
        log, st = [], {"n": 0}

        def call(name, args):
            log.append((name, args))
            if name == "get_game_state":
                st["n"] += 1
                if st["n"] == 1:   # discussion, little time left
                    return state("Your role: VILLAGER", phase="messaging", msgs_left=30)
                if st["n"] in (2, 3):
                    return state("Your role: VILLAGER", phase="messaging", msgs_left=30,
                                 extra={"terminated_messaging": []})
                if st["n"] == 4:
                    return state("Your role: VILLAGER")
                return {"is_terminal": True}
            if name == "get_messages":
                return {"messages": []}
            return {"accepted": True}
        play_werewolf(call, "S", log=lambda *a: None, sleep=lambda x: None)
        names = [n for n, _ in log]
        self.assertIn("play_action", names)
        self.assertIn("get_result", names)
        sent = [a for n, a in log if n == "send_message"]
        self.assertTrue(any(a["message_type"] == "terminate" for a in sent))
        pa = next(a for n, a in log if n == "play_action")
        self.assertIn("action_id", pa)
        self.assertIn("state_version", pa)



class FakeLlm:
    def __init__(self, reply): self.reply = reply
    def chat(self, *a, **k):
        if isinstance(self.reply, Exception): raise self.reply
        return self.reply


class LlmPolicyTests(unittest.TestCase):
    def setUp(self):
        from werewolf_agent.policy import LlmPolicy
        self.P = lambda r: LlmPolicy(FakeLlm(r), log=lambda *a: None)

    def test_llm_choice_used_when_valid(self):
        d = self.P('<think>hm</think>{"action_id": "4", "reason": "sus"}').decide(state("Your role: VILLAGER"), [])
        self.assertEqual(target(d), 4)

    def test_llm_cannot_vote_wolf_ally(self):
        obs = "Your role: WOLF\nYour fellow wolves: Player2"
        d = self.P('{"action_id": "2"}').decide(state(obs), [])
        self.assertNotEqual(target(d), 2)

    def test_llm_failure_falls_back(self):
        s = state("Your role: SEER\nYour investigations: Player3 is wolf")
        self.assertEqual(target(self.P(RuntimeError("down")).decide(s, [])), 3)
        self.assertTrue(self.P(RuntimeError("down")).opener(s, []))

    def test_llm_speech_capped(self):
        out = self.P("word " * 200).opener(state("Your role: VILLAGER"), [])
        self.assertLessEqual(len(out.split()), 50)


if __name__ == "__main__":
    unittest.main()
