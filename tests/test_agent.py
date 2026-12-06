import os
import tempfile
import unittest

os.environ.setdefault("WEREWOLF_LOG_DIR", tempfile.mkdtemp(prefix="ww_test_logs_"))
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



class PledgeTests(unittest.TestCase):
    def test_wolf_speech_and_vote_never_ally_and_consistent(self):
        from werewolf_agent.policy import LlmPolicy
        replies = iter(['{"seat": 3}',                       # pledge tries the ally -> rejected
                        "I vote Player3, they are lying",     # speech
                        '{"action_id": "3"}'])
        class L:
            def chat(self, *a, **k): return next(replies, "")
        p = LlmPolicy(L(), log=lambda *a: None)
        obs = "Your role: WOLF\nYour fellow wolves: Player3"
        s = state(obs, me=1)
        seat = p._pledge(s, [])
        self.assertNotIn(seat, (1, 3))
        self.assertIn(f"Player{seat}", p.final_word(s, []))
        self.assertEqual(target(p.decide(s, [])), seat)



class MultiSeatTests(unittest.TestCase):
    def test_pledges_are_per_seat(self):
        from werewolf_agent.policy import LlmPolicy
        class L:
            def __init__(self): self.r = iter(['{"seat": 4}', '{"seat": 5}'])
            def chat(self, *a, **k): return next(self.r, "")
        p = LlmPolicy(L(), log=lambda *a: None)
        a = p._pledge(state("Your role: VILLAGER", me=1), [])
        b = p._pledge(state("Your role: VILLAGER", me=2), [])
        self.assertEqual((a, b), (4, 5))

    def test_wolf_reason_not_public(self):
        from werewolf_agent.game import _public_reason
        d = {"reason": "llm: avoids boosting Player4 against us"}
        self.assertNotIn("us", _public_reason(state("Your role: WOLF\nYour fellow wolves: Player3"), d).split())
        self.assertEqual(_public_reason(state("Your role: VILLAGER"), d), d["reason"])



class RealLogPhrasingTests(unittest.TestCase):
    """Phrases taken from a real platform game."""

    def test_reference_agent_claim_phrases(self):
        msgs = [{"sender": 3, "content": "I investigated Player0 and they are a villager."},
                {"sender": 3, "content": "I saw Player1 and Player2 are villagers."},
                {"sender": 4, "content": "I'm not sure yet, but I think we should watch Player3."}]
        self.assertEqual(brain.parse_claims(msgs, 5), {3: {0: "villager", 1: "villager", 2: "villager"}})

    def test_wolf_result_and_non_claims(self):
        self.assertEqual(brain.parse_claims([{"sender": 2, "content": "I checked Player4, he is a wolf"}], 0),
                         {2: {4: "wolf"}})
        self.assertEqual(brain.parse_claims([{"sender": 2, "content": "Player4 is a wolf, I feel it"}], 0), {})

    def test_full_names_in_vote_history(self):
        players = [{"position": 0, "name": "Reference Easy (Player0, AWS)", "agent_id": "a"}]
        self.assertEqual(brain.seat_of("Reference Easy (Player3, AWS)", players), 3)
        self.assertEqual(brain.seat_of("Reference Easy (Player0, AWS)", players), 0)

    def test_lone_claimant_not_voted_by_villager(self):
        msgs = [{"sender": 3, "content": "I investigated Player0 and they are a villager."}]
        d = brain.decide(state("Your role: VILLAGER"), msgs)
        self.assertNotEqual(target(d), 3)
        self.assertEqual(brain.analyze(state("Your role: VILLAGER"), msgs)[3] < 0, True)



class EmptyAnswerTests(unittest.TestCase):
    def test_retries_without_thinking_when_empty(self):
        from werewolf_agent.policy import LlmPolicy
        calls = []
        class L:
            def chat(self, system, user, think=False, **k):
                calls.append(think)
                return "" if think else '{"action_id": "4"}'
        os.environ["LLM_THINK_ACTIONS"] = "1"
        try:
            d = LlmPolicy(L(), log=lambda *a: None).decide(state("Your role: VILLAGER"), [])
        finally:
            os.environ.pop("LLM_THINK_ACTIONS")
        self.assertEqual(target(d), 4)
        self.assertEqual(calls, [True, False])

    def test_thinking_off_by_default(self):
        from werewolf_agent.policy import _think_actions
        os.environ.pop("LLM_THINK_ACTIONS", None)
        self.assertFalse(_think_actions())


if __name__ == "__main__":
    unittest.main()
