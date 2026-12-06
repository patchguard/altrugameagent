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
        from werewolf_agent.engine_base import load_engine_module
        LlmPolicy = load_engine_module("llm").LlmPolicy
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
        from werewolf_agent.engine_base import load_engine_module
        LlmPolicy = load_engine_module("llm").LlmPolicy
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
        from werewolf_agent.engine_base import load_engine_module
        LlmPolicy = load_engine_module("llm").LlmPolicy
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
        from werewolf_agent.engine_base import load_engine_module
        LlmPolicy = load_engine_module("llm").LlmPolicy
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
        from werewolf_agent.engine_base import load_engine_module
        _think_actions = load_engine_module("llm")._think_actions
        os.environ.pop("LLM_THINK_ACTIONS", None)
        self.assertFalse(_think_actions())



class EngineTests(unittest.TestCase):
    """Pluggable engines: rules / fallback / ensemble / guarded / split / by_role / custom."""

    def _pol(self, seat, role_obs="Your role: VILLAGER"):
        """A stub policy that always votes for `seat` (action_id str(seat))."""
        outer = self
        class P:
            def __init__(self): self.committed = []
            def decide(self, s, msgs):
                for a in brain.legal(s):
                    if a["seat"] == seat:
                        return {"input": a["input"], "reason": f"stub{seat}"}
            def opener(self, s, msgs): return f"opener{seat}"
            def final_word(self, s, msgs): return f"I vote Player{seat}"
            def vote_target(self, s, msgs): return seat
            def commit(self, s, t): self.committed.append(t)
        return P()

    def test_build_presets_and_json(self):
        from werewolf_agent.engine_base import build, Ctx, HeuristicPolicy, list_engines
        self.assertTrue(callable(build("rules", Ctx()).decide))
        spec = '{"type": "split", "decide": "rules", "speech": "rules"}'
        self.assertEqual(type(build(spec, Ctx())).__name__, "Split")
        self.assertTrue({"rules", "llm", "hybrid"} <= set(list_engines()))
        with self.assertRaises(ValueError):
            build({"type": "nope"}, Ctx())

    def test_fallback_on_exception_and_none(self):
        from werewolf_agent.combinators import Fallback
        class Boom:
            def decide(self, s, m): raise RuntimeError("x")
            def opener(self, s, m): return ""
            def final_word(self, s, m): raise RuntimeError("x")
            def vote_target(self, s, m): raise RuntimeError("x")
            def commit(self, s, t): pass
        f = Fallback(Boom(), self._pol(4), log=lambda *a: None)
        s = state("Your role: VILLAGER")
        self.assertEqual(target(f.decide(s, [])), 4)
        self.assertEqual(f.opener(s, []), "opener4")
        self.assertEqual(f.final_word(s, []), "I vote Player4")
        self.assertEqual(f.vote_target(s, []), 4)

    def test_ensemble_weighted_vote_and_commit(self):
        from werewolf_agent.combinators import Ensemble
        a, b, c = self._pol(2), self._pol(2), self._pol(5)
        e = Ensemble([a, b, c], weights=[1, 1, 1.5], log=lambda *x: None)
        s = state("Your role: VILLAGER")
        self.assertEqual(target(e.decide(s, [])), 2)           # 2.0 beats 1.5
        self.assertEqual(c.committed, [2])                      # dissenter told the team target
        self.assertEqual(e.final_word(s, []), "I vote Player2")
        e2 = Ensemble([self._pol(2), self._pol(5)], weights=[1, 2], log=lambda *x: None)
        self.assertEqual(target(e2.decide(state("Your role: VILLAGER"), [])), 5)

    def test_ensemble_night_action_majority(self):
        from werewolf_agent.combinators import Ensemble
        e = Ensemble([self._pol(3), self._pol(3), self._pol(4)], log=lambda *x: None)
        s = state("Your role: WOLF\nYour fellow wolves: Player0", kinds=("Kill",))
        self.assertEqual(target(e.decide(s, [])), 3)

    def test_guarded_rejects_ally_and_illegal(self):
        from werewolf_agent.combinators import Guarded
        obs = "Your role: WOLF\nYour fellow wolves: Player2"
        g = Guarded(self._pol(2), log=lambda *a: None)          # inner wants to vote its ally
        self.assertNotEqual(target(g.decide(state(obs), [])), 2)
        class Illegal(self._pol(2).__class__):
            def decide(self, s, m): return {"input": {"action_id": "99"}, "reason": "bad"}
        g2 = Guarded(Illegal(), log=lambda *a: None)
        self.assertIn(target(g2.decide(state("Your role: VILLAGER"), [])), range(7))
        long = self._pol(3); long.opener = lambda s, m: "w " * 120
        self.assertLessEqual(len(Guarded(long).opener(state("Your role: VILLAGER"), []).split()), 50)

    def test_split_and_by_role(self):
        from werewolf_agent.combinators import Split, ByRole
        sp = Split(self._pol(2), self._pol(5))
        s = state("Your role: VILLAGER")
        self.assertEqual(target(sp.decide(s, [])), 2)
        self.assertEqual(sp.opener(s, []), "opener5")
        br = ByRole({"wolf": self._pol(1), "seer": self._pol(2)}, self._pol(3))
        self.assertEqual(target(br.decide(state("Your role: SEER"), [])), 2)
        self.assertEqual(target(br.decide(state("Your role: VILLAGER", me=0), [])), 3)

    def test_hybrid_preset_builds_and_plays_with_dead_llm(self):
        from werewolf_agent.engine_base import build, Ctx
        class DeadClient:
            def chat(self, *a, **k): raise RuntimeError("model down")
        ctx = Ctx(log=lambda *a: None); ctx._llm = DeadClient()
        h = build("hybrid", ctx)
        s = state("Your role: SEER\nYour investigations: Player3 is wolf")
        self.assertEqual(target(h.decide(s, [])), 3)            # rules carry the game when the LLM is down
        self.assertTrue(h.opener(s, []))
        self.assertIn("Player3", h.final_word(s, []))



class ProtectedSeerTests(unittest.TestCase):
    CLAIM = [{"sender": 3, "content": "I investigated Player0 and they are a villager."}]

    def test_protected_for_villager_not_for_wolf_or_seer(self):
        self.assertEqual(brain.protected_seer(state("Your role: VILLAGER"), self.CLAIM), 3)
        self.assertIsNone(brain.protected_seer(state("Your role: WOLF\nYour fellow wolves: Player2"), self.CLAIM))
        self.assertIsNone(brain.protected_seer(state("Your role: SEER"), self.CLAIM))

    def test_not_protected_when_contested_or_known_wolf(self):
        two = self.CLAIM + [{"sender": 4, "content": "I am the seer. Player1 is a villager"}]
        self.assertIsNone(brain.protected_seer(state("Your role: VILLAGER"), two))
        self.assertIsNone(brain.protected_seer(state("Your role: SEER\nYour investigations: Player3 is wolf"), self.CLAIM))

    def test_llm_cannot_vote_the_lone_seer_claimant(self):
        from werewolf_agent.engine_base import load_engine_module
        LlmPolicy = load_engine_module("llm").LlmPolicy
        class L:
            def chat(self, *a, **k): return '{"action_id": "3", "seat": 3, "reason": "herd"}'
        p = LlmPolicy(L(), log=lambda *a: None)
        s = state("Your role: VILLAGER")
        self.assertNotEqual(p._pledge(s, self.CLAIM), 3)
        self.assertNotEqual(target(p.decide(s, self.CLAIM)), 3)

    def test_guarded_overrides_custom_policy_and_speech_matches_vote(self):
        from werewolf_agent.combinators import Guarded
        class Herd:
            def decide(self, s, m): return next({"input": a["input"], "reason": "herd"} for a in brain.legal(s) if a["seat"] == 3)
            def opener(self, s, m): return "hi"
            def final_word(self, s, m): return "I vote Player3"
            def vote_target(self, s, m): return 3
            def commit(self, s, t): self.t = t
        h = Herd(); g = Guarded(h, log=lambda *a: None)
        s = state("Your role: VILLAGER")
        d = g.decide(s, self.CLAIM)
        self.assertNotEqual(target(d), 3)
        self.assertEqual(h.t, target(d))            # inner was told the guarded target



class EngineFileContractTests(unittest.TestCase):
    """--policy path/to/engine.py : the file must satisfy the whole policy contract."""

    def _write(self, name, src):
        d = tempfile.mkdtemp(prefix="ww_engine_")
        path = os.path.join(d, name)
        open(path, "w", encoding="utf-8").write(src)
        return path

    def _build(self, path, **cfg):
        from werewolf_agent.engine_base import build, Ctx
        return build({"type": path, **cfg}, Ctx(log=lambda *a: None))

    GOOD_CLASS = '''
from werewolf_agent import brain
from werewolf_agent.engine_base import BasePolicy
class Policy(BasePolicy):
    def opener(self, s, msgs): return "hello table"
'''

    def test_builtin_engines_are_files_in_engine_dir(self):
        from werewolf_agent.engine_base import ENGINE_DIR, build, Ctx
        for n in ("rules", "llm", "hybrid"):
            self.assertTrue((ENGINE_DIR / f"{n}.py").is_file())
        ctx = Ctx(log=lambda *a: None)
        class Dead:
            def chat(self, *a, **k): raise RuntimeError("down")
        ctx._llm = Dead()
        for n in ("rules", "llm", "hybrid", "example_custom"):
            p = build(n, ctx)
            self.assertTrue(p.opener(state("Your role: VILLAGER"), []))

    def test_class_file_loads_and_gets_default_methods(self):
        p = self._build(self._write("good.py", self.GOOD_CLASS))
        s = state("Your role: SEER\nYour investigations: Player3 is wolf")
        self.assertEqual(p.opener(s, []), "hello table")
        self.assertEqual(target(p.decide(s, [])), 3)                   # inherited rules
        self.assertEqual(p.vote_target(s, []), 3)

    def test_create_function_with_cfg_and_ctx(self):
        src = '''
from werewolf_agent.engine_base import BasePolicy
class P(BasePolicy):
    def __init__(self, word): self.word = word
    def opener(self, s, msgs): return self.word
def create(ctx, word="hi"): return P(word)
'''
        p = self._build(self._write("fac.py", src), word="yo")
        self.assertEqual(p.opener(state("Your role: VILLAGER"), []), "yo")

    def test_module_level_functions_get_adapted(self):
        src = '''
from werewolf_agent import brain
def decide(s, msgs): return brain.decide(s, msgs)
def opener(s, msgs): return "plain functions"
def final_word(s, msgs): return "I vote Player0"
'''
        p = self._build(self._write("funcs.py", src))
        s = state("Your role: VILLAGER")
        self.assertEqual(p.opener(s, []), "plain functions")
        self.assertIsNotNone(p.vote_target(s, []))                    # optional methods supplied
        p.commit(s, 2)

    def _bad(self, src, needle):
        from werewolf_agent.engine_base import PolicyContractError
        with self.assertRaises(PolicyContractError) as cm:
            self._build(self._write("bad.py", src))
        self.assertIn(needle, str(cm.exception))

    def test_missing_methods_rejected(self):
        self._bad("class Policy:\n    def decide(self, s, msgs): return None\n", "missing method")

    def test_wrong_signature_rejected(self):
        self._bad("class Policy:\n    def decide(self, s): return None\n"
                  "    def opener(self, s, msgs): return 'x'\n    def final_word(self, s, msgs): return 'x'\n", "(s, msgs)")

    def test_decide_must_return_a_legal_input(self):
        src = ("class Policy:\n    def decide(self, s, msgs): return {'input': {'action_id': '99'}}\n"
               "    def opener(self, s, msgs): return 'x'\n    def final_word(self, s, msgs): return 'x'\n")
        self._bad(src, "not one of legal_actions")

    def test_speech_must_be_short_nonempty_string(self):
        base = "class Policy:\n    def decide(self, s, msgs): return None\n    def final_word(self, s, msgs): return 'x'\n"
        self._bad(base + "    def opener(self, s, msgs): return ''\n", "non-empty str")
        self._bad(base + "    def opener(self, s, msgs): return 'w ' * 60\n", "at most 50")

    def test_exception_and_nothing_defined_and_import_error(self):
        self._bad("class Policy:\n    def decide(self, s, msgs): raise KeyError('x')\n"
                  "    def opener(self, s, msgs): return 'x'\n    def final_word(self, s, msgs): return 'x'\n", "raised KeyError")
        self._bad("x = 1\n", "defines no engine")
        self._bad("import definitely_not_a_module\n", "failed to import")

    def test_unknown_name_lists_available_engines(self):
        from werewolf_agent.engine_base import build, Ctx
        with self.assertRaises(ValueError) as cm:
            build("no_such_engine", Ctx())
        self.assertIn("rules", str(cm.exception))

class ImplicitSeerClaimTests(unittest.TestCase):
    """Real game 873f6d42: the seer said "I found Player0 is a wolf" without the word 'seer'; we voted them."""

    def test_found_result_counts_as_claim_but_suspicion_does_not(self):
        self.assertTrue(brain.is_seer_claim("I found Player0 is a wolf, we should vote them out."))
        self.assertTrue(brain.is_seer_claim("I've learned that Player2 is a villager."))
        self.assertFalse(brain.is_seer_claim("I think Player0 might be the wolf."))
        self.assertFalse(brain.is_seer_claim("I'm not sure yet, but I think Player0 seems suspicious."))

    def test_villager_does_not_vote_the_implicit_seer(self):
        msgs = [{"seq": i, "sender": 6, "recipients": [], "type": "chat", "content": c} for i, c in enumerate(
            ["I think Player0 might be the wolf.", "I found Player0 is a wolf, so we should consider that."])]
        s = state("=== Werewolf ===" + chr(10) + "Your role: VILLAGER" + chr(10) + "You do not know anyone else's role." + chr(10) + "Day 1 | phase day_vote | alive 7/7", me=3)
        self.assertEqual(brain.protected_seer(s, msgs), 6)
        self.assertEqual(target(brain.decide(s, msgs)), 0)


if __name__ == "__main__":
    unittest.main()
