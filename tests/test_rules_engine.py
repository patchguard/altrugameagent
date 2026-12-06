"""engine/rules.py and engine/example_custom.py are self-contained engines: each must play every role by itself."""
import os
import re
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("WEREWOLF_LOG_DIR", os.path.join(os.path.dirname(__file__), "_logs"))
from test_agent import state, target          # noqa: E402
from werewolf_agent.engine_base import load_engine_module   # noqa: E402

VILLAGER = "Your role: VILLAGER\nYou do not know anyone else's role."
WOLF = "Your role: WOLF\nYour fellow wolves: Player2"
SEER_SEES_3 = "Your role: SEER\nYour investigations: Player3 is wolf, Player2 is villager"


def chat(sender, text, seq=0):
    return {"seq": seq, "sender": sender, "recipients": [], "type": "chat", "content": text}


class EngineSelfContained(unittest.TestCase):
    def test_no_framework_imports(self):
        for name in ("rules", "example_custom"):
            src = open(load_engine_module(name).__file__, encoding="utf-8").read()
            self.assertIsNone(re.search(r"^\s*(from|import)\s+werewolf_agent", src, re.M), name)


class RulesEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_engine_module("rules")

    def P(self, **kw):
        return self.mod.create(None, **kw)

    def test_seer_investigates_then_votes_checked_wolf_and_announces(self):
        p = self.P()
        self.assertIn(target(p.decide(state("Your role: SEER", kinds=("Investigate",)), [])), range(7))
        s = state(SEER_SEES_3)
        self.assertEqual(target(p.decide(s, [])), 3)
        self.assertIn("I am the seer", p.opener(s, []))
        self.assertIn("Player3 is a wolf", p.opener(s, []))
        self.assertIn("Player3", p.final_word(s, []))

    def test_seer_never_re_investigates(self):
        obs = "Your role: SEER\nYour investigations: Player0 is villager, Player2 is villager, Player3 is villager"
        self.assertNotIn(target(self.P().decide(state(obs, kinds=("Investigate",)), [])), (0, 2, 3))

    def test_wolf_never_targets_ally_or_self_and_hides_role(self):
        p = self.P()
        for kinds in (("Kill",), ("Vote to eliminate",)):
            for me in (1, 4):
                self.assertNotIn(target(p.decide(state(WOLF, me=me, kinds=kinds), [])), (2, me))
        s = state(WOLF)
        for text in (p.opener(s, []), p.final_word(s, [])):
            self.assertNotIn("wolf", text.lower())
            self.assertNotIn("Player2", text)

    def test_wolf_kills_the_seer_claimant(self):
        msgs = [chat(5, "I am the seer. I investigated Player4 and Player4 is a villager.")]
        self.assertEqual(target(self.P().decide(state(WOLF, me=1, kinds=("Kill",)), msgs)), 5)

    def test_wolf_follows_leader_kill_message(self):
        obs = "Your role: WOLF\nYour fellow wolves: Player0"
        msgs = [{"seq": 1, "sender": 0, "recipients": [1], "type": "chat", "content": "Kill Player6 tonight."}]
        self.assertEqual(target(self.P().decide(state(obs, me=1, kinds=("Kill",)), msgs)), 6)

    def test_villager_trusts_lone_claim_and_never_votes_it(self):
        msgs = [chat(6, "I think Player0 might be the wolf."),
                chat(6, "I found Player0 is a wolf, so we should consider that.", 1)]
        p, s = self.P(), state(VILLAGER, me=3)
        self.assertEqual(target(p.decide(s, msgs)), 0)
        self.assertIn("Player6", p.opener(s, msgs))

    def test_claim_accusing_me_is_a_lie(self):
        msgs = [chat(6, "I am the seer. I investigated Player3 and Player3 is a wolf.")]
        self.assertEqual(target(self.P().decide(state(VILLAGER, me=3), msgs)), 6)

    def test_overclaim_on_day_one_is_suspicious(self):
        msgs = [chat(4, "I am the seer. I investigated Player0 and Player0 is a villager. "
                        "I checked Player1 and Player1 is a villager.")]
        s = state(VILLAGER, me=3)
        s["game_state"]["day"] = 1                      # day 1: a real seer has exactly one result
        self.assertEqual(target(self.P().decide(s, msgs)), 4)

    def test_rival_claims_pick_the_one_with_a_refuted_result(self):
        obs = VILLAGER + "\nPlayer2 was villager"
        msgs = [chat(4, "I am the seer. I investigated Player2 and Player2 is a wolf."),
                chat(5, "I am the seer. I investigated Player1 and Player1 is a villager.", 1)]
        self.assertEqual(target(self.P().decide(state(obs, me=3, dead=(2,)), msgs)), 4)

    def test_vote_matches_final_word(self):
        p, s = self.P(), state("Your role: VILLAGER", me=1)
        said = p.final_word(s, [chat(0, "I vote Player5")])
        voted = target(p.decide(s, [chat(0, "I vote Player5"), chat(2, "I vote Player6")]))
        self.assertIn(f"Player{voted}", said)

    def test_abstains_when_everyone_is_cleared(self):
        obs = ("Your role: SEER\nYour investigations: Player0 is villager, Player2 is villager, "
               "Player3 is villager, Player4 is villager, Player5 is villager, Player6 is villager")
        self.assertEqual(self.P().decide(state(obs), [])["input"]["action_id"], "7")   # the Abstain action

    def test_weights_are_overridable_and_validated(self):
        with self.assertRaises(ValueError):
            self.P(no_such_weight=1)
        self.assertEqual(self.P(rival_claim=9).w["rival_claim"], 9.0)

    def test_speech_within_word_limit_for_all_roles(self):
        for obs in (VILLAGER, WOLF, SEER_SEES_3):
            p, s = self.P(), state(obs)
            for text in (p.opener(s, []), p.final_word(s, [])):
                self.assertTrue(0 < len(text.split()) <= 45, text)


class ExampleCustomTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_engine_module("example_custom")

    def test_every_role_acts_legally(self):
        for obs, kinds in ((VILLAGER, ("Vote to eliminate",)), (WOLF, ("Vote to eliminate",)),
                           (WOLF, ("Kill",)), ("Your role: SEER", ("Investigate",)), (SEER_SEES_3, ("Vote to eliminate",))):
            p, s = self.mod.create(None), state(obs, kinds=kinds)
            d = p.decide(s, [])
            self.assertIn(d["input"], [a["input"] for a in s["legal_actions"]["actions"]])

    def test_seer_votes_the_checked_wolf_and_wolf_spares_ally(self):
        p = self.mod.create(None)
        self.assertEqual(target(p.decide(state(SEER_SEES_3), [])), 3)
        self.assertNotIn(target(p.decide(state(WOLF, me=1, kinds=("Kill",)), [])), (1, 2))

    def test_villager_follows_a_seers_wolf_result_and_speech_matches_vote(self):
        p, s = self.mod.create(None), state(VILLAGER, me=3)
        msgs = [chat(6, "I am the seer. I investigated Player0 and Player0 is a wolf.")]
        said = p.final_word(s, msgs)
        self.assertEqual(target(p.decide(s, msgs)), 0)
        self.assertIn("Player0", said)

    def test_never_abstains_and_speech_is_short(self):
        p, s = self.mod.create(None), state(VILLAGER)
        self.assertNotEqual(p.decide(s, [])["input"]["action_id"], "7")
        for text in (p.opener(s, []), p.final_word(s, [])):
            self.assertTrue(0 < len(text.split()) <= 50)


class RealPlatformFormatTests(unittest.TestCase):
    """Found in a live test: game_state['alive'] holds NAMES, and the discussion phase has no legal actions."""

    def realistic(self, obs, me=3):
        s = state(obs, me=me)
        s["game_state"]["alive"] = [f"patchguard (Player{p}, Self-hosted)" for p in range(7)]
        s["legal_actions"] = {"actions": []}
        return s

    def test_speech_names_a_real_seat_in_every_engine(self):
        for name in ("rules", "example_custom"):
            for obs in (VILLAGER, WOLF, SEER_SEES_3):
                p = load_engine_module(name).create(None)
                s = self.realistic(obs)
                for text in (p.opener(s, []), p.final_word(s, [])):
                    self.assertNotRegex(text, r"Player[^\d\s.,:]", f"{name}: {text}")
                    self.assertTrue(0 < len(text.split()) <= 50)

    def test_vote_cast_matches_speech_with_real_format(self):
        for name in ("rules", "example_custom"):
            p = load_engine_module(name).create(None)
            said = p.final_word(self.realistic(VILLAGER), [chat(0, "I vote Player5")])
            voted = target(p.decide(state(VILLAGER, me=3), [chat(0, "I vote Player5")]))
            self.assertIn(f"Player{voted}", said, name)


if __name__ == "__main__":
    unittest.main()
