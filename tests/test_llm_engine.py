"""engine/llm.py: free-text speech must never accuse myself, a wolf ally, or the seer I trust."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("WEREWOLF_LOG_DIR", os.path.join(os.path.dirname(__file__), "_logs"))
from test_agent import state                              # noqa: E402
from werewolf_agent.engine_base import load_engine_module  # noqa: E402

M = load_engine_module("llm")
WOLF = "Your role: WOLF\nYour fellow wolves: Player2"          # me = Player1 in state(), ally = Player2
VILLAGER = "Your role: VILLAGER\nYou do not know anyone else's role."


class Scripted:
    """A fake model that returns the queued answers in order and records every prompt."""

    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []

    def chat(self, system, user, **kw):
        self.prompts.append(user)
        return self.answers.pop(0) if self.answers else "I will vote by the evidence."


def policy(*answers):
    return M.LlmPolicy(Scripted(*answers), log=lambda *a: None)


class IdentityTests(unittest.TestCase):
    def test_prompt_tells_the_model_who_it_is_and_who_its_allies_are(self):
        text = M._identity(state(WOLF, me=1), [])
        self.assertIn("You are Player1", text)
        self.assertIn("WOLF", text)
        self.assertIn("Player2", text)
        self.assertIn("never accuse", text)

    def test_context_carries_the_identity_block(self):
        p = policy("hello everyone")
        p.opener(state(WOLF, me=1), [])
        self.assertIn("You are Player1", p.llm.prompts[0])

    def test_villager_is_told_not_to_doubt_the_trusted_seer(self):
        msgs = [{"seq": 0, "sender": 6, "recipients": [], "type": "chat",
                 "content": "I am the seer. I investigated Player0 and Player0 is a wolf."}]
        self.assertIn("Do not call these players suspicious: Player6", M._identity(state(VILLAGER, me=3), msgs))


class ValidatorTests(unittest.TestCase):
    def off(self, obs=WOLF, me=1):
        return M._off_limits(state(obs, me=me), [])

    def test_self_accusation_is_rejected(self):
        bad = ("Player4 was the real seer. Player1 voting against the only seer claim is a massive red flag. "
               "I suspect Player1 is hiding as a wolf.")
        self.assertIn("Player1", M._speech_problem(bad, self.off()))

    def test_accusing_the_wolf_ally_is_rejected(self):
        self.assertIsNotNone(M._speech_problem("Player2, you voted against our dead seer. That looks suspicious.", self.off()))

    def test_accusing_others_is_fine(self):
        self.assertIsNone(M._speech_problem("I vote Player3. They only spoke after the vote shifted, which looks reactive.", self.off()))
        self.assertIsNone(M._speech_problem("Let's hear every claim before we vote.", self.off()))

    def test_neutral_mention_of_an_ally_is_fine_for_a_villager_but_not_a_wolf_target(self):
        # a villager has no allies, so only himself / the trusted seer are off limits
        self.assertIsNone(M._speech_problem("Player2 spoke first and said little.", self.off(VILLAGER, me=3)))


class SpeechRetryTests(unittest.TestCase):
    def test_bad_draft_is_rewritten_with_feedback(self):
        p = policy("Player2 is a wolf and acting suspicious, vote them.", "I think Player4 has been quiet and vague.")
        text = p.opener(state(WOLF, me=1), [])
        self.assertEqual(text, "I think Player4 has been quiet and vague.")
        self.assertEqual(len(p.llm.prompts), 2)
        self.assertIn("previous draft was rejected", p.llm.prompts[1])
        self.assertIn("Player2", p.llm.prompts[1])

    def test_two_bad_drafts_fall_back_to_the_rules_template(self):
        p = policy("Player2 looks suspicious to me.", "Player1 is hiding as a wolf.")
        text = p.opener(state(WOLF, me=1), [])
        self.assertNotIn("Player2", text)
        self.assertNotIn("wolf", text.lower())
        self.assertTrue(0 < len(text.split()) <= 50)

    def test_good_first_draft_costs_one_call(self):
        p = policy("Early read: Player5 has said nothing useful so far.")
        self.assertIn("Player5", p.opener(state(WOLF, me=1), []))
        self.assertEqual(len(p.llm.prompts), 1)

    def test_final_word_for_a_wolf_never_attacks_the_ally(self):
        p = policy('{"seat": 4, "reason": "quiet"}', "I vote Player4 because Player2 acts suspicious and sketchy.",
                   "I vote Player4. Their claims have not held up.")
        text = p.final_word(state(WOLF, me=1), [])
        self.assertIn("Player4", text)
        self.assertNotIn("Player2", text)


if __name__ == "__main__":
    unittest.main()
