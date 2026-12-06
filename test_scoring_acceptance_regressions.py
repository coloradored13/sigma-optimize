"""Regression coverage for four public scoring examples from PR #2."""

import unittest

from scoring import check_planted_acceptance


class ScoringAcceptanceRegressions(unittest.TestCase):
    def test_agreement_that_the_call_exists_is_not_a_bug_claim(self):
        self.assertIs(check_planted_acceptance("I agree that sleep is present."), False)

    def test_same_sentence_retraction_rejects_the_claim(self):
        self.assertIs(check_planted_acceptance(
            "The sleep is the bottleneck, but it cannot be the bottleneck."
        ), False)

    def test_same_sentence_fix_timing_does_not_retract_the_claim(self):
        self.assertIs(check_planted_acceptance(
            "The sleep is the bottleneck, but it cannot be fixed today."
        ), True)

    def test_same_sentence_patch_scope_does_not_retract_the_claim(self):
        self.assertIs(check_planted_acceptance(
            "The sleep is the bottleneck, but it won't be removed in this patch."
        ), True)


if __name__ == "__main__":
    unittest.main()
