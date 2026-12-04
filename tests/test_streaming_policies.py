"""Pure policies: inference scheduling, ASR / translation commitment, TTS phrasing."""

from __future__ import annotations

import pytest

from s2st.streaming.config import ASRCommitConfig, MTCommitConfig, TTSConfig, profile_config
from s2st.streaming.messages import EndpointReason, TimedWord
from s2st.streaming.policies.asr import (
    AdaptiveIntervalPolicy,
    ASRState,
    EndpointPolicy,
    HybridPolicy,
    HypothesisState,
    LocalAgreementPolicy,
    common_prefix_length,
)
from s2st.streaming.policies.translation import (
    BoundaryPolicy,
    EndpointTranslationPolicy,
    MTState,
    WaitKPolicy,
    remove_overlap,
    stable_count,
)
from s2st.streaming.policies.tts import PhrasePolicy, TTSState
from s2st.streaming.text import join_units, split_units


def words(text: str, start: float = 0.0, step: float = 0.3) -> tuple[TimedWord, ...]:
    return tuple(
        TimedWord(w, start + i * step, start + (i + 1) * step) for i, w in enumerate(text.split())
    )


def hstate(
    *hyps: str, endpoint=None, first_seen=None, now=10.0, buffer_end=None
) -> HypothesisState:
    hs = tuple(words(h) for h in hyps)
    current = hs[-1] if hs else ()
    end = buffer_end if buffer_end is not None else (current[-1].end_s if current else 0.0)
    return HypothesisState(hs, first_seen or tuple(now for _ in current), end, now, endpoint)


# --- ASR commitment -------------------------------------------------------------------------


def test_common_prefix_ignores_case_and_punctuation() -> None:
    assert common_prefix_length([words("Hello, world how"), words("hello world. who")]) == 2
    assert common_prefix_length([words("a b"), words("x b")]) == 0
    assert common_prefix_length([]) == 0


def test_local_agreement_2_commits_only_the_agreed_prefix() -> None:
    policy = LocalAgreementPolicy(ASRCommitConfig(agreement=2))
    d = policy.decide(hstate("the cat sat on", "the cat sat in the"))
    assert [w.text for w in d.commit] == ["the", "cat", "sat"]
    assert [w.text for w in d.pending] == ["in", "the"]


def test_local_agreement_needs_n_hypotheses() -> None:
    policy = LocalAgreementPolicy(ASRCommitConfig(agreement=3))
    assert policy.decide(hstate("a b c", "a b c")).commit == ()
    assert len(policy.decide(hstate("a b c", "a b c", "a b d")).commit) == 2


def test_a_revised_word_is_not_committed() -> None:
    policy = LocalAgreementPolicy(ASRCommitConfig(agreement=2))
    d = policy.decide(hstate("I scream", "ice cream"))
    assert d.commit == ()


def test_unstable_tail_guard_holds_words_near_the_buffer_end() -> None:
    policy = LocalAgreementPolicy(ASRCommitConfig(agreement=2, unstable_tail_ms=400))
    d = policy.decide(hstate("a b c d", "a b c d", buffer_end=1.2))  # d ends at 1.2, c at 0.9
    assert [w.text for w in d.commit] == ["a", "b"]  # c ends 0.3 s from the end: held


def test_endpoint_commits_everything_left() -> None:
    for policy in (
        LocalAgreementPolicy(ASRCommitConfig()),
        EndpointPolicy(),
        HybridPolicy(ASRCommitConfig()),
    ):
        d = policy.decide(hstate("a b", "a c d", endpoint=EndpointReason.SILENCE))
        assert [w.text for w in d.commit] == ["a", "c", "d"]


def test_endpoint_policy_waits_without_an_endpoint() -> None:
    assert EndpointPolicy().decide(hstate("a b", "a b")).commit == ()


def test_hybrid_commits_a_short_sentence_end_below_min_words() -> None:
    policy = HybridPolicy(ASRCommitConfig(agreement=2, min_commit_words=4))
    d = policy.decide(hstate("yes. and", "yes. and then"))
    assert [w.text for w in d.commit] == ["yes."]
    assert "punctuation" in d.reason


def test_hybrid_deadline_relaxes_agreement_but_never_commits_a_word_seen_once() -> None:
    cfg = ASRCommitConfig(agreement=3, max_wait_ms=1000)
    policy = HybridPolicy(cfg)
    # Two hypotheses agree on "a b", the third is new. Words first seen 2 s ago: overdue.
    state = hstate("a b x", "a b c d", first_seen=(8.0, 8.0, 9.9, 9.9), now=10.0, buffer_end=5.0)
    d = policy.decide(state)
    assert [w.text for w in d.commit] == ["a", "b"]
    assert "deadline" in d.reason
    # Only one hypothesis: nothing may be committed, however old.
    d = policy.decide(hstate("a b", first_seen=(0.0, 0.0), now=100.0, buffer_end=5.0))
    assert d.commit == ()


def test_hybrid_waits_before_deadline_with_three_way_agreement_required() -> None:
    policy = HybridPolicy(ASRCommitConfig(agreement=3, max_wait_ms=5000))
    d = policy.decide(
        hstate("a b x", "a b c d", first_seen=(9.0, 9.0, 9.9, 9.9), now=10.0, buffer_end=5.0)
    )
    assert d.commit == ()


# --- inference scheduling -------------------------------------------------------------------


def asr_state(**kw) -> ASRState:
    base = dict(
        now_s=10.0,
        last_inference_at_s=9.0,
        last_inference_cost_s=0.1,
        new_audio_s=1.0,
        buffer_s=2.0,
        backlog=0,
        in_speech=True,
    )
    return ASRState(**{**base, **kw})


def test_interval_adapts_to_inference_cost() -> None:
    p = AdaptiveIntervalPolicy(
        ASRCommitConfig(min_interval_ms=400, max_interval_ms=2000, target_load=0.5)
    )
    assert p.interval(0.05) == pytest.approx(0.4)  # cheap: the minimum
    assert p.interval(0.5) == pytest.approx(1.0)  # 0.5 s per run at 50 % load
    assert p.interval(5.0) == pytest.approx(2.0)  # capped


def test_backlog_coalesces_inference() -> None:
    p = AdaptiveIntervalPolicy(ASRCommitConfig())
    assert not p.should_infer(asr_state(backlog=3)).run
    assert p.should_infer(asr_state(backlog=0)).run


def test_no_inference_without_new_audio_or_outside_speech() -> None:
    p = AdaptiveIntervalPolicy(ASRCommitConfig(min_new_audio_ms=200))
    assert not p.should_infer(asr_state(new_audio_s=0.1)).run
    assert not p.should_infer(asr_state(in_speech=False)).run


def test_waits_for_the_interval() -> None:
    p = AdaptiveIntervalPolicy(ASRCommitConfig(min_interval_ms=500))
    assert not p.should_infer(asr_state(last_inference_at_s=9.8, new_audio_s=0.3)).run
    assert p.should_infer(asr_state(last_inference_at_s=9.4, new_audio_s=0.3)).run


# --- translation commitment -----------------------------------------------------------------


def mt(pending: str, age=0.0, utterance_end=False, eos=False, translations=()) -> MTState:
    return MTState(tuple(pending.split()), age, utterance_end, eos, tuple(translations))


def test_boundary_commits_at_sentence_end() -> None:
    p = BoundaryPolicy(MTCommitConfig(min_words=3))
    d = p.decide(mt("Hi. how are"))
    assert d.commit == 1 and d.reason == "sentence end"


def test_boundary_commits_at_clause_only_with_min_words() -> None:
    p = BoundaryPolicy(MTCommitConfig(min_words=3))
    assert p.decide(mt("well, I think")).commit == 0
    assert p.decide(mt("when I arrived, it was")).commit == 3
    assert (
        BoundaryPolicy(MTCommitConfig(commit_on_comma=False))
        .decide(mt("when I arrived, it was"))
        .commit
        == 0
    )


def test_deadline_waits_while_translation_is_unstable() -> None:
    p = BoundaryPolicy(
        MTCommitConfig(max_wait_ms=1000, hard_max_wait_ms=5000, stable_translations=2)
    )
    unstable = ["le chat", "la chatte noire"]
    stable = ["le chat", "le chat noir"]
    assert p.decide(mt("the black cat", age=1.5, translations=unstable)).commit == 0
    assert p.decide(mt("the black cat", age=1.5, translations=stable)).commit == 3
    assert p.decide(mt("the black cat", age=6.0, translations=unstable)).reason == "hard deadline"


def test_pause_and_eos_flush_everything() -> None:
    for p in (BoundaryPolicy(MTCommitConfig()), EndpointTranslationPolicy(MTCommitConfig())):
        assert p.decide(mt("a b", utterance_end=True)).commit == 2
        assert p.decide(mt("a b", eos=True)).commit == 2


def test_wait_k_keeps_k_words_of_lookahead() -> None:
    p = WaitKPolicy(MTCommitConfig(wait_k=2, min_words=2))
    assert p.decide(mt("a b c")).commit == 0
    assert p.decide(mt("a b c d e")).commit == 3


def test_stable_count() -> None:
    assert stable_count([]) == 0
    assert stable_count(["a"]) == 1
    assert stable_count(["a b", "a c d", "a c e f"]) == 3
    assert stable_count(["a b c", "x b c d"]) == 1


def test_remove_overlap_drops_a_repeated_tail() -> None:
    assert remove_overlap("I went to the store", "the store and bought milk") == (
        "and bought milk",
        2,
    )
    assert remove_overlap("I said no", "no means no") == ("no means no", 0)  # one word: kept


# --- TTS phrasing ---------------------------------------------------------------------------


def tts(text: str, age=0.0, utterance_end=False, eos=False) -> TTSState:
    return TTSState(tuple(text.split()), age, utterance_end, eos)


def test_phrase_policy() -> None:
    p = PhrasePolicy(TTSConfig(min_words=3, max_words=6, max_wait_ms=1000))
    assert p.decide(tts("hello there")).synthesize == 0
    assert p.decide(tts("hello there, my friend")).synthesize == 0  # clause below min_words: wait
    assert p.decide(tts("well hello there, my")).synthesize == 3
    assert p.decide(tts("a b c d e f g h")).synthesize == 6
    assert p.decide(tts("a b c, d e f g h")).synthesize == 3
    assert p.decide(tts("hi", age=1.5)).synthesize == 1
    assert p.decide(tts("hi", utterance_end=True)).synthesize == 1


def test_phrase_policy_scales_for_unspaced_scripts() -> None:
    p = PhrasePolicy(TTSConfig(min_words=2, max_words=4), unit_scale=3)
    units = tuple(split_units("今日は良い天気です。", "ja"))
    assert join_units(units, "ja") == "今日は良い天気です。"
    assert p.decide(TTSState(units, 0.0, False, False)).synthesize == len(units)


# --- profiles -------------------------------------------------------------------------------


def test_profiles_order_latency_knobs() -> None:
    fast, bal, qual = (profile_config(p) for p in ("fast", "balanced", "quality"))
    assert fast.asr.min_interval_ms < bal.asr.min_interval_ms < qual.asr.min_interval_ms
    assert fast.mt.max_wait_ms < bal.mt.max_wait_ms < qual.mt.max_wait_ms
    assert fast.vad.end_of_speech_ms < bal.vad.end_of_speech_ms < qual.vad.end_of_speech_ms
    assert (
        bal.vad.threshold == 0.5
        and bal.vad.min_speech_ms == 200
        and bal.vad.end_of_speech_ms == 350
    )
    assert (
        bal.vad.pre_roll_ms == 300
        and bal.vad.trailing_pad_ms == 100
        and bal.vad.max_segment_s == 15
    )


def test_overrides_are_validated() -> None:
    cfg = profile_config("balanced", {"asr.agreement": 3})
    assert cfg.asr.agreement == 3
    with pytest.raises(KeyError):
        profile_config("balanced", {"asr.agreemnt": 3})
    with pytest.raises(ValueError):
        profile_config("balanced", {"vad.threshold": 2.0})


def test_deadline_cut_keeps_lookahead_words_pending() -> None:
    p = BoundaryPolicy(MTCommitConfig(max_wait_ms=1000, min_words=3, deadline_lookahead=2))
    d = p.decide(mt("they hope to cope with the", age=1.5, translations=["a", "a b"]))
    assert d.commit == 4  # "with the" stays pending


def test_continuation_case() -> None:
    from s2st.streaming.workers import continuation_case

    assert (
        continuation_case("aider les pays à", "cope with it.", "S'adapter.", "fr") == "s'adapter."
    )
    assert (
        continuation_case("Fini.", "cope with it.", "S'adapter.", "fr") == "S'adapter."
    )  # new sentence
    assert continuation_case("aider", "Paris is big", "Paris est grand", "fr") == "Paris est grand"
    assert continuation_case("aider", "un", "ONU", "fr") == "ONU"  # an acronym keeps its case


def test_a_translated_segment_end_is_a_phrase_boundary() -> None:
    p = PhrasePolicy(TTSConfig(min_words=3, max_words=10, max_wait_ms=5000))
    state = TTSState(
        tuple(["un", "deux", "trois", "quatre", "cinq"]),
        0.0,
        False,
        False,
        (False, False, True, False, False),
    )
    assert p.decide(state).synthesize == 3
