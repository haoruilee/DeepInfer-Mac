"""Sampling and speculative verification regressions, without reference weights."""

from types import SimpleNamespace

import numpy as np
import pytest

from deepinfer_mac.dspark import DSpark, _probs, accept
from deepinfer_mac.engine import SamplingParams, _distribution, sample, sample_lp


def test_top_p_precedes_top_k_in_both_samplers():
    logits = np.log([0.45, 0.30, 0.25])
    sp = SamplingParams(temperature=1, top_p=0.6, top_k=2, blacklist=())
    np.testing.assert_allclose(_probs(logits, sp), [0.6, 0.4, 0])
    np.testing.assert_allclose(np.exp(_distribution(logits, sp, None)), [0.6, 0.4, 0])


@pytest.mark.parametrize("drafts,expected", [([], (0, 1)), ([0], (0, 1)), ([1], (1, 1))])
def test_greedy_rejection_and_bonus_respect_blacklist(drafts, expected):
    logits = np.array([[10., 9., 0.], [10., 9., 0.]])
    sp = SamplingParams(temperature=0, blacklist=(0,))
    assert accept(logits, logits[:len(drafts)], drafts, sp, np.random.default_rng(0)) == expected


def test_stochastic_speculation_has_the_filtered_target_distribution():
    """Different filtered supports exercise acceptance, residual and bonus paths. The
    forbidden token has the largest raw logit; combined top-p/top-k changes the support."""
    sp = SamplingParams(temperature=1, top_p=0.6, top_k=2, blacklist=(0,))
    target = np.array([20., *np.log([0.45, 0.30, 0.25])])
    draft = np.array([20., *np.log([0.20, 0.50, 0.30])])
    rng = np.random.default_rng(419)
    counts = np.zeros(4)
    accepted = 0
    for _ in range(12000):
        d = sample(draft, sp, rng)
        acc, nxt = accept(np.stack([target, target]), draft[None], [d], sp, rng)
        counts[d if acc else nxt] += 1
        accepted += acc
        assert nxt != 0
    np.testing.assert_allclose(counts / counts.sum(), [0, .6, .4, 0], atol=0.015)
    assert 1000 < accepted < 11000


def test_top_logprobs_can_cover_the_whole_vocabulary():
    sp = SamplingParams(temperature=0, blacklist=(), top_logprobs=10)
    tok, lp, top = sample_lp(np.array([1., 2., 3.]), sp, np.random.default_rng(0))
    assert tok == 2 and len(top) == 3 and top[0] == (tok, lp)


class State:
    def __init__(self):
        self.tokens = [1]
        self.pos = 1

    def snapshot(self):
        return list(self.tokens)

    def restore(self, snapshot):
        self.tokens = list(snapshot)
        self.pos = len(self.tokens)


@pytest.mark.parametrize("wrong_draft", [False, True])
@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("stop", [None, 2, 3])
def test_generate_strict_tokens_state_and_logprobs(wrong_draft, adaptive, stop):
    table = np.array([[30., 3., 2., 1.], [30., 1., 3., 2.],
                      [30., 2., 1., 3.], [30., 3., 2., 1.]])

    class Model:
        def forward(self, st, tokens, **kwargs):
            st.tokens.extend(tokens)
            st.pos = len(st.tokens)
            return table[tokens], np.zeros((len(tokens), 1))

    ds = DSpark.__new__(DSpark)
    ds.model, ds.threshold, ds.ADAPTIVE = Model(), 0.0, adaptive
    ds.seed = lambda *args: None

    def draft(st, token, hidden, p, sp, rng):
        ids, rows = [], []
        for _ in range(4):
            rows.append(table[token])
            token = 1 if wrong_draft else 1 + token % 3
            ids.append(token)
        return ids, np.array(rows), np.ones(4)

    ds.draft = draft
    eng = SimpleNamespace(draft_len=4, tokenizer=SimpleNamespace(decode=lambda *args, **kwargs: ""))
    sp = SamplingParams(temperature=0, max_tokens=17, blacklist=(0,), top_logprobs=4)
    st = State()
    outs = list(ds.generate(eng, st, table[[1]], np.zeros((1, 1)), sp, np.random.default_rng(0), None,
                            set() if stop is None else {stop}, 1))
    expected = ([2, 3, 1] * 6)[:17]
    if stop is not None:
        expected = expected[:expected.index(stop) + 1]
    assert [o.token_id for o in outs] == expected
    assert st.tokens == [1] + expected[:-1]
    for previous, out in zip([1] + expected, outs):
        lp = _distribution(table[previous], sp, None)
        assert out.token_logprobs == lp[out.token_id]
        assert dict(out.top_logprobs) == dict(enumerate(lp))


def test_zero_tokens_does_not_sample_or_seed():
    ds = DSpark.__new__(DSpark)
    assert list(ds.generate(None, None, None, None, SamplingParams(max_tokens=0), None, None, set(), 0)) == []


def test_greedy_server_ids_and_mixed_logprobs():
    import mlx.core as mx
    from deepinfer_mac.serving import Request, Scheduler

    args = SimpleNamespace(vocab_size=129280, n_routed_experts=8)
    llm = SimpleNamespace(args=args, weights=SimpleNamespace(experts=SimpleNamespace(layouts={})))
    scheduler = Scheduler(llm, 2)
    scores = np.zeros((2, args.vocab_size), dtype=np.float32)
    scores[:, [0, 2, 129262, 129263, 129264]] = 10
    scores[0, [11, 17]] = 3  # ties choose the first unmasked token
    scores[1, 31] = 2
    events = []
    batch = []
    for _ in range(2):
        req = Request([5], SamplingParams(temperature=0), None, lambda k, v: events.append((k, v)))
        req.ready(0)
        batch.append(req)
    assert scheduler._sample_rows(batch, mx.array(scores)) == 2
    assert events[-2:] == [("tok", (11, None)), ("tok", (31, None))]
    batch[0].sp.blacklist = (11,)
    batch[1].sp.want_logprobs = True
    batch[1].sp.top_logprobs = 2
    scheduler._sample_rows(batch, mx.array(scores))
    assert events[-2] == ("tok", (0, None))
    token, lps = events[-1][1]
    assert token == 31
    assert lps[0][0] == _distribution(scores[1], batch[1].sp, None)[31]
    assert len(lps[0][1]) == 2
