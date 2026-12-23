import math

import pytest
import torch

from src.models.ama import AMA, MERGES, n_branches, squeeze_ratios


@pytest.mark.parametrize("f,n", [(1, 2), (4, 2), (5, 3), (13, 4), (30, 6), (279, 17)])
def test_eq1_n_branches(f, n):
    assert n_branches(f) == n


def test_squeeze_ratios():
    r = squeeze_ratios(4)
    assert r[0] == pytest.approx(0.25) and r[-1] == pytest.approx(1.0) and len(r) == 4


@pytest.mark.parametrize("merge", MERGES)
def test_forward_shapes(merge):
    torch.manual_seed(0)
    m = AMA(30, 3, merge=merge)
    x = torch.randn(8, 30)
    assert m(x).shape == (8, 3)
    a = m.attention(x)
    assert a["S"].shape == (8, n_branches(30), 30)
    assert a["Wlz"].shape == a["z"].shape == a["tra"].shape == (8, 30)
    assert ((a["S"] >= 0) & (a["S"] <= 1)).all()  # sigmoid


def test_excitation_hidden_sizes():
    m = AMA(30, 2)
    assert [b.fc1.out_features for b in m.branches] == [5, 10, 15, 20, 25, 30]


def test_tra_init():
    assert torch.allclose(AMA(5, 2).W_t, 0.1 * torch.eye(5))
    assert torch.count_nonzero(AMA(5, 2, tra_init="zeros").W_t) == 0


def test_tra_is_matrix_product():
    torch.manual_seed(0)
    m = AMA(6, 2)
    with torch.no_grad():
        m.W_t.copy_(torch.randn(6, 6))
    x = torch.randn(4, 6)
    a = m.attention(x)
    assert torch.allclose(a["tra"], a["z"] @ torch.sigmoid(m.W_t), atol=1e-6)


def test_zero_init_tra_kills_signal():
    """Key finding for RQ4: z is a LayerNorm output, so it sums to 0 over the features.
    With W_t = 0, sigmoid(W_t) = 0.5 * all-ones matrix -> TrA = 0.5 * sum(z) = 0 for EVERY input,
    and the gradient reaching the excitation branches is also 0 at the first step."""
    torch.manual_seed(0)
    m = AMA(10, 2, tra_init="zeros")
    x = torch.randn(16, 10)
    assert m.attention(x)["tra"].abs().max() < 1e-5
    loss = m(x).pow(2).sum()
    loss.backward()
    g = sum(p.grad.abs().sum() for b in m.branches for p in b.parameters())
    assert g < 1e-5
    assert m.W_t.grad.abs().sum() > 0  # only W_t receives a gradient -> the network can still start by itself


def test_identity_init_tra_is_nearly_off():
    """With W_t = 0.1·I: sigmoid -> 0.5 + 0.025 on the diagonal -> TrA ≈ 0.025·z (because sum z = 0)."""
    torch.manual_seed(0)
    m = AMA(10, 2)
    x = torch.randn(16, 10)
    a = m.attention(x)
    expected = (torch.sigmoid(torch.tensor(0.1)) - 0.5) * a["z"]
    assert torch.allclose(a["tra"], expected, atol=1e-5)


@pytest.mark.parametrize("exc,tra", [(False, True), (True, False), (False, False)])
def test_ablations_run(exc, tra):
    m = AMA(12, 1, use_excitation=exc, use_tra=tra)
    assert m(torch.randn(3, 12)).shape == (3, 1)
    assert hasattr(m, "W_t") == tra


def test_param_count_sublinear_branches():
    # number of branches ~ sqrt(f): f=279 -> 17 branches (not 279)
    assert len(AMA(279, 13).branches) == math.ceil(math.sqrt(279))


def test_add_and_avg_merge_are_equivalent():
    """Finding for RQ4: avg = add / n, and LayerNorm is invariant to multiplication by a positive constant
    -> 'add' and 'avg' are the SAME function (they differ only through LayerNorm's eps). During training,
    tiny differences (eps, float32 rounding) can still be amplified, see src/eval/init_diagnostics.py."""
    torch.manual_seed(0)
    a = AMA(20, 3, merge="add")
    torch.manual_seed(0)
    b = AMA(20, 3, merge="avg")
    x = torch.randn(64, 20)
    assert torch.allclose(a(x), b(x), atol=1e-4)


def test_elementwise_tra_and_ln_eps():
    m = AMA(7, 2, tra_mode="elementwise", ln_eps=1e-3)
    assert m.W_t.shape == (7,) and m.ln1.eps == 1e-3
    a = m.attention(torch.randn(4, 7))
    assert torch.allclose(a["tra"], a["z"] * torch.sigmoid(m.W_t))


def test_hadamard_merge_vanishes_with_many_branches():
    """The product of n sigmoid values shrinks exponentially in n; merge add does not."""
    torch.manual_seed(0)
    med = {f: AMA(f, 2, merge="hadamard").attention(torch.randn(32, f))["Wl"].median().item() for f in (9, 261)}
    assert med[9] > 1e-2 > 1e-4 > med[261]
