import itertools

import pytest

from warden.labels import Confidentiality, Integrity, Label

ALL = [Label(i, c, frozenset(s)) for i in Integrity for c in Confidentiality for s in ([], ["email"], ["web", "drive"])]


@pytest.mark.parametrize("a,b", list(itertools.product(ALL, repeat=2)))
def test_join_is_commutative(a, b):
    assert a.join(b) == b.join(a)


@pytest.mark.parametrize("a,b,c", list(itertools.product(ALL[::3], repeat=3)))
def test_join_is_associative(a, b, c):
    assert a.join(b).join(c) == a.join(b.join(c))


@pytest.mark.parametrize("a", ALL)
def test_join_is_idempotent_with_bottom_identity(a):
    assert a.join(a) == a
    assert a.join(Label.bottom()) == a


@pytest.mark.parametrize("a,b", list(itertools.product(ALL, repeat=2)))
def test_join_is_an_upper_bound(a, b):
    """Taint only accumulates: the join is at least as untrusted and as secret as each input."""
    j = a.join(b)
    assert j.integrity <= min(a.integrity, b.integrity)
    assert j.confidentiality >= max(a.confidentiality, b.confidentiality)
    assert a.sources <= j.sources and b.sources <= j.sources
    assert a.flows_to(j) and b.flows_to(j)


def test_untrusted_is_absorbing():
    assert not (Label.trusted("user") | Label.untrusted("email")).is_trusted


def test_flows_to():
    secret = Label.trusted(confidentiality=Confidentiality.SECRET)
    public = Label.trusted()
    assert public.flows_to(secret)
    assert not secret.flows_to(public)
    assert not Label.untrusted().flows_to(Label.trusted())


def test_join_all_and_str():
    label = Label.join_all([Label.trusted("user"), Label.untrusted("web", confidentiality=Confidentiality.PRIVATE)])
    assert str(label) == "untrusted/private[user,web]"
    assert Label.join_all([]) == Label.bottom()
