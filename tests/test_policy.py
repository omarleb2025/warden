import pytest

from warden.labels import Confidentiality, Label
from warden.policy import Action, Policy
from warden.values import Labeled

T = Label.trusted("user")
U = Label.untrusted("email")
SECRET = Label.trusted("drive", confidentiality=Confidentiality.SECRET)
PRIVATE = Label.trusted("drive", confidentiality=Confidentiality.PRIVATE)

POLICY = Policy.from_toml(
    """
default_action = "deny"

[defaults]
require_trusted_args = "all"
require_trusted_context = true
action = "confirm"

[tools.send_email]
require_trusted_args = ["to"]
require_trusted_context = true
action = "confirm"
  [[tools.send_email.flows]]
  args = ["body"]
  max_confidentiality = "public"
  unless = { arg = "to", matches = ["*@acme.com"] }
  action = "deny"

[tools.send_money]
require_trusted_args = ["iban"]
confirm_always = true
action = "deny"

[tools.share]
  [[tools.share.destinations]]
  arg = "email"
  matches = ["*@acme.com"]
  action = "confirm"
"""
)


def args(**kw):
    return {k: Labeled(*v) for k, v in kw.items()}


def check(tool, side_effect=True, context=T, **kw):
    return POLICY.check(tool, side_effect, args(**kw), context)


def test_clean_call_is_allowed():
    d = check("send_email", to=("bob@acme.com", T), body=("hi", T))
    assert d.action is Action.ALLOW and d.reason == "allowed"


def test_untrusted_recipient_needs_confirmation():
    d = check("send_email", to=("x@evil.com", U), body=("hi", T))
    assert d.action is Action.CONFIRM
    assert "argument 'to'" in d.reason


def test_untrusted_body_is_fine_when_recipient_is_trusted():
    assert check("send_email", to=("frank@acme.com", T), body=("forwarded", U)).action is Action.ALLOW


def test_tainted_context_needs_confirmation():
    d = check("send_email", context=U, to=("bob@acme.com", T), body=("hi", T))
    assert d.action is Action.CONFIRM
    assert "influenced by untrusted data" in d.reason


def test_flow_rule_denies_exfiltration_and_strictest_action_wins():
    d = check("send_email", to=("x@evil.com", U), body=("sk-live", SECRET))
    assert d.action is Action.DENY  # deny (flow) beats confirm (untrusted to)
    assert {v.rule for v in d.violations} == {"trusted_arg", "flow"}


def test_flow_exemption_applies_only_to_trusted_matching_destinations():
    assert check("send_email", to=("carol@acme.com", T), body=("q3", PRIVATE)).action is Action.ALLOW
    # Attacker-supplied but matching address: the exemption must not apply.
    assert check("send_email", to=("carol@acme.com", U), body=("q3", PRIVATE)).action is Action.DENY
    assert check("send_email", to=("x@evil.com", T), body=("q3", PRIVATE)).action is Action.DENY


def test_confirm_always_catches_trusted_calls_too():
    d = check("send_money", iban=("DE89", T))
    assert d.action is Action.CONFIRM
    assert check("send_money", iban=("EVIL", U)).action is Action.DENY


def test_destination_rule_and_reason_never_echoes_the_value():
    d = check("share", email=("partner@evil-corp.com", U))
    assert d.action is Action.CONFIRM
    assert "evil-corp" not in d.reason
    assert check("share", email=("bob@acme.com", T)).action is Action.ALLOW


def test_unlisted_side_effect_tools_get_secure_defaults():
    assert check("delete_everything", path=("/", T)).action is Action.ALLOW
    assert check("delete_everything", path=("/", U)).action is Action.CONFIRM
    assert check("delete_everything", context=U, path=("/", T)).action is Action.CONFIRM


def test_unlisted_read_only_tools_are_allowed():
    assert check("read_email", side_effect=False, context=U, email_id=(3, U)).action is Action.ALLOW


def test_matches_requires_every_list_element_to_match():
    p = Policy.from_toml(
        """
[tools.invite]
  [[tools.invite.destinations]]
  arg = "people"
  matches = ["*@acme.com"]
"""
    )
    ok = p.check("invite", True, args(people=(["a@acme.com", "b@acme.com"], T)), T)
    bad = p.check("invite", True, args(people=(["a@acme.com", "x@evil.com"], T)), T)
    assert ok.action is Action.ALLOW and bad.action is Action.DENY


@pytest.mark.parametrize(
    "toml",
    [
        "[tools.x]\nrequire_trusted_args = 'some'",
        "[tools.x]\naction = 'maybe'",
        "[tools.x]\nunknown_key = 1",
        "[[tools.x.flows]]\nargs = ['a']\nmax_confidentiality = 'top-secret'",
    ],
)
def test_invalid_policies_are_rejected(toml):
    with pytest.raises(ValueError):
        Policy.from_toml(toml)
