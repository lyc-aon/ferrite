import pytest
from conftest import make_model

from ferrite import naming, suggest
from ferrite.models import Provider

DOG = "\U000f0a43 DOG: Barking at the mailman"
REPLY = "ENGLISH ICON WORDS: mailman, Dog, paw\nCODE: Dog\nNAME: Barking at the mailman.\n"


def parse(reply: str) -> naming.Label:
    label = naming.parse(reply)
    assert label is not None
    return label


def test_labels_become_names():
    dog = parse(REPLY)
    assert dog.name(None, own=False) == DOG
    assert parse(REPLY.replace("NAME: B", "NAME: Dog b")) == dog
    # The same with another icon.
    paw = parse(REPLY.replace("Dog, ", ""))
    assert paw.icon != dog.icon
    assert paw.name(DOG, own=False) is None
    # From before there were icons, and the user's own.
    assert dog.name("Biscuit", own=False) == DOG
    assert dog.name("Dog school", own=True) == "\U000f0a43 DOG: Dog school"
    assert naming.without_icon(DOG) == "DOG: Barking at the mailman"
    assert naming.without_icon("é: x") == "é: x"


def test_labels_without_an_icon_or_code():
    plain = parse("WORDS: knee\nCODE: KNEE\nNAME: Pain when running")
    assert plain.name(None, own=False) == "KNEE: Pain when running"
    assert plain.name("My knee", own=True) is None
    bare = parse("WORDS: dog\nCODE: far too long\nNAME: Biscuit")
    assert bare.name(None, own=False) == "Biscuit"


@pytest.mark.parametrize("reply", ["NONE", "KEEP", "", f"{REPLY}\nKEEP."])
def test_no_label(reply: str):
    assert naming.parse(reply) is None


def test_icons_are_found_by_name():
    assert naming.icon("Washing machine") == "\U000f072a"
    assert naming.icon("rust") == "\ue7a8"
    for none in ("", "mailman", "dog f0a43", "#"):
        assert naming.icon(none) is None


def test_names_are_safe_and_short():
    assert naming.clean(" a\x1b]0;b\x07\tc \nd") == "a]0;bc"
    assert naming.clean("é" * 100) == "é" * naming.MAX_LEN
    assert naming.clean(" \n") is None


def test_local_chats_are_named_locally():
    local = make_model("qwen")
    big = make_model("astra", provider=Provider.CHATGPT)
    small = make_model(naming.NAMING_MODEL, provider=Provider.CHATGPT)
    assert naming.choose_model(big, [local, big, small]) == small
    assert naming.choose_model(local, [local, big, small]) == local
    assert naming.choose_model(big, [local, big]) == big


def test_only_single_short_lines_are_suggestions():
    assert suggest.parse(" yes, go ahead\n") == "yes, go ahead"
    assert suggest.parse('"run it"') == "run it"
    for reply in ("", "SKIP", "Skip.", "They may:\n1. agree", "a " * 150):
        assert suggest.parse(reply) is None
