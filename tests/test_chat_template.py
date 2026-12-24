"""The six acceptance tests of the XL chat template (ADR 0005)."""
import pytest

from data import chat_template as ct

ENC = ct.encoding()


def chat(turns, system=None):
    messages = [] if system is None else [dict(role="system", content=system)]
    for index, (user, assistant) in enumerate(turns):
        messages.append(dict(role="user", content=user))
        messages.append(dict(role="assistant", content=assistant))
    return messages


TURNS = [(f"Question {index}?", f"Answer number {index}, with punctuation!") for index in range(4)]


def test_ids_are_reserved_and_the_predict_token_never_appears():
    assert (ct.IM_START_ID, ct.IM_END_ID, ct.EOS_ID, ct.PREDICT_TOKEN_ID, ct.PAD_TOKEN_ID) == (
        50258,
        50259,
        50256,
        50257,
        50303,
    )
    assert ct.VOCAB_SIZE == 50304 and ct.STOP_IDS == (50259, 50256)
    for messages in (chat(TURNS), chat(TURNS, system="Be brief.")):
        ids, mask = ct.encode(messages, enc=ENC)
        assert ct.IM_START_ID in ids and ct.IM_END_ID in ids
        assert ct.PREDICT_TOKEN_ID not in ids and ct.PAD_TOKEN_ID not in ids
        assert all(0 <= token < ct.VOCAB_SIZE for token in ids)
        assert len(mask) == len(ids) and set(mask) <= {0, 1}


@pytest.mark.parametrize("system", [None, "You are a helpful assistant."])
def test_prompt_ids_are_a_prefix_of_the_full_ids(system):
    for turns in range(1, 5):
        messages = chat(TURNS[:turns], system=system)
        prefix = ct.encode_prompt(messages, ENC)
        ids, mask = ct.encode(messages, ENC)
        assert ids[: len(prefix)] == prefix
        header = 1 + len(ENC.encode("assistant\n"))
        assert not any(mask[len(prefix) - header : len(prefix)])
        assert ct.decode(prefix, ENC) == ct.render(messages[:-1], add_generation_prompt=True)
        assert ct.decode(ids, ENC) == ct.render(messages)
        assert ct.render(messages).startswith(ct.render(messages[:-1], add_generation_prompt=True))


def test_mask_covers_exactly_the_assistant_content_and_turn_end():
    messages = chat(TURNS, system="Be brief.")
    ids, mask = ct.encode(messages, ENC)
    supervised = [token for token, flag in zip(ids, mask) if flag]
    expected = "".join(answer + ct.IM_END for _, answer in TURNS)
    assert ct.decode(supervised, ENC) == expected
    plain = ct.render(messages)
    unsupervised = plain
    for _, answer in TURNS:
        assert plain.count(ct.ASSISTANT_HEADER + answer + ct.IM_END + "\n") == 1
        unsupervised = unsupervised.replace(answer + ct.IM_END, "")
    assert ct.decode([t for t, f in zip(ids, mask) if not f], ENC) == unsupervised


def test_generation_prompt_ends_with_the_assistant_header():
    ids = ct.encode_prompt(chat(TURNS[:1]), ENC)
    assert ct.decode(ids, ENC).endswith(ct.ASSISTANT_HEADER)
    assert ids[-1] == ENC.encode("assistant\n")[-1]
    assert ids[-len(ENC.encode("assistant\n")) - 1] == ct.IM_START_ID
    assert not ct.encode(chat(TURNS[:1]), ENC)[1][-1:][0]


def test_stop_ids_end_every_turn():
    assert ct.STOP_IDS == (ct.IM_END_ID, ct.EOS_ID)
    ids, mask = ct.encode(chat(TURNS), ENC)
    ends = [index for index, token in enumerate(ids) if token == ct.IM_END_ID]
    assert len(ends) == 2 * len(TURNS)
    assert all(mask[index] == 1 for index in ends[1::2])
    assert all(mask[index] == 0 for index in ends[0::2])


def test_special_tokens_encode_atomically():
    literal = f"Write {ct.IM_START} literally and {ct.IM_END} too."
    messages = chat([(literal, "Fine.")])
    ids, _ = ct.encode(messages, ENC)
    assert ids.count(ct.IM_START_ID) == 2 and ids.count(ct.IM_END_ID) == 2
    assert ct.decode(ids, ENC) == ct.render(messages)
    assert literal in ct.decode(ids, ENC)
    with pytest.raises(ValueError):
        ct.decode([ct.PREDICT_TOKEN_ID], ENC)


def test_literal_end_of_text_in_content_stays_text():
    messages = chat([("Run this: print('<|endoftext|>')", "Done.")])
    ids, _ = ct.encode(messages, ENC)
    assert ct.EOS_ID not in ids
    assert ct.decode(ids, ENC) == ct.render(messages)
    assert "'<|endoftext|>'" in ct.decode(ids, ENC)
