"""The XL chat template: ChatML over the tiktoken `gpt2` encoding with two reserved ids.

A turn renders as `<|im_start|>role\\ncontent<|im_end|>\\n`. The renderer tokenizes the text
pieces separately and inserts the special ids directly, so the prompt ids are a prefix of the
full ids and special strings inside a content never become special ids.
"""
import hashlib

import tiktoken

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
IM_START_ID = 50258
IM_END_ID = 50259
EOS_ID = 50256
PREDICT_TOKEN_ID = 50257
PAD_TOKEN_ID = 50303
VOCAB_SIZE = 50304
STOP_IDS = (IM_END_ID, EOS_ID)
ROLES = ("system", "user", "assistant")
ASSISTANT_HEADER = f"{IM_START}assistant\n"
VERSION = "xl-chatml-v1"

_SPECIAL_TEXT = {IM_START_ID: IM_START, IM_END_ID: IM_END}
_TEMPLATE_RULES = (
    f"{VERSION}:{IM_START}:{IM_START_ID}:{IM_END}:{IM_END_ID}:{ASSISTANT_HEADER!r}:"
    f"{STOP_IDS}:role-newline-content-end-newline:split-pieces"
)


def encoding():
    return tiktoken.get_encoding("gpt2")


def template_digest():
    return hashlib.sha256(_TEMPLATE_RULES.encode()).hexdigest()


def validate(messages, *, add_generation_prompt=False):
    """Fail unless the message list is a chat the renderer accepts."""
    if not messages:
        raise ValueError("Empty message list")
    for message in messages:
        if message["role"] not in ROLES or not isinstance(message["content"], str):
            raise ValueError(f"Unsupported message with role {message.get('role')!r}")
    rest = messages[1:] if messages[0]["role"] == "system" else messages
    if not rest or any(message["role"] == "system" for message in rest):
        raise ValueError("A chat has one optional system turn, then user and assistant turns")
    for index, message in enumerate(rest):
        expected = "user" if index % 2 == 0 else "assistant"
        if message["role"] != expected:
            raise ValueError(f"Turn {index} is {message['role']}, expected {expected}")
    last = "user" if add_generation_prompt else "assistant"
    if messages[-1]["role"] != last:
        raise ValueError(f"The chat must end with a {last} turn")


def pieces(messages, *, add_generation_prompt=False):
    """(text or special id, supervised) pieces in order; text pieces are tokenized as such."""
    validate(messages, add_generation_prompt=add_generation_prompt)
    out = []
    for message in messages:
        supervised = message["role"] == "assistant"
        out.append((IM_START_ID, False))
        out.append((f"{message['role']}\n", False))
        out.append((message["content"], supervised))
        out.append((IM_END_ID, supervised))
        out.append(("\n", False))
    if add_generation_prompt:
        out.append((IM_START_ID, False))
        out.append(("assistant\n", False))
    return out


def render(messages, *, add_generation_prompt=False):
    """The chat as one string with the special tokens spelled out."""
    return "".join(
        _SPECIAL_TEXT.get(piece, piece) if isinstance(piece, int) else piece
        for piece, _ in pieces(messages, add_generation_prompt=add_generation_prompt)
    )


def encode(messages, enc=None, *, add_generation_prompt=False):
    """Token ids of the chat and the assistant mask (1 on assistant content and `<|im_end|>`)."""
    enc = enc or encoding()
    ids, mask = [], []
    for piece, supervised in pieces(messages, add_generation_prompt=add_generation_prompt):
        if isinstance(piece, int):
            ids.append(piece)
            mask.append(int(supervised))
            continue
        # Special strings inside text stay text: they are never the reserved ids.
        for token in enc.encode(piece, disallowed_special=()):
            ids.append(token)
            mask.append(int(supervised))
    return ids, mask


def encode_prompt(messages, enc=None):
    """Ids that ask for the next assistant turn; a finished assistant turn is dropped."""
    if messages and messages[-1]["role"] == "assistant":
        messages = messages[:-1]
    return encode(messages, enc, add_generation_prompt=True)[0]


def decode(ids, enc=None):
    """Text with the reserved ids spelled out; the SPS predict id and padding are refused."""
    enc = enc or encoding()
    out, run = [], []

    def flush():
        if run:
            out.append(enc.decode(run))
            run.clear()

    for token in ids:
        if token in _SPECIAL_TEXT:
            flush()
            out.append(_SPECIAL_TEXT[token])
        elif token in (PREDICT_TOKEN_ID, PAD_TOKEN_ID) or not 0 <= token < VOCAB_SIZE:
            raise ValueError(f"Token {token} is not chat text")
        else:
            run.append(token)
    flush()
    return "".join(out)
