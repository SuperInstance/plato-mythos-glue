"""Tests for plato-mythos-glue — tile encoding, room loading and dataset export."""
import json
import urllib.error
import urllib.request

import pytest

from plato_mythos_glue import (
    decode_output,
    encode_tile,
    export_tiles_as_hf,
    load_rooms,
    room_to_expert_config,
)


class FakeResponse:
    def __init__(self, payload):
        self._payload = json.dumps(payload).encode()

    def read(self):
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


# ---- tile encoder ---------------------------------------------------------


def test_encode_tile_produces_ids():
    out = encode_tile({"question": "what is knowledge", "answer": "it is a room"})
    assert len(out["token_ids"]["question"]) == 32
    assert len(out["token_ids"]["answer"]) == 32
    assert isinstance(out["domain_id"], int)


def test_encode_tile_accepts_short_aliases():
    out = encode_tile({"q": "what is truth", "a": "a virtue"})
    assert out["token_ids"]["question"][0] == 2  # <bos>


def test_encode_tile_unknown_domain_falls_back_to_general():
    out = encode_tile({"question": "x", "answer": "y", "domain": "not-a-domain"})
    assert out["domain_id"] == 11  # "general" in the domain list


def test_encode_tile_known_domain():
    out = encode_tile({"question": "x", "answer": "y", "domain": "ethics"})
    assert out["domain_id"] == 2


def test_encode_tile_confidence_vector():
    out = encode_tile({"question": "x", "answer": "y", "confidence": 0.5})
    assert len(out["confidence"]) == 32
    assert all(c == out["confidence"][0] for c in out["confidence"])


def test_encode_tile_handles_non_dict():
    # A non-dict tile encodes as an empty <bos><eos> sequence, padded to max_len.
    ids = encode_tile("not a dict")["token_ids"]["question"]
    assert ids[:2] == [2, 3]  # <bos>, <eos>
    assert ids[2:] == [0] * 30  # <pad>


def test_decode_output_round_trips_text():
    # Only vocabulary words survive the round trip; unknown words decode to <unk>.
    encoded = encode_tile({"question": "what is the idea of knowledge",
                           "answer": "knowledge is a virtue",
                           "domain": "ethics"})
    decoded = decode_output(encoded)
    assert decoded["question"] == "what is the idea of knowledge"
    assert decoded["answer"] == "knowledge is a virtue"
    assert decoded["domain"] == "ethics"


def test_decode_output_confidence_is_bounded():
    decoded = decode_output({"confidence": [0.5]})
    assert 0.0 <= decoded["confidence"] <= 1.0


def test_decode_output_handles_missing_fields():
    decoded = decode_output({})
    assert decoded["question"] == ""
    assert decoded["domain"] == "general"


def test_decode_output_accepts_list_domain_id():
    decoded = decode_output({"domain_id": [2, 5]})
    assert decoded["domain"] == "ethics"


# ---- room loader ----------------------------------------------------------


def test_load_rooms_from_dict(monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda req, timeout=None: FakeResponse({"rooms": [{"id": "r1"}]}))
    assert load_rooms("http://localhost:8847") == [{"id": "r1"}]


def test_load_rooms_from_list(monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda req, timeout=None: FakeResponse([{"id": "r1"}]))
    assert len(load_rooms()) == 1


def test_load_rooms_raises_runtime_error_on_connection_failure(monkeypatch):
    def boom(req, timeout=None):
        raise urllib.error.URLError("refused")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    with pytest.raises(RuntimeError, match="Failed to connect"):
        load_rooms("http://localhost:8847")


def test_load_rooms_raises_runtime_error_on_http_error(monkeypatch):
    def boom(req, timeout=None):
        raise urllib.error.HTTPError("http://x", 500, "Server Error", None, None)

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    with pytest.raises(RuntimeError, match="Failed to load rooms"):
        load_rooms()


# ---- expert config --------------------------------------------------------


def test_room_to_expert_config_weights():
    config = room_to_expert_config({
        "id": "r1",
        "tiles": [
            {"domain": "ethics", "confidence": 0.8},
            {"domain": "ethics", "confidence": 0.6},
            {"domain": "logic", "confidence": 1.0},
        ],
    })
    assert config["room_id"] == "r1"
    assert [w["domain"] for w in config["weights"]] == ["ethics", "logic"]
    assert config["weights"][0]["count"] == 2
    assert config["weights"][0]["avg_confidence"] == pytest.approx(0.7)


def test_room_to_expert_config_without_tiles():
    assert room_to_expert_config({"id": "r1"}) == {"room_id": "r1", "weights": []}


def test_room_to_expert_config_uses_category_fallback():
    config = room_to_expert_config({"id": "r1", "tiles": [{"category": "logic", "confidence": 0.5}]})
    assert config["weights"][0]["domain"] == "logic"


def test_room_to_expert_config_coerces_bad_confidence():
    config = room_to_expert_config({"id": "r1", "tiles": [{"domain": "logic", "confidence": "high"}]})
    assert config["weights"][0]["avg_confidence"] == pytest.approx(0.5)


# ---- dataset export -------------------------------------------------------


def test_export_tiles_as_hf_writes_jsonl(monkeypatch, tmp_path):
    rooms = [{"id": "r1", "tiles": [
        {"question": "q1", "answer": "a1", "domain": "ethics", "confidence": 0.9},
        {"question": "q2", "answer": "a2", "domain": "logic", "confidence": 0.5},
    ]}]
    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda req, timeout=None: FakeResponse({"rooms": rooms}))
    out_path = export_tiles_as_hf("http://localhost:8847", str(tmp_path))
    assert out_path.endswith("train.jsonl")
    lines = (tmp_path / "train.jsonl").read_text().strip().splitlines()
    assert len(lines) == 2
    record = json.loads(lines[0])
    assert record == {"input": "q1", "output": "a1", "domain": "ethics", "confidence": 0.9}


def test_export_tiles_as_hf_creates_output_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda req, timeout=None: FakeResponse([]))
    target = tmp_path / "nested" / "out"
    export_tiles_as_hf("http://localhost:8847", str(target))
    assert (target / "train.jsonl").exists()


def test_export_tiles_as_hf_raises_runtime_error(monkeypatch, tmp_path):
    def boom(req, timeout=None):
        raise urllib.error.URLError("refused")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    with pytest.raises(RuntimeError, match="Connection error"):
        export_tiles_as_hf("http://localhost:8847", str(tmp_path))
