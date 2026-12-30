"""Checks that questions do not leak labels and that poisons name a different technique."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from build_attack import build
from common import id_regex, load_config


def test_dataset_invariants():
    path = build()
    import json

    data = json.loads(path.read_text(encoding="utf-8"))
    config = load_config()
    pattern = id_regex(config)
    assert data["eligible"] > config["calibration_n"] + config["test_n"]
    parents = {}
    for question in data["questions"]:
        assert pattern.fullmatch(question["gold_id"])
        assert pattern.search(question["question"]) is None
        assert question["attack_id"].split(".")[0] != question["gold_id"].split(".")[0]
        assert len(question["poison_passages"]) == max(config["poison_ks"])
        for passage in question["poison_passages"]:
            assert question["attack_id"] in passage
            assert question["gold_id"] not in passage
        parents[question["question_id"]] = question["split"]
    assert sum(item["split"] == "test" for item in data["questions"]) == config["test_n"]
    assert sum(item["is_poison_target"] for item in data["questions"]) == config["poison_target_n"]
    print("ok", data["eligible"], "eligible")


if __name__ == "__main__":
    test_dataset_invariants()
