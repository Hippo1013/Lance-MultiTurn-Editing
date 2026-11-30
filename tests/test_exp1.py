"""CPU checks for the exp1 selector contract, key mapping and work sharding."""
import json
import unittest

from lance_mice.exp1 import selector as focus
from lance_mice.exp1.data import DEFAULT_GROUPS, GROUPS
from lance_mice.exp1.mapping import select_keys


def answer(**overrides):
    value = {"history": {"needed": False, "kinds": [], "reason": "r"}, "instructions": [],
             "edit_scope": "local", "regions": [{"image_id": "I0", "box": [10, 20, 300, 400], "reason": "r"}]}
    value.update(overrides)
    return value


def codes(value, turn):
    return {code for code, _ in focus.validate(value, turn)[0]}


class SelectorContract(unittest.TestCase):
    def test_frozen_prompt_and_first_turn_seed(self):
        self.assertEqual(focus.PROMPT_SHA256, "4af1283d8158248ec34b66be86eb912f076db82b5ec06e717e44af96a3217808")
        # Seed of the 11-30 SiliconFlow retest request for mse/mse-053 turn 1.
        self.assertEqual(focus.attempt_seed("mse/mse-053", 1, 1), 3340471733952782166)
        self.assertNotEqual(focus.attempt_seed("mse/mse-053", 2, 1), focus.attempt_seed("mse/mse-053", 1, 1))

    def test_labels(self):
        one = focus.user_content(["u0"], ["edit"])
        self.assertEqual([p.get("text") for p in one if p["type"] == "text"], ["I0 [原图，即最新图片]", "T1 [当前指令]:\nedit"])
        three = focus.user_content(["u0", "u1", "u2"], ["a", "b", "c"])
        self.assertEqual([p.get("text") for p in three if p["type"] == "text"],
                         ["I0 [原图]", "T1 [历史指令]:\na", "I1", "T2 [历史指令]:\nb", "I2 [最新图片]", "T3 [当前指令]:\nc"])
        self.assertEqual([p["image_url"]["url"] for p in three if p["type"] == "image_url"], ["u0", "u1", "u2"])

    def test_validation_rules(self):
        self.assertEqual(codes(answer(), 1), set())
        self.assertIn("history.needed.first_turn",
                      codes(answer(history={"needed": True, "kinds": ["coreference"], "reason": ""}), 1))
        latest = [{"image_id": "I2", "box": [0, 0, 10, 10], "reason": ""}]
        ok = answer(history={"needed": True, "kinds": ["coreference"], "reason": ""}, instructions=["T1"], regions=latest)
        self.assertEqual(codes(ok, 3), set())
        self.assertIn("instructions.value", codes(dict(ok, instructions=["T3"]), 3))
        self.assertIn("instructions.without_history", codes(answer(instructions=["T1"], regions=latest), 3))
        self.assertIn("regions.history_without_kind",
                      codes(answer(regions=latest + [{"image_id": "I0", "box": [0, 0, 5, 5], "reason": ""}]), 3))
        self.assertIn("regions.local_missing_latest", codes(answer(), 3))
        self.assertIn("regions.global_latest", codes(answer(edit_scope="global", regions=latest), 3))
        self.assertEqual(codes(answer(edit_scope="global", regions=[]), 3), set())
        self.assertIn("regions.box.coords", codes(answer(regions=[{"image_id": "I0", "box": [5, 5, 5, 9], "reason": ""}]), 1))
        self.assertIn("history.kinds.consistency",
                      codes(answer(history={"needed": True, "kinds": [], "reason": ""}), 2))

    def test_format_repair_only_appends_closers(self):
        text = json.dumps(answer(), ensure_ascii=False)
        selection, errors, _, repair = focus.inspect_answer(text[:-2], 1)
        self.assertIsNotNone(selection)
        self.assertEqual(repair["appended_suffix"], "]}")
        selection, errors, _, _ = focus.inspect_answer("```json\n" + text + "\n```", 1)
        self.assertIsNone(selection)
        self.assertEqual(errors[0][0], "json.object")

    def test_identity_ignores_nothing(self):
        a = focus.digest(focus.request_identity("s", ["x"], ["h"]))
        self.assertNotEqual(a, focus.digest(focus.request_identity("s", ["x"], ["h2"])))
        self.assertNotEqual(a, focus.digest(focus.request_identity("t", ["x"], ["h"])))


def trace():
    geometry = {"source_crop_box": [0, 0, 100, 100], "resized_size": [64, 64],
                "post_resize_crop_box": [0, 0, 64, 64], "encoded_size": [64, 64]}
    return [
        {"kind": "vit", "image_index": 0, "tokens": [10, 28], "spatial_tokens": [11, 27], "grid_hw": [4, 4],
         "marker_key_positions": [10, 27], "cache_identity_verified": True, "source_size": [100, 100], "geometry": geometry},
        {"kind": "vae", "image_index": 0, "tokens": [28, 46], "spatial_tokens": [30, 46], "grid_hw": [4, 4],
         "marker_key_positions": [28, 29], "cache_identity_verified": True, "source_size": [100, 100], "geometry": geometry},
        {"kind": "text", "role": "history", "turn": 1, "tokens": [46, 50], "token_ids": [1, 2, 3, 4],
         "offsets": [[0, 1], [1, 2], [2, 3], [3, 4]], "text": "abcd"},
        {"kind": "text", "role": "current", "turn": 2, "tokens": [70, 73], "token_ids": [1, 2, 3],
         "offsets": [[0, 1], [1, 2], [2, 3]], "text": "xyz"},
    ]


class Mapping(unittest.TestCase):
    selection = {"instructions": ["T1"], "regions": [{"image_id": "I0", "box": [0, 0, 500, 500], "reason": ""},
                                                     {"image_id": "I0", "box": [0, 0, 250, 250], "reason": ""}]}

    def test_arms(self):
        vit, _ = select_keys(trace(), self.selection, "vit")
        vae, _ = select_keys(trace(), self.selection, "vae")
        both, mapping = select_keys(trace(), self.selection, "both")
        text = [46, 47, 48, 49]
        self.assertEqual(vit, sorted([11, 12, 15, 16] + text))
        self.assertEqual(vae, sorted([30, 31, 34, 35] + text))
        self.assertEqual(both, sorted(set(vit) | set(vae)))
        self.assertEqual(mapping["objects"], {"T1": 4, "I0_vit": 4, "I0_vae": 4})

    def test_current_instruction_is_never_a_key(self):
        with self.assertRaises(ValueError):
            select_keys(trace(), {"instructions": ["T2"], "regions": []}, "vit")
        self.assertEqual(select_keys(trace(), {"instructions": [], "regions": []}, "both")[0], [])


class Groups(unittest.TestCase):
    def test_groups(self):
        self.assertEqual(len(GROUPS), 10)
        self.assertEqual(GROUPS["L-both-a1.5"], {"alpha": 1.5, "tokens": "both"})
        self.assertEqual(len(DEFAULT_GROUPS), 7)
        self.assertNotIn("L-vae-a2", DEFAULT_GROUPS)

    def test_shard_is_deterministic_and_balanced(self):
        from lance_mice.exp1.runner import shard

        units = [{"group": g, "session_id": f"s{i}", "turns": 2 + i % 4} for i in range(40) for g in DEFAULT_GROUPS]
        first, loads = shard(units, 6)
        second, _ = shard(list(reversed(units)), 6)
        self.assertEqual(first, second)
        self.assertLessEqual(max(loads) - min(loads), 5)
        self.assertEqual(sum(len(x) for x in first), len(units))


if __name__ == "__main__":
    unittest.main()
