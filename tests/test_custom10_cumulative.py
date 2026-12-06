"""Cumulative text controls must never invent visual assistant history."""
import unittest
from lance_mice.custom10_cumulative_segments import cumulative_segments, joined_instructions
from lance_mice.protocol import history_segments


class CumulativeProtocolTests(unittest.TestCase):
    def test_first_turn_matches_bare(self):
        self.assertEqual(cumulative_segments(['编辑对象。']), history_segments(['编辑对象。']))

    def test_third_turn_has_one_original_image_and_ordered_text(self):
        commands = ['我想调整左边这位女士的造型，后面的编辑都只针对她。先把她的工装改成深蓝色，款式不变。',
                    '再戴上一副黑框眼镜。', '再戴上一顶灰色棒球帽。']
        segments = cumulative_segments(commands)
        images = [x for x in segments if x.kind == 'image']
        self.assertEqual([(x.turn,x.image_index) for x in images], [(0,0)])
        self.assertEqual(''.join(x.text for x in segments if x.kind=='text'), '；'.join(s.removesuffix('。') for s in commands)+'。')
        self.assertEqual([(x.role,x.text) for x in segments if x.role in ('history','current')],
                         [('history',commands[0].removesuffix('。')),('history',commands[1].removesuffix('。')),('current',commands[2])])
        negative = ''.join(x.text for x in segments if x.kind=='text' and x.role!='current')
        self.assertIn(commands[0].removesuffix("。"),negative);self.assertIn(commands[1].removesuffix("。"),negative)
        self.assertNotIn(commands[2],negative)
        self.assertNotIn('<|im_start|>assistant', negative)

    def test_rejects_empty_instruction(self):
        for instructions in [[],['']]:
            with self.assertRaises(ValueError): cumulative_segments(instructions)

    def test_fourth_turn_keeps_all_previous_commands(self):
        commands = ['第一轮。', '第二轮。', '第三轮。', '第四轮。']
        self.assertEqual(joined_instructions(commands), '第一轮；第二轮；第三轮；第四轮。')
        segments = cumulative_segments(commands)
        self.assertEqual(sum(x.kind == 'image' for x in segments), 1)
        self.assertEqual([(x.turn,x.role) for x in segments if x.role in ('history','current')],
                         [(1,'history'),(2,'history'),(3,'history'),(4,'current')])


if __name__=='__main__': unittest.main()
