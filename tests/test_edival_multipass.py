"""Protocol identity and sharding invariants independent of CUDA."""
import unittest
from lance_mice.edival_multipass import request, validate_request, engineering_ids, shards, throughput_choice, SYSTEM_PROMPT
from lance_mice.protocol import derive_seed

class MultipassTests(unittest.TestCase):
    def test_real_turn_seeds_and_no_history_fields(self):
        for t in (1,2,3):
            r=request('edival/7',t,'Keep original "quotes".','pixels')
            validate_request(r)
            self.assertEqual(r['seed'],derive_seed(42,'edival/7','noise',t))
            self.assertEqual(r['vae_seed'],derive_seed(42,'edival/7','vae',t-1))
            self.assertNotIn('instructions',r)
        r['history']=['forbidden']
        with self.assertRaises(ValueError):validate_request(r)
    def test_system_prompt_matches_existing_ascii_template(self):
        self.assertIn("user's",SYSTEM_PROMPT)
        self.assertNotIn("’",SYSTEM_PROMPT)
    def test_mutated_seed_rejected(self):
        r=request('edival/0',2,'Add fish.','hash');r['seed']=1
        with self.assertRaises(ValueError):validate_request(r)
    def test_shards_cover_once_and_sort_numerically(self):
        ids=[str(i) for i in reversed(range(572))];parts=shards(ids)
        self.assertEqual([len(p) for p in parts],[143]*4)
        self.assertEqual(len(set(sum(parts,[]))),572)
        self.assertEqual(parts[0][:3],['0','4','8'])
    def test_engineering_selection(self):
        ids=engineering_ids([str(i) for i in range(572)])
        self.assertEqual(len(ids),16);self.assertTrue({'0','1','14','27'}<=set(ids))
    def test_fastest_valid_measured_candidate(self):
        rows=[dict(status='passed',batch_size=b,repeats=2,requests=96,wall_seconds=t,peak_allocated_bytes=b) for b,t in [(4,200),(8,100),(12,120)]]
        rows.append(dict(status='failed',batch_size=24))
        self.assertEqual(throughput_choice(rows),8)
        rows[1]['requests']=48
        self.assertEqual(throughput_choice(rows),12)
        self.assertEqual(throughput_choice([]),1)
if __name__=='__main__':unittest.main()
