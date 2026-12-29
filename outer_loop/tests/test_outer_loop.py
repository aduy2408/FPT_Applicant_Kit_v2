import io, json, os, subprocess, sys, tempfile, unittest, urllib.request
from unittest import mock
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

class OuterLoopTests(unittest.TestCase):
    def test_mock_registers_and_checks_candidate(self):
        with tempfile.TemporaryDirectory() as td:
            exp = Path(td) / 'run'
            p = subprocess.run(['bash', str(ROOT/'outer_loop/run_outer_loop.sh'), '--experiment', str(exp), '--proposer', 'mock', '--candidates', '1', '--no-evaluate'], cwd=ROOT, text=True, capture_output=True, timeout=30)
            self.assertEqual(p.returncode, 0, p.stderr)
            manifest = json.loads((exp/'manifest.json').read_text())
            self.assertEqual(len(manifest['candidates']), 2)
            self.assertEqual(manifest['attempts'][0]['status'], 'registered')
            self.assertEqual(manifest['attempts'][0]['candidate'] in manifest['candidates'], True)
            self.assertTrue((exp/'candidates'/manifest['baseline']/'check.stdout.log').is_file())
            p = subprocess.run(['bash', str(ROOT/'outer_loop/run_outer_loop.sh'), '--experiment', str(exp), '--proposer', 'mock', '--candidates', '1', '--no-evaluate'], cwd=ROOT, text=True, capture_output=True, timeout=30)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(len(json.loads((exp/'manifest.json').read_text())['candidates']), 2)
            p = subprocess.run(['bash', str(ROOT/'outer_loop/run_outer_loop.sh'), '--experiment', str(exp), '--proposer', 'mock', '--candidates', '2', '--no-evaluate'], cwd=ROOT, text=True, capture_output=True, timeout=30)
            self.assertEqual(p.returncode, 0, p.stderr)
            manifest = json.loads((exp/'manifest.json').read_text())
            self.assertEqual(len(manifest['candidates']), 3)
            self.assertEqual(manifest['attempts'][1]['request']['prior_attempts'][0]['changes'], manifest['attempts'][0]['proposal']['changes'])

    def test_prior_attempt_summaries_keep_rejected_mutations(self):
        from outer_loop.optimize import prior_attempt_summaries
        attempts = [
            {'iteration': 1, 'status': 'duplicate', 'provider': 'cliproxyapi:gpt-6-luna',
             'proposal': {'track': 'math', 'mutation_type': 'increase_turn_tokens',
                          'changes': {'math': {'turn_tokens': 16384}}, 'hypothesis': 'Avoid truncation.'}},
            {'iteration': 2, 'status': 'evaluated', 'candidate': 'candidate-002',
             'proposal': {'track': 'code', 'mutation_type': 'prompt_edit',
                          'changes': {'code': {'system': 'verify output'}}, 'hypothesis': 'Reduce invalid output.'},
             'search_score': 42.5},
        ]
        summaries = prior_attempt_summaries(attempts)
        self.assertEqual([item['status'] for item in summaries], ['duplicate', 'evaluated'])
        self.assertEqual(summaries[0]['changes'], {'math': {'turn_tokens': 16384}})
        self.assertEqual(summaries[1]['search_score'], 42.5)

    def test_mock_controller_evaluates_baseline_and_candidate(self):
        import outer_loop.optimize as optimizer
        with tempfile.TemporaryDirectory() as td:
            exp=Path(td)/'run'; calls=[]
            def fake_evaluate(entry, experiment, candidate_id, seed, url, name, parallel, local_python):
                run_dir=experiment/'candidates'/candidate_id/'runs'/f'search-{seed}'
                run_dir.mkdir(parents=True)
                score=10 if candidate_id.startswith('baseline-') else 20
                (run_dir/'summary.json').write_text(json.dumps({'score':score}))
                row={'number':1,'track':'math','lang':'en','family':'fam','status':'pass' if score==20 else 'wrong','passed':int(score==20),'tokens':25,'seconds':1,'calls':0}
                (run_dir/'results.jsonl').write_text(json.dumps(row)+'\n')
                (run_dir/'status.txt').write_text('complete\n')
                calls.append(candidate_id)
                return 'complete',run_dir,{'exit_code':0,'seed':seed}
            args=['optimize.py','--experiment',str(exp),'--proposer','mock','--candidates','1']
            with mock.patch.object(sys,'argv',args), mock.patch.object(optimizer,'evaluate',fake_evaluate):
                optimizer.main()
            manifest=json.loads((exp/'manifest.json').read_text())
            self.assertEqual(len(calls),2)
            self.assertEqual(manifest['baseline_status'],'complete')
            self.assertEqual(manifest['attempts'][0]['status'],'evaluated')
            self.assertEqual(manifest['attempts'][0]['provider'],'mock/deterministic-v1')
            archive=json.loads((exp/'archives.json').read_text())
            self.assertEqual(archive['global_incumbent'],manifest['attempts'][0]['candidate'])
            self.assertEqual(archive['slice_winners']['track:math'],manifest['attempts'][0]['candidate'])

    def test_no_improvement_patience_stops_search(self):
        import outer_loop.optimize as optimizer
        with tempfile.TemporaryDirectory() as td:
            exp=Path(td)/'run'
            def fake_evaluate(entry, experiment, candidate_id, seed, url, name, parallel, local_python):
                run_dir=experiment/'candidates'/candidate_id/'runs'/f'search-{seed}'
                run_dir.mkdir(parents=True)
                (run_dir/'summary.json').write_text(json.dumps({'score':10}))
                (run_dir/'results.jsonl').write_text('')
                (run_dir/'status.txt').write_text('complete\n')
                return 'complete',run_dir,{'exit_code':0,'seed':seed,'observed_inference_tokens':0,'duration_seconds':0}
            args=['optimize.py','--experiment',str(exp),'--proposer','mock','--candidates','2','--patience','1']
            with mock.patch.object(sys,'argv',args), mock.patch.object(optimizer,'evaluate',fake_evaluate):
                optimizer.main()
            manifest=json.loads((exp/'manifest.json').read_text())
            self.assertEqual(manifest['stop_reason'],'no_improvement')
            self.assertEqual(manifest['no_improvement_count'],1)

    def test_token_budget_stops_before_runner_launch(self):
        import outer_loop.optimize as optimizer
        with tempfile.TemporaryDirectory() as td:
            exp=Path(td)/'run'
            args=['optimize.py','--experiment',str(exp),'--proposer','mock','--candidates','1','--max-tokens','1']
            with mock.patch.object(sys,'argv',args), mock.patch.object(optimizer,'evaluate',side_effect=AssertionError('runner must not start')):
                with self.assertRaises(SystemExit): optimizer.main()
            self.assertEqual(json.loads((exp/'manifest.json').read_text())['stop_reason'],'budget_inference_tokens')

    def test_codex_requires_explicit_opt_in(self):
        with tempfile.TemporaryDirectory() as td:
            env = dict(os.environ); env.pop('OUTER_LOOP_ALLOW_CODEX', None)
            p = subprocess.run([sys.executable, str(ROOT/'outer_loop/optimize.py'), '--experiment', str(Path(td)/'run'), '--proposer', 'codex', '--candidates', '0', '--no-evaluate'], cwd=ROOT, text=True, capture_output=True, env=env, timeout=20)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn('explicit opt-in', p.stderr)

    def test_codex_proposer_uses_openai_compatible_api(self):
        from outer_loop.optimize import CodexProposer
        payload = {'choices': [{'message': {'content': '{"track":"math"}'}}]}
        with mock.patch.dict(os.environ, {'OUTER_LOOP_CODEX_API_KEY': 'test-key', 'OUTER_LOOP_CODEX_BASE_URL': 'https://proxy.example/v1'}), \
             mock.patch('urllib.request.urlopen', return_value=io.BytesIO(json.dumps(payload).encode())) as urlopen:
            result = CodexProposer('codex-test').propose({'prompt': 'return json'})
        self.assertEqual(result, {'track': 'math'})
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, 'https://proxy.example/v1/chat/completions')
        self.assertEqual(request.get_header('Authorization'), 'Bearer test-key')
        body = json.loads(request.data)
        self.assertEqual(body['model'], 'codex-test')
        self.assertEqual(body['response_format'], {'type': 'json_object'})
        self.assertEqual(body['messages'][0]['content'], 'return json')

    def test_final_export_checks_and_reports_exact_evaluation(self):
        import types, outer_loop.finalize as finalizer
        with tempfile.TemporaryDirectory() as td:
            exp=Path(td)/'experiment'
            harness=json.loads((ROOT/'harness.json').read_text())
            (exp/'manifest.json').parent.mkdir(parents=True)
            (exp/'manifest.json').write_text(json.dumps({'seed':243,'candidates':['baseline'],'proposer':'mock'}))
            candidate=exp/'candidates'/'baseline'; candidate.mkdir(parents=True)
            (candidate/'harness.json').write_text(json.dumps(harness))
            (candidate/'lineage.json').write_text(json.dumps({'base_revision':'rev'}))
            run_dir=candidate/'runs'/'search-243'; run_dir.mkdir(parents=True)
            (run_dir/'status.txt').write_text('complete\n')
            (run_dir/'summary.json').write_text(json.dumps({'score':20}))
            (run_dir/'results.jsonl').write_text('')
            def fake_run(command, **kwargs):
                output=Path(command[command.index('--output')+1]); output.mkdir(parents=True)
                (output/'summary.json').write_text(json.dumps({'score':31.3,'tracks':{'code':0.5},'languages':{'en':0.5}}))
                return types.SimpleNamespace(returncode=0,stdout='ok',stderr='')
            args=['finalize.py',str(exp),'--seed','243']
            with mock.patch.object(sys,'argv',args), mock.patch.object(finalizer,'subprocess',types.SimpleNamespace(run=fake_run)):
                finalizer.main()
            self.assertEqual(json.loads((exp/'final/harness.json').read_text()),harness)
            self.assertIn('31.3',(exp/'final/REPORT.md').read_text())

    def test_retrieval_is_bounded_to_search_evidence(self):
        from outer_loop.optimize import retrieve
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'candidates'/'c1'/'runs'/'search-243'/'results.jsonl'
            path.parent.mkdir(parents=True)
            row={'number':2,'track':'code','lang':'en','family':'f','status':'wrong','passed':0,'tokens':12,'turns':1,'calls':1,
                 'prompt':'must not be forwarded','answer':'must not be forwarded','trace':[[{'turn':0,'tokens':12,'cut':False,'calls':[['python','print(1)']],'results':['1'],'text':'model output'}]]}
            path.write_text(json.dumps(row)+'\n')
            hidden=Path(td)/'candidates'/'c2'/'runs'/'test-243'/'results.jsonl'; hidden.parent.mkdir(parents=True); hidden.write_text(json.dumps(row)+'\n')
            evidence=retrieve(Path(td),'c1')
            self.assertEqual(len(evidence),1)
            self.assertEqual(evidence[0]['trace_excerpt'][0]['turn'],0)
            self.assertNotIn('prompt',evidence[0]); self.assertNotIn('answer',evidence[0])

    def test_proxy_splits_are_deterministic_and_family_disjoint(self):
        from outer_loop.proxy_dataset import build
        search, validation, test = (build(243, split) for split in ('search','validation','test'))
        self.assertEqual((len(search),len(validation),len(test)),(6,6,6))
        for left,right in ((search,validation),(search,test),(validation,test)):
            self.assertFalse({c['family'] for c in left}&{c['family'] for c in right})
        self.assertEqual(build(243,'search'),build(243,'search'))
        self.assertEqual({c['lang'] for c in search},{'en','vi'})

    def test_compare_reports_paired_disagreements(self):
        with tempfile.TemporaryDirectory() as td:
            base, candidate = Path(td)/'base.jsonl', Path(td)/'candidate.jsonl'
            base.write_text(json.dumps({'number':1,'track':'math','lang':'en','family':'f','passed':0,'status':'wrong','tokens':4,'seconds':2})+'\n')
            candidate.write_text(json.dumps({'number':1,'track':'math','lang':'en','family':'f','passed':1,'status':'pass','tokens':5,'seconds':3})+'\n')
            p=subprocess.run([sys.executable,str(ROOT/'outer_loop/compare.py'),str(base),str(candidate)],capture_output=True,text=True,check=True)
            result=json.loads(p.stdout)['groups']['math/en']
            self.assertEqual((result['wins'],result['losses'],result['token_delta']),(1,0,1))

if __name__ == '__main__': unittest.main()
