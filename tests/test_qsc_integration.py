"""The opt-in runner must not leak pinned src imports into existing pipelines."""
from copy import deepcopy
import importlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.qsc import profile_config, run_experiment, verify_result
from src.qsc import contract


class QSCIntegrationTests(unittest.TestCase):
    def test_runtime_is_pinned_to_validated_source(self):
        manifest = contract.verify_runtime()
        self.assertEqual(manifest['origin_native_source_sha256'], contract.NATIVE_SHA256)
        self.assertIn('src/incremental/rejection_memory.py', manifest['files'])

    def test_only_compression_differs_from_each_domain_baseline(self):
        for dataset in contract.DATASETS:
            qsc = profile_config(dataset)
            baseline = profile_config(dataset, 'baseline')
            self.assertTrue(qsc.pop('compress_rejection_reviews'))
            self.assertFalse(baseline.pop('compress_rejection_reviews'))
            self.assertEqual(qsc, baseline)
            self.assertEqual(qsc['q_single_subject_multi_object'], dataset == 'workforce')
            self.assertEqual(qsc['review_top_k'], 10)
        changed = profile_config('workforce')
        changed['candidate']['partition_seed_mode'] = 'all'
        self.assertEqual(profile_config('workforce')['candidate']['partition_seed_mode'], 'disabled')

    def test_importing_api_leaves_current_engine_in_place(self):
        engine = importlib.import_module('src.incremental.pipeline')
        before = Path(engine.__file__).resolve()
        contract.verify_runtime()
        self.assertEqual(Path(importlib.import_module('src.incremental.pipeline').__file__).resolve(), before)
        self.assertFalse(before.is_relative_to(contract.BUNDLE.resolve()))

    def test_tampered_runtime_and_config_refused_before_launch(self):
        original_sha = contract.sha_file
        for suffix in ['rejection_memory.py', 'qsc_profiles_v1.json']:
            def altered(path):
                return '0'*64 if str(path).endswith(suffix) else original_sha(path)
            with patch.object(contract, 'sha_file', side_effect=altered):
                with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                    contract.verify_runtime()

    def test_runtime_file_injection_is_refused(self):
        original = contract.read_json
        def incomplete(path):
            result = original(path)
            if path.name == 'manifest.json':
                result = deepcopy(result)
                result['files'].pop('qsc_observation.py')
                import hashlib
                result['bundle_sha256'] = hashlib.sha256(json.dumps(result['files'], sort_keys=True).encode()).hexdigest()
            return result
        with patch.object(contract, 'read_json', side_effect=incomplete):
            with self.assertRaisesRegex(ValueError, 'file set'):
                contract.verify_runtime()

    def test_invalid_specs_and_existing_output_never_launch(self):
        with tempfile.TemporaryDirectory() as td, patch('src.qsc.api.subprocess.run') as launch:
            output = Path(td)/'result'
            cases = [dict(dataset='unknown', seed=1), dict(dataset='workforce', seed=True),
                     dict(dataset='workforce', seed=-1), dict(dataset='workforce', seed=1, strategy='unknown'),
                     dict(dataset='workforce', seed=1, profile='unknown')]
            for case in cases:
                with self.assertRaises(ValueError):run_experiment(output=output, **case)
            output.mkdir()
            sentinel = output/'existing.txt'
            sentinel.write_text('keep')
            with self.assertRaises(FileExistsError):
                run_experiment(dataset='workforce', seed=1, output=output)
            self.assertEqual(sentinel.read_text(), 'keep')
            launch.assert_not_called()

    def test_child_environment_cannot_override_seed_or_import_path(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as td, \
             patch.dict('os.environ', {'PYTHONHASHSEED':'random', 'PYTHONPATH':'/tmp/injected',
                                      'PYTHONHOME':'/tmp/foreign-python', 'PYTHONINSPECT':'1'}), \
             patch('src.qsc.api.subprocess.run', return_value=SimpleNamespace(returncode=0)) as launch, \
             patch('src.qsc.api.verify_result', return_value={'status':'passed'}), \
             patch('src.qsc.api.read_json', return_value={'status':'completed'}):
            run_experiment(dataset='university', seed=1, output=Path(td)/'result')
            args, kwargs = launch.call_args
            self.assertIn('-P', args[0])
            self.assertIn('-s', args[0])
            self.assertNotIn('-I', args[0])  # -I would ignore PYTHONHASHSEED=0.
            self.assertEqual(kwargs['env']['PYTHONHASHSEED'], '0')
            self.assertFalse({'PYTHONPATH','PYTHONHOME','PYTHONINSPECT'} & kwargs['env'].keys())

    def test_path_escape_in_artifact_receipt_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            for name in ['../outside', '/tmp/outside', '.', '']:
                with self.assertRaises(ValueError):contract.checked_relative(Path(td), name)


if __name__ == '__main__':unittest.main()
