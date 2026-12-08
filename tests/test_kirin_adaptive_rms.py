import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from export_kirin_music_lm_prefill import PrefillGraph
from rewrite_kirin_prefill_rms import rewrite


class AdaptiveRmsTests(unittest.TestCase):
    def test_matches_reference_for_small_large_and_zero_inputs(self):
        for axis, width in [(1, 1024), (3, 128)]:
            with self.subTest(axis=axis), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                weights = io.BytesIO()
                graph = PrefillGraph(weights, 512, stable_rms=True)
                gamma = np.linspace(.5, 1.5, width, dtype=np.float32)
                output = graph.rms('inputs', gamma, 1e-6, axis, 'test_norm')
                shape = [1, width, 1, 9] if axis == 1 else [1, 2, 9, width]
                model = helper.make_model(helper.make_graph(graph.nodes, 'rms',
                    [helper.make_tensor_value_info('inputs', TensorProto.FLOAT, shape)],
                    [helper.make_tensor_value_info(output, TensorProto.FLOAT, shape)], graph.params),
                    opset_imports=[helper.make_opsetid('', 13)], ir_version=8)
                self.assertEqual(rewrite(model), 1)
                (root/'weights.f32').write_bytes(weights.getvalue())
                path = root/'adaptive.onnx'
                path.write_bytes(model.SerializeToString())
                onnx.checker.check_model(str(path))
                session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
                rng = np.random.default_rng(42)
                gamma_shape = [1]*4
                gamma_shape[axis] = width
                for scale in [0., 1e-4, 1., 100.]:
                    x = (rng.normal(size=shape)*scale).astype(np.float32)
                    y = session.run(None, {'inputs': x})[0]
                    reference = x/np.sqrt(np.mean(x*x, axis=axis, keepdims=True)+1e-6)*gamma.reshape(gamma_shape)
                    np.testing.assert_allclose(y, reference, rtol=3e-6, atol=3e-6)

    def test_rejects_a_graph_without_the_expected_source_region(self):
        model = helper.make_model(helper.make_graph([], 'empty', [], []))
        with self.assertRaisesRegex(ValueError, 'No supported'):
            rewrite(model)


if __name__ == '__main__':
    unittest.main()
