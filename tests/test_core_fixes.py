"""Focused CPU checks for the three dpccv2 model fixes.

These tests replace only the CUDA point-ops kernels with small CPU references;
full end-to-end CUDA training still needs to be checked on the target machine.
"""
import sys
import ctypes
import glob
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'models/pointops/src'))
for path in glob.glob(str(ROOT / 'models/Chamfer3D/build/lib.*')):
    sys.path.insert(0, path)
sys.path.insert(0, str(ROOT / 'models/pointops'))
libstdcpp = Path(sys.executable).resolve().parent.parent / 'lib/libstdc++.so.6'
if libstdcpp.exists():
    ctypes.CDLL(str(libstdcpp), mode=ctypes.RTLD_GLOBAL)

import torch
from torch_cluster import knn_graph
from models.layer import DownsampleLayer, EdgeConv
from models.autoencoder import AutoEncoder
from args.semantickitti_args import parse_semantickitti_args
from args.shapenet_args import parse_shapenet_args
from pugcn_lib.feature_extractor import InceptionDenseGCN, InceptionFeatureExtractor
import test as evaluation


def cpu_knn(k, reference, queries):
    return torch.cdist(queries, reference).topk(k, largest=False).indices.int()


def cpu_fps(xyz, m):
    batches = []
    for points in xyz:
        chosen = []
        distances = torch.full((len(points),), float('inf'), device=points.device)
        index = torch.tensor(0, device=points.device)
        for _ in range(m):
            chosen.append(index)
            distances = torch.minimum(distances, ((points - points[index]) ** 2).sum(1))
            index = distances.argmax()
        batches.append(torch.stack(chosen))
    return torch.stack(batches).int()


def cpu_chamfer(x, y):
    distances = torch.cdist(x, y).square()
    d1, i1 = distances.min(dim=-1)
    d2, i2 = distances.min(dim=-2)
    return d1, d2, i1, i2


class CoreFixTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_sampling_indices_alignment_density_and_gradients(self):
        args = SimpleNamespace(k=4, downsample_rate=[0.5], dim=8,
                               hidden_dim=16, ngroups=1, channels=8, in_fdim=3)
        layer = DownsampleLayer(args, 0).train()
        xyz = torch.randn(2, 3, 32)
        feats = torch.randn(2, 8, 32)
        recorded = {}
        original_combine = layer.combine_sampling

        def capture(*args, **kwargs):
            result = original_combine(*args, **kwargs)
            recorded['indices'], recorded['graph_positions'] = result
            return result

        with patch('models.layer.pointops.knnquery_heap', cpu_knn), \
             patch('models.layer.pointops.furthestsampling', cpu_fps), \
             patch.object(layer, 'combine_sampling', side_effect=capture):
            sampled, features, counts, distances = layer(xyz, feats)
            indices = recorded['indices']
            self.assertTrue(torch.equal(sampled, xyz.gather(2, indices[:, None].expand(-1, 3, -1))))
            for row in indices:
                self.assertEqual(row.unique().numel(), row.numel())
            self.assertTrue((recorded['graph_positions'] >= 0).any())
            self.assertTrue(torch.isfinite(distances).all())
            self.assertTrue(torch.equal(counts.sum(dim=1), torch.full((2,), 32.0)))
            (features.square().mean() + distances.mean()).backward()

        for name, param in layer.gcn_pool.named_parameters():
            if name == 'pooling_layer.select.weight':
                # PyG normalizes this one-element selector weight, making its
                # magnitude redundant. The score GNN itself must receive gradient.
                continue
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)
            self.assertGreater(param.grad.abs().sum().item(), 0, name)
        self.assertGreater(layer.graph_feature_projection.weight.grad.abs().sum().item(), 0)

    def test_duplicate_branch_fallback_preserves_unique_count(self):
        args = SimpleNamespace(k=2, downsample_rate=[0.5], dim=8,
                               hidden_dim=8, ngroups=1, channels=8, in_fdim=3)
        layer = DownsampleLayer(args, 0)
        fps = torch.tensor([[0, 1, 2, 3]])
        gat = torch.tensor([[0, 1, 2, 3]])
        counts = torch.tensor([[4., 3., 2., 1.]])
        distances = torch.ones_like(counts)
        indices, positions = layer.combine_sampling(fps, gat, counts, counts, distances, distances)
        self.assertEqual(indices.unique().numel(), 4)
        self.assertEqual((positions >= 0).sum().item(), 1)
        self.assertEqual(indices[0, positions[0] >= 0].item(), gat[0, positions[0, positions[0] >= 0]].item())

    def test_sgfn_batch_isolation_and_point_channel_layout(self):
        layer = InceptionDenseGCN(n_blocks=1, in_channels=8, k=2,
                                  dilations=[1], use_bottleneck=True,
                                  use_pooling=True).eval()
        x1 = torch.randn(9, 8)
        x2 = torch.randn(7, 8) + 3
        x = torch.cat([x1, x2])
        batch = torch.tensor([0] * len(x1) + [1] * len(x2))
        edges = knn_graph(x, k=2, batch=batch)
        seen = []
        hook = layer.bottleneck.register_forward_pre_hook(
            lambda module, inputs: seen.append(inputs[0].clone()))
        with torch.no_grad():
            together = layer(x, edge_index=edges, batch=batch)
            self.assertTrue(torch.equal(seen[0][0], x1.T))
            self.assertTrue(torch.equal(seen[1][0], x2.T))
            hook.remove()
            first = layer(x1, edge_index=knn_graph(x1, k=2))
            second = layer(x2, edge_index=knn_graph(x2, k=2))
            self.assertTrue(torch.allclose(together, torch.cat([first, second]), atol=1e-6, rtol=1e-5))

    def test_small_decoder_graph_does_not_cross_batches(self):
        extractor = InceptionFeatureExtractor(channels=32, k=12, dilations=[1, 2, 4],
                                              n_idgcn_blocks=1, n_dgcn_blocks=1).eval()
        with patch('pugcn_lib.feature_extractor.device', torch.device('cpu')), torch.no_grad():
            features, edges = extractor(torch.randn(2, 3, 8), return_index=True)
        self.assertEqual(tuple(features.shape), (16, 32))
        self.assertEqual(edges.shape[1], 16 * 7)
        self.assertTrue(torch.equal(edges[0] // 8, edges[1] // 8))

    def test_edgeconv_small_input_does_not_change_later_k(self):
        layer = EdgeConv(SimpleNamespace(k=12, hidden_dim=8), 3, 4).eval()
        with patch('models.layer.pointops.knnquery_heap', cpu_knn), torch.no_grad():
            layer(torch.randn(1, 3, 4))
            self.assertEqual(layer.k, 12)
            layer(torch.randn(1, 3, 20))
            self.assertEqual(layer.k, 12)

    def test_default_test_configuration_matches_shapenet(self):
        args = evaluation.build_test_args(evaluation.parse_test_args(['--model_path', 'checkpoint.pth']))
        self.assertEqual(args.dataset, 'shapenet')
        self.assertEqual(args.downsample_rate, [0.5, 0.25])
        self.assertEqual(args.latent_xyzs_conv_mode, 'mlp')
        self.assertEqual(args.sub_point_conv_mode, 'mlp')
        self.assertEqual(args.n_dgcn_blocks, 2)
        self.assertEqual(args.batch_size, 1)

    def test_full_model_training_loss_reaches_both_graph_branches(self):
        with patch.object(sys, 'argv', ['test']):
            args = parse_semantickitti_args()
        args.k = 2
        args.n_idgcn_blocks = args.n_dgcn_blocks = 1
        args.dim = args.hidden_dim = args.channels = 32
        args.downsample_rate = [0.5, 0.5]
        args.dilations = [1, 2, 4]
        args.r = 4
        args.max_upsample_num = [4, 4]
        args.batch_size = 2
        with patch.object(torch.Tensor, 'cuda', lambda self, *a, **kw: self), \
             patch('models.layer.device', torch.device('cpu')), \
             patch('pugcn_lib.feature_extractor.device', torch.device('cpu')), \
             patch('models.layer.pointops.knnquery_heap', cpu_knn), \
             patch('models.layer.pointops.furthestsampling', cpu_fps), \
             patch('models.loss.chamfer_dist', cpu_chamfer):
            model = AutoEncoder(args).train()
            output, loss, _, bpp = model(torch.randn(2, 3, 128))
            self.assertEqual(output.shape, (2, 3, 128))
            self.assertTrue(torch.isfinite(loss) and torch.isfinite(bpp))
            loss.backward()
        for stage in model.encoder.encoder_layers:
            self.assertGreater(stage.gcn_pool.gcn_conv1.lin_src.weight.grad.abs().sum().item(), 0)
            self.assertGreater(stage.gcn_pool.pooling_layer.gnn.lin_rel.weight.grad.abs().sum().item(), 0)

    def test_shapenet_training_configuration_and_step(self):
        with patch.object(sys, 'argv', ['train.py', '--dataset', 'shapenet',
                                       '--epochs', '20', '--bpp_lambda', '1e-2']):
            args = parse_shapenet_args('shapenet')
        self.assertEqual(args.epochs, 20)
        self.assertEqual(args.bpp_lambda, 1e-2)
        self.assertTrue(all(args.r == n for n in args.max_upsample_num[:args.layer_num]))
        # Reduce only neighborhood size and test point count for a CPU smoke run.
        args.k = 2
        with patch.object(torch.Tensor, 'cuda', lambda self, *a, **kw: self), \
             patch('models.layer.device', torch.device('cpu')), \
             patch('pugcn_lib.feature_extractor.device', torch.device('cpu')), \
             patch('models.layer.pointops.knnquery_heap', cpu_knn), \
             patch('models.layer.pointops.furthestsampling', cpu_fps), \
             patch('models.loss.chamfer_dist', cpu_chamfer):
            model = AutoEncoder(args).train()
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
            _, loss, _, bpp = model(torch.randn(2, 3, 128))
            self.assertTrue(torch.isfinite(loss) and torch.isfinite(bpp))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


if __name__ == '__main__':
    unittest.main()
