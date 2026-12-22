from typing import Tuple, Union
import torch
import torch.nn.functional as F
import numpy as np
from pugcn_lib.torch_geometric_nn import GraphConv, get_dilated_k_fast
from .feature_extractor import (
    InceptionFeatureExtractor,
    InceptionPointTransformerExtractor,
)
from einops import rearrange, repeat
from pugcn_lib.icosahedron2sphere import icosahedron2sphere
from pugcn_lib.pointops.functions import pointops
from .upsample import GeneralUpsampler, PointShuffle
from torch_geometric.nn import knn_graph, MLP

# from gcn_lib.sparse.torch_vertex import DynConv, GraphConv, EdgConv
# from gcn_lib.sparse.torch_edge import DilatedKnnGraph, Dilated

from typing import List


class SubPointConv(torch.nn.Module):
    def __init__(self, args, in_fdim, out_fdim, group_num):
        super(SubPointConv, self).__init__()

        assert args.sub_point_conv_mode in ['mlp', 'edge_conv']
        self.mode = args.sub_point_conv_mode
        self.hidden_dim = args.hidden_dim
        self.group_num = group_num
        self.group_in_fdim = in_fdim // group_num
        self.group_out_fdim = out_fdim // group_num

        # mlp
        if self.mode == 'mlp':
            self.mlp = torch.nn.Sequential(
                torch.nn.Conv2d(self.group_in_fdim, self.hidden_dim, 1),
                torch.nn.ReLU(inplace=True),
                torch.nn.Conv2d(self.hidden_dim, self.group_out_fdim, 1)
            )
        else:
            # edge_conv
            self.edge_conv = EdgeConv(args, in_fdim, out_fdim)


    def forward(self, feats):
        if self.mode == 'mlp':
            # per-group conv: (b, cin, n, g)
            feats = rearrange(feats, 'b (c g) n -> b c n g', g=self.group_num).contiguous()
            # (b, cout, n, g)
            expanded_feats = self.mlp(feats)
        else:
            # (b, cout*g, n)
            expanded_feats = self.edge_conv(feats)
            # shuffle: (b, cout, n, g)
            expanded_feats = rearrange(expanded_feats, 'b (c g) n -> b c n g', g=self.group_num).contiguous()

        return expanded_feats

class EdgeConv(torch.nn.Module):
    def __init__(self, args, in_fdim, out_fdim):
        super(EdgeConv, self).__init__()

        self.k = args.k

        self.conv = torch.nn.Sequential(
            torch.nn.Conv2d(2*in_fdim, args.hidden_dim, 1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(args.hidden_dim, out_fdim, 1)
        )
        
    def index_points(xyzs, idx):
    
        batch_size = idx.shape[0]
        sample_num = idx.shape[1]
        fdim = xyzs.shape[1]

        reshape = False
        if len(idx.shape) == 3:
            reshape = True
            idx = idx.reshape(batch_size, -1)

        # (b, c, (s k))
        res = torch.gather(xyzs, 2, idx[:, None].repeat(1, fdim, 1))

        if reshape:
            res = rearrange(res, 'b c (s k) -> b c s k', s=sample_num)

        return res
    
    def knn(self, feats):
        inner = -2 * torch.matmul(feats.transpose(2, 1), feats)
        xx = torch.sum(feats ** 2, dim=1, keepdim=True)
        pairwise_distance = -xx - inner - xx.transpose(2, 1)
        # (b, n, k)
        knn_idx = pairwise_distance.topk(k=self.k, dim=-1)[1]

        return knn_idx

    def get_graph_features(self, feats):
        dim = feats.shape[1]
        if dim == 3:
            # (b, n, 3)
            feats_trans = feats.permute(0, 2, 1).contiguous()
            # (b, n, k)
            knn_idx = pointops.knnquery_heap(self.k, feats_trans, feats_trans).long()
        else:
            # it needs a huge memory cost
            knn_idx = self.knn(feats)
        torch.cuda.empty_cache()
        # (b, c, n, k)
        knn_feats = self.index_points(feats, knn_idx)
        repeated_feats = repeat(feats, 'b c n -> b c n k', k=self.k)
        # (b, 2c, n, k)
        graph_feats = torch.cat((knn_feats-repeated_feats, repeated_feats), dim=1)

        return graph_feats

    def forward(self, feats):
        # input: (b, c, n)
        if feats.shape[2] < self.k:
            self.k = feats.shape[2]

        graph_feats = self.get_graph_features(feats)
        # (b, cout*g, n, k)
        expanded_feats = self.conv(graph_feats)
        # (b, cout*g, n)
        expanded_feats = torch.max(expanded_feats, dim=-1)[0]

        return expanded_feats    
# --------------------------------------------------
# ---------------- PUGCN  --------------------------
# --------------------------------------------------


class PUGCN(torch.nn.Module):
    def __init__(
        self,
        args,
        layer_idx,
        upsample_rate = None,
        use_radius_graph: bool = False,
        use_refiner: Union[bool, torch.nn.Module] = False,
        upsampler: str = "nodeshuffle",
        conv="edge",
    ):
        """

        PUGCN module that uses InceptionDenseGCN as backbone

        Parameters:
        ----------
        channels: int
            number of channels. Used in InceptionFeatureExtractor, NodeShuffle and the reconstructor

        k: int
            number of neighbours for constructing the knn graph

        dilations: Tuple[int]
            dilations that the DenseGCNs from each InceptionDenseGCN block will have.

        r: int
            upsampling ratio

        n_idgcn_blocks: int
            number of Inception DenseGCN blocks in the feature extractor

        n_dgcn_blocks: int
            number of  DenseGCN blocks in each InceptionDenseGCN block in the feature extractor

        use_radius_graph: bool = False,
            True - will use radius_graph instead of knn graph to compute edge_index.
                k will become max_num_neighbours and dilations will become the radius.

        use_refiner: bool | torch.nn.Module
          True - Add a RefinerTransfromer
          False - No refiner used
          torch.nn.Module - add your own refiner

        upsampler: str, default = "nodeshuffle"
            The upsampler to use. One of ["nodeshuffle", "duplicate"]

        **idgcn_kwargs: args
            Key arguments for `InceptionDenseGCN`:
            use_bottleneck: bool, default = False
            use_pooling: bool, default = False
            use_residual: bool, default = False
            conv: str, default = "edge"
            pool_type: str, default "max"
            dynamic: bool, default = False.
        """

        super(PUGCN, self).__init__()

        # Config
        self.r = args.r
        self.k = args.k
        # Layers
        self.feature_extractor = InceptionFeatureExtractor(
            channels=args.channels,
            k=args.k,
            dilations=args.dilations,
            n_idgcn_blocks=args.n_idgcn_blocks,
            n_dgcn_blocks=args.n_dgcn_blocks,
            use_radius_graph=use_radius_graph,
        )
        self.upsampler = GeneralUpsampler(
            in_channels=args.channels,
            out_channels=args.channels,
            k=args.k,
            r=args.r,
            upsampler=upsampler,
            conv=conv,        
        )

        self.reconstructor = torch.nn.Sequential(
            torch.nn.Linear(args.channels, args.channels),
            torch.nn.LeakyReLU(),
            torch.nn.Linear(args.channels, 3),
        )
        if upsample_rate == None:
            self.upsample_rate = args.max_upsample_num[layer_idx]
        else:
            self.upsample_rate = upsample_rate   
        # each point has fixed 43 candidate directions, size (43, 3)
        hypothesis, _ = icosahedron2sphere(1)
        hypothesis = np.append(np.zeros((1,3)), hypothesis, axis=0)
        self.hypothesis = torch.from_numpy(hypothesis).float().cuda()
        # weights
        self.weight_nn = SubPointConv(args, args.dim, 43*self.upsample_rate, self.upsample_rate)
        # scales
        self.scale_nn = SubPointConv(args, args.dim, 1*self.upsample_rate, self.upsample_rate)
        
        # Init refiner
        if isinstance(use_refiner, torch.nn.Module):
            self.refiner = use_refiner
        elif use_refiner is True:
            self.refiner = Refiner(
                in_channels=args.channels,
                out_channels=3,
                k=args.r * args.k,
                dilations=[1],
                conv="point_transformer",
            )
        else:
            self.refiner = None

    def forward(self, x, feats, batch=None):
        """
        Parameters:
        ----------
        x: Tensor
            Node feature matrix of all point clouds concatenated [N, C]

        batch: Optional[LongTensor]
            batch tensor [N, ] as described in PyG docs.
            For example if we have 2 graphs with 2 nodes each we will have [0, 0, 1, 1]

        """
        # edge_index haas k nodes, not k * max(dilations)
        pos = x
        # batch_size, c, points_num = x.shape
        # # (b, 43, n, u)
        # weights = self.weight_nn(feats)
        # # (b, 43, 1, n, u)
        # weights = weights.unsqueeze(2)
        # weights = F.softmax(weights, dim=1)
        # # (b, 43, 3, n, u)
        # hypothesis = repeat(self.hypothesis, 'h c -> b h c n u', b=batch_size, n=points_num, u=self.upsample_rate)
        # weighted_hypothesis = weights * hypothesis
        # # (b, 3, n, u)
        # directions = torch.sum(weighted_hypothesis, dim=1)
        # # normalize
        # directions = F.normalize(directions, p=2, dim=1)
        # # (b, 1, n, u)
        # scales = self.scale_nn(feats)
        # # (b, 3, n, u)
        # deltas = directions * scales       
        x, edge_index = self.feature_extractor(
            x, pos=pos, batch=batch, return_index=True
        )
        x = self.upsampler(x, edge_index=edge_index, pos=feats, batch=batch)
        q = self.reconstructor(x)
        if self.refiner is not None:
            # Compute batch here or take the batch from the upsampler.
            if batch is not None:
                batch_ = batch.repeat_interleave(self.r)
            else:
                batch_ = None
            res = self.refiner(x, pos=q, batch=batch_)
        else:
            res = q
        # # (b, 3, n, u)
        # res = res.view(batch_size, c, -1)
        # repeated_xyzs = repeat(res, 'b c n -> b c n u', u=self.upsample_rate)
        # deltas = repeat(deltas,'b c n u -> b c (repeat n) u', repeat=4)
        # upsampled_xyzs = repeated_xyzs + deltas

        return res

    @torch.no_grad()
    def predict_unrefined(self, x, batch=None):
        x, edge_index = self.feature_extractor(x, batch=batch, return_index=True)
        x = self.upsampler(x, edge_index=edge_index, batch=batch)
        q = self.reconstructor(x)
        return q


# --------------------------------------------------
# ---------------- Transformers --------------------
# --------------------------------------------------


class PUInceptionTransformer(torch.nn.Module):
    def __init__(
        self,
        channels: int,
        k: int,
        dilations: Tuple[int],
        r: int,
        n_ipt_blocks: int,
        use_refiner: Union[bool, torch.nn.Module] = False,
        upsampler: str = "nodeshuffle",
        **ipt_kwargs,
    ):
        """
        PUGCN module that uses InceptionPointTransformer as backbone

        Parameters:
        ----------
        channels: int
            number of channels. Used in InceptionFeatureExtractor, NodeShuffle and the reconstructor

        k: int
            number of neighbours for constructing the knn graph

        dilations: Tuple[int]
            Dilatations for InceptionPointTransformer

        n_ipt_blocks: int
            Number of InceptionPointTransformer blocks

        use_refiner: bool | torch.nn.Module
          True - Add a RefinerTransfromer
          torch.nn.Module - add your own refiner

        upsampler: str, default = "nodeshuffle"
            The upsampler to use. One of ["nodeshuffle", "duplicate"]

        **ipt_kwargs: args
            Key arguments for `InceptionPointTransformer`:
            use_bottleneck: bool, default = False
            use_pooling: bool, default = False
            use_residual: bool, default = False
            conv: str, default = "edge"
            pool_type: str, default "max"
            dynamic: bool, default = False.
        """

        super(PUInceptionTransformer, self).__init__()

        # Config
        self.k = k
        self.r = r
        # Layers
        self.feature_extractor = InceptionPointTransformerExtractor(
            channels=channels,
            k=k,
            dilations=dilations,
            n_ipt=n_ipt_blocks,
            **ipt_kwargs,
        )
        self.upsampler = GeneralUpsampler(
            in_channels=channels,
            out_channels=channels,
            r=r,
            k=k,
            upsampler=upsampler,
        )

        self.reconstructor = torch.nn.Sequential(
            torch.nn.Linear(channels, channels),
            torch.nn.LeakyReLU(),
            torch.nn.Linear(channels, 3),
        )

        # Init refiner
        if isinstance(use_refiner, torch.nn.Module):
            self.refiner = use_refiner
        elif use_refiner is True:
            self.refiner = Refiner(
                in_channels=channels, out_channels=3, k=k, dilations=dilations
            )
        else:
            self.refiner = None

    def forward(self, x, batch=None):
        """
        Parameters:
        ----------
        x: Tensor
            Node feature matrix of all point clouds concatenated [N, C]

        batch: Optional[LongTensor]
            batch tensor [N, ] as described in PyG docs.
            For example if we have 2 graphs with 2 nodes each we will have [0, 0, 1, 1]

        """
        x, edge_index = self.feature_extractor(x, batch=batch, return_index=True)
        x = self.upsampler(x, edge_index=edge_index, batch=batch)
        q = self.reconstructor(x)

        if self.refiner is not None:
            # Compute batch here or take the batch from the upsampler.
            if batch is not None:
                batch_ = batch.repeat_interleave(self.r)
            else:
                batch_ = None
            res = self.refiner(x, pos=q, batch=batch_)
        else:
            res = q

        return res

    @torch.no_grad()
    def predict_unrefined(self, x, batch=None):
        x, edge_index = self.feature_extractor(x, batch=batch, return_index=True)
        x = self.upsampler(x, edge_index=edge_index, batch=batch)
        q = self.reconstructor(x)
        return q


# --------------------------------------------------
# ---------------- JustUpsample --------------------
# --------------------------------------------------


class JustUpsample(torch.nn.Module):
    def __init__(
        self,
        channels: int,
        k: int,
        dilations: List[int],
        r: int,
        upsampler: str = "nodeshuffle",
        conv="edge",
        hierarchical: bool = False,
        use_global: bool = True,
        use_bottleneck: bool = True,
        use_refiner: Union[bool, torch.nn.Module] = False,
    ):
        """

        PUGCN module that uses InceptionDenseGCN as backbone

        Parameters:
        ----------
        channels: int
            number of channels

        k: int
            number of neighbours for constructing the knn graph

        dilations: List[int]
            the dilations that the DenseGCNs from each InceptionDenseGCN block will have.

        r: int
            upsampling ratio

        conv: str, default = "edge"

        upsampler: str, default = "nodeshuffle"
            The upsampler to use. One of ["nodeshuffle", "duplicate"]

        use_refiner: bool | torch.nn.Module
          True - Add a RefinerTransfromer
          False - No refiner used
          torch.nn.Module - add your own refiner

        use_bottleneck: bool, default = True
            True - Use a bottleneck MLP layer to reduce the dimensionality of the features

        use_global: bool, default = True
            True - Use the global layer

        """
        super().__init__()

        # Config
        self.r = r
        self.dilations = dilations
        self.use_global = use_global
        self.use_bottleneck = use_bottleneck
        self.k = k
        self.channels = channels
        self.hierarchical = hierarchical
        # Layers
        self.pre_gcn = GraphConv(
            in_channels=3,
            out_channels=channels,
            conv="edge",
        )

        div = len(dilations) + use_global
        # Set bottleneck
        if use_bottleneck:
            # We need to set the input shape of the DenseGCN as the output of MLP
            assert (
                channels % div == 0
            ), "The number of in_channels must be divisible by the number of DenseGCN layers + pooling (if used)"
            channels_upsampler = channels // div
            # assert(growth_rate % n_blocks == 0, "the number of blocks")
            self.bottleneck = MLP(
                [channels, channels_upsampler],
                act="leaky_relu",
                act_kwargs={"negative_slope": 0.2},
            )
        else:
            channels_upsampler = channels

        self.upsamplers = torch.nn.ModuleList(
            [
                GeneralUpsampler(
                    in_channels=channels_upsampler,
                    out_channels=channels,
                    k=k,
                    r=r,
                    conv=conv,
                )
                for _ in dilations
            ]
        )
        # Global shuffle
        if use_global:
            self.ps = PointShuffle(r=r)
            self.lin_global1 = torch.nn.Sequential(
                torch.nn.Linear(
                    in_features=channels_upsampler + 3, out_features=channels * r
                )
            )
            self.lin_global2 = torch.nn.Sequential(
                torch.nn.Linear(in_features=channels, out_features=channels)
            )

        self.reconstructor = torch.nn.Sequential(
            torch.nn.Linear(channels, channels),
            torch.nn.LeakyReLU(),
            torch.nn.Linear(channels, 3),
        )

        if isinstance(use_refiner, torch.nn.Module):
            self.refiner = use_refiner
        elif use_refiner is True:
            self.refiner = Refiner(
                in_channels=channels, out_channels=3, k=k, dilations=dilations
            )
        else:
            self.refiner = None

    def forward(self, x, batch=None):
        # keep initial positions
        pos = x
        # Compute initial edge_index
        k_max = self.k * max(self.dilations)
        # [N * k * d, 2]
        edge_index = knn_graph(x, k=k_max, batch=batch)
        # Get initial neighbourhood to apply pre feature extraction
        # [N * k, 2]
        edge_index_1 = get_dilated_k_fast(
            edge_index=edge_index, k=self.k, d=max(self.dilations), k_constructed=k_max
        )
        x = self.pre_gcn(x, edge_index=edge_index_1)  # [N, 3] ->  [N, C]
        if self.use_bottleneck:
            x = self.bottleneck(x)
        res = torch.zeros((x.shape[0] * self.r, self.channels)).to(x.device)
        for d, upsampler in zip(self.dilations, self.upsamplers):
            ei = get_dilated_k_fast(
                edge_index,
                k=self.k,
                d=d,
                k_constructed=k_max,
                hierarchical=self.hierarchical,
            )
            h = upsampler(x, edge_index=ei, pos=pos, batch=batch)
            res += h
        # Global shuffle
        if self.use_global:
            h = torch.cat([x, pos], axis=-1)
            h = self.lin_global1(h)
            h = self.ps(h, batch=batch)
            h = self.lin_global2(h)
            res += h

        x = res / (len(self.dilations) + self.use_global)
        q = self.reconstructor(x)

        if self.refiner is not None:
            # Compute batch here or take the batch from the upsampler.
            if batch is not None:
                batch_ = batch.repeat_interleave(self.r)
            else:
                batch_ = None
            res = self.refiner(x, pos=q, batch=batch_)
        else:
            res = q

        return res


# --------------------------------------------------
# ---------------- Refiners ------------------------
# --------------------------------------------------


class Refiner(torch.nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        k: int,
        dilations: int,
        hierarchical: bool = False,
        add_points: bool = True,
        conv="point_transformer",
        **conv_kwargs,
    ):
        """Refiner that uses PointTransformer for local Points and a global_max_pool for global features

        Parameters
        ----------
        in_channels : int
            Input channels for the PointTransformer

        out_channels : int
            Output channels for the PointTransformer

        k: int
            number of neighbours for constructing the knn graph

        dilations: int
            Dilatations for the point transfrormer

        add_points : bool, default=True
            True -  add initial points after refinement

        """

        super().__init__()
        # Config
        self.add_points = add_points
        self.dilations = dilations
        self.k = k
        self.hierarchical = hierarchical
        # Layers
        self.layers = torch.nn.ModuleList(
            [
                GraphConv(
                    in_channels=in_channels,
                    out_channels=in_channels,
                    **conv_kwargs,
                )
                for _ in dilations
            ]
        )

        # This might be expensive af.
        # self.transformer_global = PointTransformerConv(
        #     in_channels=in_channels, out_channels=in_channels, **transformer_kwargs
        # )
        # self.pool = global_max_pool
        self.lin_global = torch.nn.Sequential(
            torch.nn.Linear(in_features=in_channels + 3, out_features=in_channels),
            torch.nn.LeakyReLU(0.2),
        )

        self.lin = torch.nn.Sequential(
            torch.nn.Linear(in_features=in_channels, out_features=in_channels),
            torch.nn.LeakyReLU(0.2),
            torch.nn.Linear(in_features=in_channels, out_features=3),
        )

    def forward(self, x, pos, batch=None):
        # Local features
        k_max = self.k * max(self.dilations)
        # [N * k * d, 2]
        edge_index = knn_graph(x, k=k_max, batch=batch)
        # Get initial neighbourhood to apply pre feature e
        h = None
        for d, layer in zip(self.dilations, self.layers):
            edge_index_ = get_dilated_k_fast(
                edge_index,
                k=self.k,
                d=d,
                k_constructed=k_max,
                hierarchical=self.hierarchical,
            )
            h_ = layer(x=x, pos=pos, edge_index=edge_index_)
            if h is None:
                h = h_
            else:
                h = h + h_

        # Global features
        # t = torch.arange(256)
        # edge_index2 = torch.combinations(t, with_replacement=True).T.to(x.device)
        # h2 = self.transformer_global(x=x, pos=pos, edge_index=edge_index2)

        # Global features
        # if batch is None:  # This is fixed in PyG 2.0.4
        #     batch = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        # h2 = self.pool(x, batch=batch)[batch]
        h2 = torch.cat([x, pos], dim=-1)  # [N, C + 3]
        h2 = self.lin_global(h2)

        h = h + h2
        res = self.lin(h)  # {N, 3}

        if self.add_points:
            res = res + pos
        return res
