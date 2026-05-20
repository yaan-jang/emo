import math
import numpy as np
import jax
import jax.numpy as jnp
import torch
import torch.nn as nn
import torch.nn.functional as F
from gcn import GCNConv
import torch_sparse
from torch_geometric.utils import softmax
from utils import _norm, generate_non_local_graph

from mlp_mixer import MLPMixer


from torch_geometric.utils import add_self_loops
def process_pec_prc(pecs, prcs, lmax):

    A = []
    edge_tmp = torch.from_numpy(np.vstack((pecs.cpu().nonzero()[1], pecs.cpu().nonzero()[0]))).to(device=pecs.device, dtype=torch.long)
    value_tmp = torch.ones(edge_tmp.shape[1]).to(device=pecs.device, dtype=pecs.dtype)

    edge_tmp, value_tmp = add_self_loops(edge_tmp, edge_attr=value_tmp, fill_value=1e-20, num_nodes=lmax)
    deg_inv_sqrt, deg_row, deg_col = _norm(edge_tmp.detach(), lmax, value_tmp.detach())
    value_tmp = deg_inv_sqrt[deg_row] * value_tmp
    A.append((edge_tmp, value_tmp))

    edge_tmp = torch.from_numpy(np.vstack((prcs.cpu().nonzero()[1], prcs.cpu().nonzero()[0]))).to(device=prcs.device, dtype=torch.long)
    value_tmp = torch.ones(edge_tmp.shape[1]).to(device=prcs.device, dtype=prcs.dtype)

    edge_tmp, value_tmp = add_self_loops(edge_tmp, edge_attr=value_tmp, fill_value=1e-20, num_nodes=lmax)
    deg_inv_sqrt, deg_row, deg_col = _norm(edge_tmp.detach(), lmax, value_tmp.detach())
    value_tmp = deg_inv_sqrt[deg_row] * value_tmp

    A.append((edge_tmp,value_tmp))
    return A


class EIMO(nn.Module):
    def __init__(self, output_dim, lmax=1024, dims_hidden=[512, 512, 512], aa_dim=22, mode='full', config=None):
        super(EIMO, self).__init__()

        self.config = config
        self.lesm = 1280
        self.lpxl = 1024
        self.aa_d = aa_dim
        self.lmax = lmax


        self.fast_gtn_esm = FastGTNs(num_edge_type=2,
                            w_in = self.lesm, 
                            num_class=output_dim,
                            num_nodes = self.lmax,
                            args = config)
        if mode == 'full':
            self.fast_gtn_pxl = FastGTNs(num_edge_type=2, 
                            w_in = self.lpxl,
                            num_class=output_dim, 
                            num_nodes = self.lmax,
                            args = config)

        self.mlp = MLPMixer(
            img_size=(self.lmax, config.gtn.node_dim),
            img_channels=2 if mode == 'full' else 1,
            patch_size=16,
            dim=512,
            depth=12,
            dropout=0.2, 
            num_classes=output_dim)

    def forward(self, seq, msk, pecs, prcs, evc_mask, seq_esm, seq_pxl=None):
        b = seq.shape[0]

        x_esm_seq = seq_esm
        x_pxl_seq = seq_pxl
        A = process_pec_prc(pecs, prcs, self.lmax)
        x_grp = self.fast_gtn_esm(A, x_esm_seq)

        if self.config.constant.mode == 'full':
            x_pxl = self.fast_gtn_pxl(A, x_pxl_seq)
            x_grp = torch.cat((x_grp, x_pxl), dim=1)
        xout = self.mlp(x_grp)
        return xout


class FastGTNs(nn.Module):
    def __init__(self, num_edge_type, w_in, num_class, num_nodes, args=None):
        super(FastGTNs, self).__init__()
        self.args = args
        self.num_nodes = num_nodes
        self.num_FastGTN_layers = args.gtn.num_layers
        fastGTNs = []
        for i in range(args.gtn.num_layers):
            if i == 0:
                fastGTNs.append(FastGTN(num_edge_type, w_in, num_class, num_nodes, args))
            else:
                fastGTNs.append(FastGTN(num_edge_type, args.gtn.node_dim, num_class, num_nodes, args))
        self.fastGTNs = nn.ModuleList(fastGTNs)
        self.linear   = nn.Linear(args.gtn.node_dim, num_class)
    
    def forward(self, A, X, target_x=None, target=None, num_nodes=None, eval=False, args=None, n_id=None, node_labels=None, epoch=None):
        if num_nodes == None:
            num_nodes = self.num_nodes
        H_, Ws = self.fastGTNs[0](A, X, num_nodes=num_nodes, epoch=epoch)
        for i in range(1, self.num_FastGTN_layers):
            H_, Ws = self.fastGTNs[i](A, H_, num_nodes=num_nodes)

        return H_


class FastGTN(nn.Module):
    def __init__(self, num_edge_type, w_in, num_class, num_nodes, args=None, pre_trained=None):
        super(FastGTN, self).__init__()
        if args.gtn.non_local:
            num_edge_type += 1
        self.num_edge_type = num_edge_type
        self.num_channels = args.gtn.num_channels
        self.num_nodes = num_nodes
        self.w_in = w_in
        args.w_in = w_in
        self.w_out = args.gtn.node_dim
        self.num_class = num_class
        self.num_layers = args.gtn.num_layers
        
        if pre_trained is None:
            layers = []
            for i in range(self.num_layers):
                if i == 0:
                    layers.append(FastGTLayer(num_edge_type, self.num_channels, num_nodes, first=True, args=args))
                else:
                    layers.append(FastGTLayer(num_edge_type, self.num_channels, num_nodes, first=False, args=args))
            self.layers = nn.ModuleList(layers)
        else:
            layers = []
            for i in range(self.num_layers):
                if i == 0:
                    layers.append(FastGTLayer(num_edge_type, self.num_channels, num_nodes, first=True, args=args, pre_trained=pre_trained[i]))
                else:
                    layers.append(FastGTLayer(num_edge_type, self.num_channels, num_nodes, first=False, args=args, pre_trained=pre_trained[i]))
            self.layers = nn.ModuleList(layers)
        
        self.Ws = []
        for i in range(self.num_channels):
            self.Ws.append(GCNConv(in_channels=self.w_in, out_channels=self.w_out).weight)
        self.Ws = nn.ParameterList(self.Ws)

        self.linear1 = nn.Linear(self.w_out*self.num_channels, self.w_out)

        feat_trans_layers = []
        for i in range(self.num_layers+1):
            feat_trans_layers.append(nn.Sequential(nn.Linear(self.w_out, 128),
                                        nn.ReLU(),
                                        nn.Linear(128, 64)))
        self.feat_trans_layers = nn.ModuleList(feat_trans_layers)

        self.args = args

        self.out_norm = nn.LayerNorm(self.w_out)
        self.relu = torch.nn.ReLU()

    def forward(self, A, X, num_nodes, eval=False, node_labels=None, epoch=None):        
        Ws = []
        X_ = [X@W for W in self.Ws]
        H = [X@W for W in self.Ws]
        
        for i in range(self.num_layers):
            if self.args.gtn.non_local:
                g = generate_non_local_graph(self.args, self.feat_trans_layers[i], torch.stack(H).mean(dim=0), A, self.num_edge_type, num_nodes)
                deg_inv_sqrt, deg_row, deg_col = _norm(g[0].detach(), num_nodes, g[1])
                g[1] = softmax(g[1],deg_row)
                if len(A) < self.num_edge_type:
                    A.append(g)
                else:
                    A[-1] = g
            
            H, W = self.layers[i](H, A, num_nodes, epoch=epoch, layer=i+1)
            Ws.append(W)

        for i in range(self.num_channels):
            if i==0:
                H_ = F.relu(self.args.gtn.beta * (X_[i]) + (1-self.args.gtn.beta) * H[i])
            else:
                if self.args.gtn.channel_agg == 'concat':
                    H_ = torch.cat((H_,F.relu(self.args.gtn.beta * (X_[i]) + (1-self.args.gtn.beta) * H[i])), dim=1)
                elif self.args.gtn.channel_agg == 'mean':
                    H_ = H_ + F.relu(self.args.gtn.beta * (X_[i]) + (1-self.args.gtn.beta) * H[i])
        if self.args.gtn.channel_agg == 'concat':
            H_ = F.relu(self.linear1(H_))
        elif self.args.gtn.channel_agg == 'mean':
            H_ = H_ /self.args.gtn.num_channels
        
        return H_, Ws


class FastGTLayer(nn.Module):
    def __init__(self, in_channels, out_channels, num_nodes, first=True, args=None, pre_trained=None):
        super(FastGTLayer, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.first = first
        self.num_nodes = num_nodes
        if pre_trained is not None:
            self.conv1 = FastGTConv(in_channels, out_channels, num_nodes, args=args, pre_trained=pre_trained.conv1)
        else:
            self.conv1 = FastGTConv(in_channels, out_channels, num_nodes, args=args)
        self.args = args
        self.feat_transfrom = nn.Sequential(nn.Linear(args.w_in, 128),
                                        nn.ReLU(),
                                        nn.Linear(128, 64))
    def forward(self, H_, A, num_nodes, epoch=None, layer=None):
        result_A, W1 = self.conv1(A, num_nodes, epoch=epoch, layer=layer)
        W = [W1]
        Hs = []
        for i in range(len(result_A)):
            a_edge, a_value = result_A[i]
            mat_a = torch.sparse_coo_tensor(a_edge, a_value, (num_nodes, num_nodes)).to(a_edge.device)
            H = H_[i].view(H_[i].shape[-2], -1)
            H = H.to_dense()
            mat_a = mat_a.to_dense()
            H = torch.mm(mat_a, H)
            H = H.view(H_[i].shape)
            Hs.append(H)
        return Hs, W


class FastGTConv(nn.Module):
    def __init__(self, in_channels, out_channels, num_nodes, args=None, pre_trained=None):
        super(FastGTConv, self).__init__()
        self.args = args
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.weight = nn.Parameter(torch.Tensor(out_channels,in_channels))
        
        self.bias = None
        self.scale = nn.Parameter(torch.Tensor([0.1]), requires_grad=False)
        self.num_nodes = num_nodes

        self.reset_parameters()

        if pre_trained is not None:
            with torch.no_grad():
                self.weight.data = pre_trained.weight.data
        
    def reset_parameters(self):
        n = self.in_channels
        nn.init.normal_(self.weight, std=0.1)
        if self.args.gtn.non_local and self.args.gtn.non_local_weight != 0:
            with torch.no_grad():
                self.weight[:,-1] = self.args.gtn.non_local_weight
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)               

    def forward(self, A, num_nodes, epoch=None, layer=None):
        weight = self.weight
        filter = F.softmax(weight, dim=1)  

        num_channels = filter.shape[0]
        results = []
        for i in range(num_channels):
            for j, (edge_index, edge_value) in enumerate(A):
                if j == 0:
                    total_edge_index = edge_index
                    total_edge_value = edge_value*filter[i][j]
                else:
                    total_edge_index = torch.cat((total_edge_index, edge_index), dim=1)
                    total_edge_value = torch.cat((total_edge_value, edge_value*filter[i][j]))
            
            index, value = torch_sparse.coalesce(total_edge_index.detach(), total_edge_value, m=num_nodes, n=num_nodes, op='add')
            
            results.append((index, value))
        
        return results, filter
