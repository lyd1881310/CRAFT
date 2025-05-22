import numpy as np
import ot
import torch
import random
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv
from torch.autograd import Function

from graph_transformer_pytorch import GraphTransformer


def calc_cosine_similarity_matrix(x1, x2):
    x1 = x1.unsqueeze(1)  # (N, 1, d)
    x2 = x2.unsqueeze(0)  # (1, M, d)
    cosine_mx = F.cosine_similarity(x1, x2, dim=2)
    return cosine_mx


def cross_sim_loss(emb1, value1, emb2, value2):
    # 两个集合之间的相似度对齐损失
    m1, m2 = len(emb1), len(emb2)
    emb1 = emb1.unsqueeze(1).repeat(1, m2, 1)
    value1 = value1.unsqueeze(1).repeat(1, m2, 1)
    emb2 = emb2.unsqueeze(0).repeat(m1, 1, 1)
    value2 = value2.unsqueeze(0).repeat(m1, 1, 1)
    emb_sim = F.cosine_similarity(emb1, emb2, dim=2)
    dist = torch.sum((value1 - value2) ** 2, dim=2).sqrt()
    min_dist, max_dist = torch.min(dist), torch.max(dist)
    norm_dist = 2 * (dist - min_dist) / (max_dist - min_dist) - 1
    value_sim = -norm_dist
    return F.mse_loss(emb_sim, value_sim)


def self_sim_loss(embeddings, values, metric='euclidean'):
    if metric == 'cosine':
        n = len(embeddings)
        emb1 = embeddings.unsqueeze(1).repeat(1, n, 1)
        value1 = values.unsqueeze(1).repeat(1, n, 1)
        emb2 = embeddings.unsqueeze(0).repeat(n, 1, 1)
        value2 = values.unsqueeze(0).repeat(n, 1, 1)
        emb_sim = F.cosine_similarity(emb1, emb2, dim=2)
        dist = torch.sum((value1 - value2) ** 2, dim=2).sqrt()
        min_dist, max_dist = torch.min(dist), torch.max(dist)
        norm_dist = 2 * (dist - min_dist) / (max_dist - min_dist) - 1
        value_sim = -norm_dist
        loss = F.mse_loss(emb_sim, value_sim)
    elif metric == 'euclidean':
        # eps = 1e-8
        # norm_emb = embeddings / torch.clamp(torch.norm(embeddings, dim=-1, keepdim=True), min=eps)
        # norm_value = values / torch.clamp(torch.norm(values, dim=-1, keepdim=True), min=eps)
        emb_dist = torch.cdist(embeddings, embeddings, p=2)
        emb_dist = (emb_dist - emb_dist.min()) / (emb_dist.max() - emb_dist.min())
        value_dist = torch.cdist(values, values, p=2)
        value_dist = (value_dist - value_dist.min()) / (value_dist.max() - value_dist.min())
        loss = F.mse_loss(emb_dist, value_dist)
    else:
        raise ValueError('ERROR metric')

    return loss


def wasserstein_loss(src_emb, trg_emb, metric):
    """
    借助 POT 求解器计算 wassertein 损失 (精确计算)
    """
    wa = np.ones(len(src_emb)) / len(src_emb)
    wb = np.ones(len(trg_emb)) / len(trg_emb)
    if metric == 'euclidean':
        eps = 1e-8
        src_emb = src_emb / torch.clamp(torch.norm(src_emb, dim=-1, keepdim=True), min=eps)
        trg_emb = trg_emb / torch.clamp(torch.norm(trg_emb, dim=-1, keepdim=True), min=eps)
        dist = torch.cdist(src_emb, trg_emb, p=2)
        cost = dist.detach().cpu().numpy()
    else:
        assert metric == 'cosine'
        cosine_sim = calc_cosine_similarity_matrix(src_emb, trg_emb)
        dist = 1. - cosine_sim
        cost = dist.detach().cpu().numpy()
    transition = ot.emd(a=wa, b=wb, M=cost)
    transition = torch.tensor(transition, dtype=torch.float32).to(src_emb.device)
    loss = torch.sum(transition * dist)
    return loss


class GTAggregator(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.device = cfg['device']
        self.raw_feature_dim = cfg['raw_feature_dim']
        self.retrieve_metric = cfg['retrieve_metric']
        self.rep_dim = cfg['rep_dim']

        # note
        self.use_sim_loss = cfg['use_sim_loss']
        self.use_w_loss = cfg['use_w_loss']
        assert self.use_sim_loss or self.use_w_loss  # 不能同时为 False

        # self.init_proj = nn.Sequential(
        #     nn.BatchNorm1d(self.raw_feature_dim, affine=False, track_running_stats=False),
        #     nn.Linear(self.raw_feature_dim, self.rep_dim),
        #     nn.ReLU(),
        #     nn.Linear(self.rep_dim, self.rep_dim)
        # )
        self.init_proj = FeatureInitLayer(raw_feature_dim=self.raw_feature_dim, rep_dim=self.rep_dim)
        self.gnn = GraphTransformer(
            dim=self.rep_dim,
            depth=3,
            heads=4,
            dim_head=64,
            with_feedforwards=True,
            rel_pos_emb=False,
            accept_adjacency_matrix=True
        )

    def forward(self, nodes, edge_index):
        nodes = nodes.to(self.device)
        edge_index = edge_index.to(self.device)
        num_nodes = nodes.shape[0]
        adj_mat = torch.zeros((num_nodes, num_nodes), dtype=torch.float).to(self.device)
        for i in range(edge_index.shape[1]):
            src = edge_index[0, i]
            dst = edge_index[1, i]
            adj_mat[src, dst] = 1

        nodes = self.init_proj(nodes)
        nodes, _ = self.gnn(nodes=nodes.unsqueeze(0), adj_mat=adj_mat.unsqueeze(0))
        nodes = nodes.squeeze()
        return nodes

    def get_multi_graph_embs(self, graphs):
        src_emb = []
        for graph in graphs:
            node_feature, edge_index = graph.x.to(self.device), graph.edge_index.to(self.device)
            reps = self.forward(node_feature, edge_index)
            src_emb.append(reps)
        src_emb = torch.cat(src_emb, dim=0)
        return src_emb

    def calc_contrast_loss(self, batch):
        pos_neg_samples = batch['pos_neg_samples']
        src_graphs = batch['src_graphs']
        trg_graphs = batch['trg_graphs']
        src_emb = self.get_multi_graph_embs(src_graphs)
        sim = F.cosine_similarity(src_emb.unsqueeze(1), src_emb.unsqueeze(0), dim=2)

        k = 20
        temp = 0.1
        sim_loss = torch.tensor(0.0).to(self.device)
        for item in pos_neg_samples:
            idx = item['idx']
            pos_idx = np.random.choice(item['pos'])
            neg_indices = np.random.choice(item['neg'], k, replace=True if k < len(item['neg']) else False).tolist()
            indices = [pos_idx] + neg_indices
            scores = torch.softmax(sim[idx][indices] / temp, dim=-1)
            label = torch.tensor(0).to(self.device)
            sim_loss += F.cross_entropy(scores, label)
        sim_loss = sim_loss / len(pos_neg_samples)

        # 目标城市
        trg_emb = self.get_multi_graph_embs(trg_graphs)
        w_loss = wasserstein_loss(src_emb, trg_emb, metric='cosine')

        total_loss = sim_loss + w_loss
        loss_items = {
            'sim_loss': sim_loss.item(),
            'w_loss': w_loss.item(),
        }
        return total_loss, loss_items

    def calc_loss(self, batch):
        src_graphs = batch['src_graphs']
        trg_graphs = batch['trg_graphs']

        src_emb, src_value = [], []
        # 源城市
        for graph in src_graphs:
            node_feature, edge_index = graph.x.to(self.device), graph.edge_index.to(self.device)
            reps = self.forward(node_feature, edge_index)
            src_emb.append(reps)
            value = graph.value.to(self.device)
            src_value.append(value)
        src_emb = torch.cat(src_emb, dim=0)
        src_value = torch.cat(src_value, dim=0)

        # 源城市的流量-表征对齐损失
        sim_loss = self_sim_loss(src_emb, src_value)

        # 目标城市
        trg_emb = []
        for graph in trg_graphs:
            node_feature, edge_index = graph.x.to(self.device), graph.edge_index.to(self.device)
            reps = self.forward(node_feature, edge_index)
            trg_emb.append(reps)
        trg_emb = torch.cat(trg_emb)

        w_loss = wasserstein_loss(src_emb, trg_emb, metric=self.retrieve_metric)

        # total_loss = sim_loss + w_loss

        total_loss = torch.tensor(0.0).to(self.device)
        if self.use_sim_loss:
            total_loss += sim_loss
        if self.use_w_loss:
            total_loss += w_loss
        loss_items = {
            'sim_loss': sim_loss.item(),
            'w_loss': w_loss.item(),
        }
        return total_loss, loss_items


class FeaturePreLayer(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        self.feature_dim = feature_dim
        self.eps = 1e-8

    def forward(self, x):
        mean = torch.mean(x, dim=0, keepdim=True)
        scale = 1. / (torch.std(x, dim=0, keepdim=True) + self.eps)
        x = (x - mean) * scale
        if self.training:
            pass
        else:
            return x


class FeatureAggregator(nn.Module):
    def __init__(self, cfg):
        super(FeatureAggregator, self).__init__()
        self.device = cfg['device']
        self.raw_feature_dim = cfg['raw_feature_dim']
        self.rep_dim = cfg['rep_dim']
        self.gat_layers = cfg['gat_layers']
        self.gat_heads = cfg['gat_heads']
        self.dropout = cfg['dropout']
        # self.pretrain_dom_num = cfg['pretrain_dom_num']

        self.proj = nn.Linear(self.raw_feature_dim, self.rep_dim)
        self.gnn_layers = nn.ModuleList()
        for _ in range(self.gat_layers):
            self.gnn_layers.append(
                GATv2Conv(
                    in_channels=self.rep_dim, out_channels=self.rep_dim,
                    heads=self.gat_heads, concat=False, dropout=self.dropout
                )
            )

        # 特征重构
        self.decoder = nn.Sequential(
            nn.Linear(self.rep_dim, self.raw_feature_dim),
            nn.GELU(),
            nn.Linear(self.raw_feature_dim, self.raw_feature_dim)
        )

        # 域判别器
        self.dom_classifier = DomClassifier(cfg, use_grl=True)

    def forward(self, nodes, edges):
        nodes, edges = nodes.to(self.device), edges.to(self.device)
        nodes = self.proj(nodes)
        for layer in self.gnn_layers:
            # 残差连接
            nodes = layer(nodes, edges) + nodes
            nodes = torch.relu(nodes)
        return nodes

    def reconstruct(self, reps):
        return self.decoder(reps)

    def dom_disc(self, reps):
        return self.dom_classifier(reps)

    @staticmethod
    def _mmd_loss(rep_src, rep_trg):
        def gaussian_kernel(x, y, sigma):
            diff = x.unsqueeze(1) - y.unsqueeze(0)
            return torch.exp(-torch.sum(diff ** 2, dim=-1) / (2 * sigma ** 2))

        k_ss = gaussian_kernel(rep_src, rep_src, 1.0)
        k_tt = gaussian_kernel(rep_trg, rep_trg, 1.0)
        k_st = gaussian_kernel(rep_src, rep_trg, 1.0)
        mmd = k_ss.mean() + k_tt.mean() - 2 * k_st.mean()

        return mmd

    @staticmethod
    def _coral_loss(rep_src, rep_trg):
        # CORAL Loss
        d = rep_src.data.shape[1]
        ns, nt = rep_src.data.shape[0], rep_trg.data.shape[0]
        # source covariance
        xm = torch.mean(rep_src, 0, keepdim=True) - rep_src
        xc = xm.t() @ xm / (ns - 1)
        # target covariance
        xmt = torch.mean(rep_trg, 0, keepdim=True) - rep_trg
        xct = xmt.t() @ xmt / (nt - 1)

        # frobenius norm between source and target
        coral = torch.mul((xc - xct), (xc - xct))
        coral = torch.sum(coral) / (4 * d * d)
        return coral

    def _align_loss(self, rep_src: torch.Tensor, rep_trg: torch.Tensor):
        # TODO: kernel method
        mmd = self._mmd_loss(rep_src, rep_trg)
        coral = self._coral_loss(rep_src, rep_trg)
        align_loss = mmd + coral
        return align_loss


    def calc_supervise_loss(self, batch):
        src_graphs = batch['src_graphs']
        trg_graphs = batch['trg_graphs']
        emb_list, value_list, dom_label_list = [], [], []

        # 源城市
        for graph in src_graphs:
            node_feature, edge_index = graph.x.to(self.device), graph.edge_index.to(self.device)
            reps = self.forward(node_feature, edge_index)
            emb_list.append(reps)
            value = graph.value.to(self.device)
            value_list.append(value)
            dom_label = torch.full(
                size=(node_feature.shape[0],), fill_value=graph.dom_label, dtype=torch.long
            ).to(self.device)
            dom_label_list.append(dom_label)
        # 源城市之间的相似度对齐损失
        sim_loss = self.calc_sim_align_loss(emb_list, value_list)

        # 目标城市
        for graph in trg_graphs:
            node_feature, edge_index = graph.x.to(self.device), graph.edge_index.to(self.device)
            reps = self.forward(node_feature, edge_index)
            emb_list.append(reps)
            dom_label = torch.full(
                size=(node_feature.shape[0],), fill_value=graph.dom_label, dtype=torch.long
            ).to(self.device)
            dom_label_list.append(dom_label)
        total_emb = torch.cat(emb_list, dim=0)
        total_dom_label = torch.cat(dom_label_list, dim=0)
        total_dom_pred = self.dom_disc(total_emb)
        adv_loss = F.cross_entropy(total_dom_pred, total_dom_label)

        total_loss = sim_loss + adv_loss
        loss_items = {
            'sim_loss': sim_loss.item(),
            'adv_loss': adv_loss.item(),
        }
        return total_loss, loss_items

    def calc_loss(self, batch):
        """
        尝试: 不使用对抗训练, 仅对源城市流量做对齐
        """
        graphs = batch['src_graphs']
        embeddings, values = [], []
        for graph in graphs:
            value = graph.value.to(self.device)
            node_feature, edge_index = graph.x.to(self.device), graph.edge_index.to(self.device)
            node_feature = self.forward(node_feature, edge_index)
            embeddings.append(node_feature)
            values.append(value)
        embeddings = torch.cat(embeddings, dim=0)
        values = torch.cat(values, dim=0)
        sim_loss = self.self_sim_loss(embeddings=embeddings, values=values)
        return sim_loss


class GradReverseLayer(nn.Module):
    def __init__(self):
        super().__init__()
        # TODO: 添加系数

    def forward(self, x):
        return GradReverseFunc.apply(x)


class GradReverseFunc(Function):
    @ staticmethod
    def forward(ctx, x, **kwargs: None):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -1.0 * grad_output, None


class DomClassifier(nn.Module):
    def __init__(self, cfg, use_grl: bool):
        super(DomClassifier, self).__init__()
        self.dom_clf = nn.Sequential(
            nn.Linear(cfg['rep_dim'], cfg['rep_dim']),
            nn.BatchNorm1d(cfg['rep_dim']),
            nn.ReLU(),
            nn.Linear(cfg['rep_dim'], cfg['pretrain_dom_num']),
        )
        self.use_grl = use_grl

    def forward(self, x):
        if self.use_grl:
            x = GradReverseFunc.apply(x)
        return self.dom_clf(x).squeeze()


class FeatureInitLayer(nn.Module):
    def __init__(self, raw_feature_dim, rep_dim):
        super().__init__()
        self.raw_feature_dim = raw_feature_dim
        self.rep_dim = rep_dim
        self.eps = 1e-5
        self.init_proj = nn.Sequential(
            nn.Dropout(p=0.05),
            nn.Linear(self.raw_feature_dim, self.rep_dim),
            nn.ReLU(),
            nn.Linear(self.rep_dim, self.rep_dim),
        )

    def forward(self, x):
        mean = torch.mean(x, dim=0, keepdim=True)
        var = torch.var(x, dim=0, unbiased=False, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return self.init_proj(x)
