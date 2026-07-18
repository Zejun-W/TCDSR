import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl.function as fn
from torch.nn.init import xavier_uniform_


class UUGCNLayer(nn.Module):
    def __init__(self, in_feats, out_feats, weight=False, activation=None):
        super().__init__()
        self.weight = weight
        if self.weight:
            self.u_w = nn.Parameter(torch.Tensor(in_feats, out_feats))
            xavier_uniform_(self.u_w)
        self.activation = activation

    def forward(self, graph, user_features):
        with graph.local_scope():
            if self.weight:
                user_features = torch.mm(user_features, self.u_w)
            degs_out = graph.out_degrees().to(user_features.device).float().clamp(min=1)
            graph.ndata['n_f'] = user_features * torch.pow(degs_out, -0.5).view(-1, 1)
            if 'w' in graph.edata:
                graph.edata['w'] = graph.edata['w'].to(user_features.device)
                graph.update_all(fn.u_mul_e('n_f', 'w', 'm'), fn.sum('m', 'n_f'))
            else:
                graph.update_all(fn.copy_u('n_f', 'm'), fn.sum('m', 'n_f'))
            rst = graph.ndata['n_f']
            degs_in = graph.in_degrees().to(user_features.device).float().clamp(min=1)
            rst = rst * torch.pow(degs_in, -0.5).view(-1, 1)
            return self.activation(rst) if self.activation is not None else rst


class UIGCNLayer(nn.Module):
    def __init__(self, in_feats, out_feats, weight=False, activation=None):
        super().__init__()
        self.weight = weight
        if self.weight:
            self.user_weight = nn.Parameter(torch.Tensor(in_feats, out_feats))
            self.item_weight = nn.Parameter(torch.Tensor(in_feats, out_feats))
            xavier_uniform_(self.user_weight)
            xavier_uniform_(self.item_weight)
        self.activation = activation

    def forward(self, graph, user_features, item_features):
        with graph.local_scope():
            if self.weight:
                user_features = torch.mm(user_features, self.user_weight)
                item_features = torch.mm(item_features, self.item_weight)
            node_features = torch.cat([user_features, item_features], dim=0)
            degs_out = graph.out_degrees().to(node_features.device).float().clamp(min=1)
            graph.ndata['n_f'] = node_features * torch.pow(degs_out, -0.5).view(-1, 1)
            graph.update_all(fn.copy_u('n_f', 'm'), fn.sum('m', 'n_f'))
            rst = graph.ndata['n_f']
            degs_in = graph.in_degrees().to(node_features.device).float().clamp(min=1)
            rst = rst * torch.pow(degs_in, -0.5).view(-1, 1)
            return self.activation(rst) if self.activation is not None else rst


class GCNEncoder(nn.Module):
    def __init__(self, args, n_user, n_item):
        super().__init__()
        self.n_user = n_user
        self.n_item = n_item
        self.n_hid = args.n_hid
        self.n_layers = args.n_layers
        self.s_layers = args.s_layers
        self.weight = args.weight
        self.use_text = args.use_text == 1
        self.text_residual = args.text_residual

        self.embedding_dict = self._init_embeddings(n_user, n_item, self.n_hid)
        self.activation = nn.LeakyReLU(0.5, inplace=True)
        self.ui_layers = nn.ModuleList([
            UIGCNLayer(self.n_hid, self.n_hid, weight=self.weight, activation=self.activation)
            for _ in range(self.n_layers)
        ])
        self.uu_layers = nn.ModuleList([
            UUGCNLayer(self.n_hid, self.n_hid, weight=self.weight, activation=self.activation)
            for _ in range(self.s_layers)
        ])

        if self.use_text:
            self.text_proj = nn.Sequential(
                nn.Linear(args.text_emb_dim, self.n_hid * 2),
                nn.LayerNorm(self.n_hid * 2),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Dropout(args.text_proj_dropout),
                nn.Linear(self.n_hid * 2, self.n_hid),
                nn.LayerNorm(self.n_hid),
            )
            self.text_gate = nn.Sequential(
                nn.Linear(self.n_hid * 2, self.n_hid),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Linear(self.n_hid, self.n_hid),
                nn.Sigmoid(),
            )

    @staticmethod
    def _init_embeddings(n_user, n_item, hidden_dim):
        initializer = nn.init.xavier_uniform_
        return nn.ParameterDict({
            'user_emb': nn.Parameter(initializer(torch.empty(n_user, hidden_dim))),
            'item_emb': nn.Parameter(initializer(torch.empty(n_item, hidden_dim))),
        })

    def _fuse_text(self, user_emb, user_text_emb):
        text_proj = self.text_proj(user_text_emb)
        gate = self.text_gate(torch.cat([user_emb, text_proj], dim=-1))
        return user_emb + gate * text_proj, text_proj

    def forward(self, ui_graph, uu_graph, user_text_emb=None):
        base_user_emb = self.embedding_dict['user_emb']
        item_emb = self.embedding_dict['item_emb']
        aux = {'text_proj': None}

        if self.use_text and user_text_emb is not None:
            init_user_emb, text_proj = self._fuse_text(base_user_emb, user_text_emb)
            aux['text_proj'] = text_proj
        else:
            init_user_emb = base_user_emb

        init_ui_emb = torch.cat([init_user_emb, item_emb], dim=0)
        all_ui_emb = [init_ui_emb]
        all_uu_emb = [init_user_emb]

        ui_emb = init_ui_emb
        for idx, layer in enumerate(self.ui_layers):
            if idx == 0:
                ui_emb = layer(ui_graph, init_user_emb, item_emb)
            else:
                ui_emb = layer(ui_graph, ui_emb[:self.n_user], ui_emb[self.n_user:])
            all_ui_emb.append(F.normalize(ui_emb, p=2, dim=1))
        ui_emb = sum(all_ui_emb)

        uu_emb = init_user_emb
        for idx, layer in enumerate(self.uu_layers):
            uu_emb = layer(uu_graph, init_user_emb if idx == 0 else uu_emb)
            all_uu_emb.append(F.normalize(uu_emb, p=2, dim=1))
        uu_emb = sum(all_uu_emb)

        if self.use_text and aux['text_proj'] is not None and self.text_residual != 0.0:
            ui_emb = torch.cat([
                ui_emb[:self.n_user] + self.text_residual * aux['text_proj'],
                ui_emb[self.n_user:],
            ], dim=0)
            uu_emb = uu_emb + self.text_residual * aux['text_proj']

        return ui_emb, uu_emb, aux
