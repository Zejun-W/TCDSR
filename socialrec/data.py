import os
import pickle
from typing import Dict, Tuple

import dgl
import numpy as np
import scipy.sparse as sp
import torch
import torch.utils.data as data
from torch.utils.data import DataLoader


class DataModule:
    def __init__(self, args):
        self.args = args
        self.dataset_dir = args.dataset_dir
        self.data_path = os.path.join(self.dataset_dir, 'dataset.pkl')

        self.dataset = None
        self.n_user = None
        self.n_item = None
        self.user_text_emb = None
        self.user_out_degrees = None
        self.user_in_degrees = None
        self.user_total_degrees = None
        self.user_degrees = None

        self.train_loader = None
        self.val_loader = None
        self.test_loader = None
        self.ui_graph = None
        self.uu_graph = None
        self.clean_uu_graph = None
        self.social_noise_info: Dict[str, int | float] = {}

    def load(self):
        with open(self.data_path, 'rb') as f:
            self.dataset = pickle.load(f)

        train_mat = self.dataset['train'].tocoo()
        val_mat = self.dataset['val'].tocoo()
        test_mat = self.dataset['test'].tocoo()
        clean_trust_mat = self.dataset['trust'].tocoo()

        self.n_user = int(self.dataset['userCount'])
        self.n_item = int(self.dataset['itemCount'])

        self._load_text_embeddings()
        active_trust_mat = self._inject_random_social_edges(clean_trust_mat)
        self._build_degree_tensors(active_trust_mat)
        self._build_dataloaders(train_mat, val_mat, test_mat)
        self.clean_uu_graph = self._build_uu_graph(clean_trust_mat)
        self.uu_graph = self._build_uu_graph(active_trust_mat)
        self.ui_graph = self._build_ui_graph(train_mat.tocsr(), self.n_user, self.n_item)

    def _load_text_embeddings(self):
        if self.args.use_text != 1:
            self.user_text_emb = None
            return

        text_path = self.args.text_emb_file
        if not os.path.exists(text_path):
            raise FileNotFoundError(f'Text embedding file not found: {text_path}')

        text_emb = np.load(text_path).astype(np.float32)
        if text_emb.ndim != 2:
            raise ValueError(f'Text embedding must be a 2-D array, got shape={text_emb.shape}.')
        if text_emb.shape[0] != self.n_user:
            raise ValueError(
                f'Text embedding shape mismatch: first dimension is {text_emb.shape[0]}, expected {self.n_user}.'
            )
        if text_emb.shape[1] != self.args.text_emb_dim:
            raise ValueError(
                f'Text embedding dimension mismatch: file has {text_emb.shape[1]}, '
                f'but --text_emb_dim={self.args.text_emb_dim}.'
            )

        norm = np.linalg.norm(text_emb, axis=1, keepdims=True) + 1e-12
        text_emb = text_emb / norm
        self.user_text_emb = torch.tensor(text_emb, dtype=torch.float32)

    def _inject_random_social_edges(self, trust_mat: sp.coo_matrix) -> sp.coo_matrix:
        trust_mat = trust_mat.tocoo()
        src = trust_mat.row.astype(np.int64)
        dst = trust_mat.col.astype(np.int64)
        original_edges = len(src)
        target_add = int(round(original_edges * self.args.social_noise_ratio))

        if target_add <= 0:
            self.social_noise_info = {
                'ratio': float(self.args.social_noise_ratio),
                'original_edges': int(original_edges),
                'added_edges': 0,
                'final_edges': int(original_edges),
            }
            return trust_mat

        rng = np.random.RandomState(self.args.seed + self.args.social_noise_seed_offset)
        encoded = set((src * self.n_user + dst).tolist())
        added = []
        max_possible = self.n_user * (self.n_user - 1) - len(encoded)
        if target_add > max_possible:
            raise ValueError(f'Requested {target_add} added edges, but only {max_possible} non-self edges are available.')

        while len(added) < target_add:
            remaining = target_add - len(added)
            candidate_count = max(remaining * 3, 1024)
            cand_src = rng.randint(0, self.n_user, size=candidate_count, dtype=np.int64)
            cand_dst = rng.randint(0, self.n_user, size=candidate_count, dtype=np.int64)
            for u, v in zip(cand_src, cand_dst):
                if u == v:
                    continue
                code = int(u * self.n_user + v)
                if code in encoded:
                    continue
                encoded.add(code)
                added.append((int(u), int(v)))
                if len(added) >= target_add:
                    break

        add_src = np.fromiter((x[0] for x in added), dtype=np.int64)
        add_dst = np.fromiter((x[1] for x in added), dtype=np.int64)
        all_src = np.concatenate([src, add_src])
        all_dst = np.concatenate([dst, add_dst])
        values = np.ones(len(all_src), dtype=np.float32)
        perturbed = sp.coo_matrix((values, (all_src, all_dst)), shape=trust_mat.shape)

        self.social_noise_info = {
            'ratio': float(self.args.social_noise_ratio),
            'original_edges': int(original_edges),
            'added_edges': int(target_add),
            'final_edges': int(len(all_src)),
        }
        return perturbed

    def _build_degree_tensors(self, trust_mat):
        trust_csr = trust_mat.tocsr()
        trust_csc = trust_mat.tocsc()
        out_degrees = np.diff(trust_csr.indptr).astype(np.float32)
        in_degrees = np.diff(trust_csc.indptr).astype(np.float32)
        total_degrees = out_degrees + in_degrees

        self.user_out_degrees = torch.tensor(out_degrees, dtype=torch.float32)
        self.user_in_degrees = torch.tensor(in_degrees, dtype=torch.float32)
        self.user_total_degrees = torch.tensor(total_degrees, dtype=torch.float32)
        self.user_degrees = self.user_out_degrees

    def _build_dataloaders(self, train_mat, val_mat, test_mat):
        train_set = TrainDataset(train_mat)
        val_set = EvalDataset(val_mat, train_mat)
        test_mask = train_mat
        if self.args.test_mask_val == 1:
            test_mask = (train_mat.tocsr() + val_mat.tocsr()).tocoo()
        test_set = EvalDataset(test_mat, test_mask)

        self.train_loader = DataLoader(
            train_set,
            batch_size=self.args.batch_size,
            shuffle=True,
            num_workers=self.args.num_workers,
        )
        self.val_loader = DataLoader(
            val_set,
            batch_size=self.args.test_batch_size,
            shuffle=False,
            num_workers=self.args.num_workers,
        )
        self.test_loader = DataLoader(
            test_set,
            batch_size=self.args.test_batch_size,
            shuffle=False,
            num_workers=self.args.num_workers,
        )

    @staticmethod
    def _build_ui_graph(mat, n_user, n_item):
        user_block = sp.csr_matrix((n_user, n_user))
        item_block = sp.csr_matrix((n_item, n_item))
        bi_adj = sp.vstack([sp.hstack([user_block, mat]), sp.hstack([mat.transpose(), item_block])])
        bi_adj = (bi_adj != 0) * 1.0
        bi_adj = bi_adj.tocoo()
        edge_src, edge_dst = bi_adj.nonzero()
        return dgl.graph((edge_src, edge_dst), idtype=torch.int32, num_nodes=bi_adj.shape[0])

    def _edge_weights(self, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
        edge_weight = np.ones(len(src), dtype=np.float32)
        if self.args.use_text == 1 and self.args.use_text_edge_reweight == 1 and self.user_text_emb is not None:
            text_np = self.user_text_emb.numpy()
            sim = np.sum(text_np[src] * text_np[dst], axis=1)
            sim = np.clip(sim, 0.0, 1.0)
            if self.args.edge_reweight_power != 1.0:
                sim = np.power(sim, self.args.edge_reweight_power)
            alpha = self.args.edge_reweight_alpha
            edge_weight = alpha + (1.0 - alpha) * sim
            edge_weight = np.clip(edge_weight, self.args.edge_reweight_clip_min, 1.0).astype(np.float32)
        return edge_weight

    def _build_uu_graph(self, trust_mat):
        trust_mat = trust_mat.tocoo()
        src = trust_mat.row.astype(np.int64)
        dst = trust_mat.col.astype(np.int64)
        edge_weight = self._edge_weights(src, dst)

        uu_graph = dgl.graph((src, dst), idtype=torch.int32, num_nodes=self.n_user)
        uu_graph.edata['w'] = torch.tensor(edge_weight, dtype=torch.float32).view(-1, 1)
        return uu_graph


class TrainDataset(data.Dataset):
    def __init__(self, coomat):
        coomat = coomat.tocoo()
        self.rows = coomat.row
        self.cols = coomat.col
        self.dokmat = coomat.todok()
        self.negs = np.zeros(len(self.rows), dtype=np.int32)

    def negative_sampling(self, num_items):
        for idx in range(len(self.rows)):
            user = self.rows[idx]
            while True:
                neg_item = np.random.randint(num_items)
                if (user, neg_item) not in self.dokmat:
                    break
            self.negs[idx] = neg_item

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return self.rows[idx], self.cols[idx], self.negs[idx]


class EvalDataset(data.Dataset):
    def __init__(self, coomat, mask_mat):
        coomat = coomat.tocoo()
        self.csrmat = (mask_mat.tocsr() != 0) * 1.0
        test_locations = [None] * coomat.shape[0]
        test_users = set()

        for user, item in zip(coomat.row, coomat.col):
            if test_locations[user] is None:
                test_locations[user] = []
            test_locations[user].append(int(item))
            test_users.add(int(user))

        self.tstUsrs = np.array(sorted(test_users), dtype=np.int64)
        self.tstLocs = test_locations

    def __len__(self):
        return len(self.tstUsrs)

    def __getitem__(self, idx):
        user = self.tstUsrs[idx]
        return user, np.reshape(self.csrmat[user].toarray(), [-1])
