import torch
import scipy.sparse as sp
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
import os
import math

from torch.nn import Parameter
from sklearn import preprocessing
from sklearn.neighbors import kneighbors_graph


from utils import *
import layers
class GCN(nn.Module):
    def __init__(self, nlayers, n_input, n_hid, n_output, droprate, enable_bias):
        super(GCN, self).__init__()
        self.graph_convs = nn.ModuleList()
        self.K = nlayers
        if nlayers >= 2:
            self.graph_convs.append(layers.GraphConv(in_features=n_input, out_features=n_hid, bias=enable_bias))
            for k in range(1, nlayers-1):
                self.graph_convs.append(layers.GraphConv(in_features=n_hid, out_features=n_hid, bias=enable_bias))
            self.graph_convs.append(layers.GraphConv(in_features=n_hid, out_features=n_output, bias=enable_bias))
        else:
            self.graph_convs.append(layers.GraphConv(in_features=n_input, out_features=n_output, bias=enable_bias))
        self.tanh = nn.Tanh()
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.dropout = nn.Dropout(p=droprate)
        self.log_softmax = nn.LogSoftmax(dim=1)

    def forward(self, x, filter):
        if self.K >= 2:
            for k in range(self.K-1):
                x = self.graph_convs[k](x, filter)
                x = self.relu(x)
                x = self.dropout(x)
            x = self.graph_convs[-1](x, filter)
        else:
            x = self.graph_convs[0](x, filter)
        y_pred = self.log_softmax(x)

        return x, y_pred

class GCN_Classifier(nn.Module):
    def __init__(self, ninput, nclass, dropout):
        super(GCN_Classifier, self).__init__()

        self.mlp = nn.Linear(ninput, nclass)
        self.dropout = dropout

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.mlp.weight, std=0.05)

    def forward(self, x):
        x = F.dropout(x, self.dropout, training=self.training)
        x = self.mlp(x)

        return x
class GCL(nn.Module):
    def __init__(self, device, nlayers, n_input, n_hid, n_output, droprate, sparse, batch_size, enable_bias):
    #def __init__(self, device, args, feature, n_input, n_hid, n_output, batch_size):
        super(GCL, self).__init__()

        #基于GCN学习节点表示
        self.embed1 = GCN(nlayers, n_input, n_hid, n_output, droprate, enable_bias)
        self.embed2 = GCN(nlayers, n_input, n_hid, n_output, droprate, enable_bias)
        #self.embed1 = LightGCN(args, feature, n_input)#lightGCN
        #self.embed2 = LightGCN(args, feature, n_input)#lightGCN
        self.linear = nn.Linear(n_hid, n_output)
        self.log_softmax = nn.LogSoftmax(dim=1)
        self.softmax = nn.Softmax(dim=1)

        self.batch_size = batch_size
        self.device = device

        self.w_pi_1 = nn.Linear(n_hid // 2, n_hid // 2, bias=True)
        self.w_pi_2 = nn.Linear(n_hid // 2, n_hid // 2, bias=True)
        self.w_c_z = nn.Linear(n_hid // 2, n_hid // 2, bias=True)
        self.u_j_z = nn.Linear(n_hid // 2, n_hid // 2, bias=True)
        self.w_c_r = nn.Linear(n_hid // 2, n_hid // 2, bias=True)
        self.u_j_r = nn.Linear(n_hid // 2, n_hid // 2, bias=True)
        self.w_p = nn.Linear(n_hid // 2, n_hid // 2, bias=True)
        self.u_p = nn.Linear(n_hid // 2, n_hid // 2, bias=True)
        self.w_i = nn.Linear(n_hid // 2, n_hid // 2, bias=True)
        self.u_i = nn.Linear(n_hid // 2, n_hid // 2, bias=True)

        nn.init.xavier_normal_(self.linear.weight.data)

    def forward(self, x1, a1, x2, a2, idx_train):
        emb1, _ = self.embed1(x1, a1)
        emb2, _ = self.embed2(x2, a2)
        i_pre, p_pre = self.generate_sess_emb(self, emb1,emb2)
        #获取对比损失

        loss = self.batch_nce_loss(emb1, emb2, idx_train)

        return loss,i_pre, p_pre


    def get_emb(self, x, a1):
        emb1, y1 = self.embed1(x, a1)
        #emb2, y2 = self.embed2(x, a2)
        #emb1 = self.embed1(a1)
        #emb2 = self.embed1(a2)
        #emb = 0.3 * emb1 + 0.7 * emb2
        return  emb1

    def get_emb2(self, x, a2):
        emb2, y2 = self.embed2(x, a2)

        return emb2

    def generate_sess_emb(self, s_emb,t_emb):
        # Co-guided Learning
        m_c = torch.tanh(self.w_pi_1(s_emb * t_emb))
        m_j = torch.tanh(self.w_pi_2(s_emb + t_emb))

        r_i = torch.sigmoid(self.w_c_z(m_c) + self.u_j_z(m_j))
        r_p = torch.sigmoid(self.w_c_r(m_c) + self.u_j_r(m_j))

        m_p = torch.tanh(self.w_p(s_emb * r_p) + self.u_p((1 - r_p) * t_emb))
        m_i = torch.tanh(self.w_i(t_emb * r_i) + self.u_i((1 - r_i) * s_emb))

        # enriching the semantics of price and interest preferences
        p_pre = (s_emb + m_i )* m_p
        i_pre = (t_emb + m_p) * m_i
        return i_pre, p_pre
    #获取对比学习的正负样本
    def set_mask_knn(self, X, k, dataset, metric='cosine'):
        if k != 0:
            path = '../data/knn/{}'.format(dataset)
            if not os.path.exists(path):
                os.makedirs(path)
            file_name = path + '/{}_{}.npz'.format(dataset, k)
            if os.path.exists(file_name):
                knn = sp.load_npz(file_name)
                # print('Load exist knn graph.')
            else:
                print('Computing knn graph...')
                knn = kneighbors_graph(X, k, metric=metric)
                sp.save_npz(file_name, knn)
                print('Done. The knn graph is saved as: {}.'.format(file_name))
            knn = torch.tensor(knn.toarray()) + torch.eye(X.shape[0])
        else:
            knn = torch.eye(X.shape[0])
        self.pos_mask = knn
        self.neg_mask = 1 - self.pos_mask

    def batch_nce_loss(self, z1, z2, idx_train, temperature=0.2, pos_mask=None, neg_mask=None):
        if pos_mask is None and neg_mask is None:
            pos_mask = self.pos_mask
            neg_mask = self.neg_mask

        nnodes = z1.shape[0]
        if (self.batch_size == 0) or (self.batch_size > nnodes):
            loss_0 = self.infonce(z1[idx_train], z2[idx_train], pos_mask[idx_train][:, idx_train], neg_mask[idx_train][:, idx_train], temperature)
            loss_1 = self.infonce(z2[idx_train], z1[idx_train], pos_mask[idx_train][:, idx_train], neg_mask[idx_train][:, idx_train], temperature)
            loss = (loss_0 + loss_1) / 2.0
        else:
            node_idxs = list(range(nnodes))
            random.shuffle(node_idxs)
            batches = split_batch(node_idxs, self.batch_size)

            loss = 0
            for b in batches:
                weight = len(b) / nnodes
                loss_0 = self.infonce(z1[b], z2[b], pos_mask[:, b][b, :], neg_mask[:, b][b, :], temperature)
                loss_1 = self.infonce(z2[b], z1[b], pos_mask[:, b][b, :], neg_mask[:, b][b, :], temperature)
                loss += (loss_0 + loss_1) / 2.0 * weight
        return loss

    def infonce(self, anchor, sample, pos_mask, neg_mask, tau):
        pos_mask = pos_mask.to(self.device)
        neg_mask = neg_mask.to(self.device)
        sim = self.similarity(anchor, sample) / tau
        exp_sim = torch.exp(sim) * neg_mask
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True))
        loss = log_prob * pos_mask
        loss = loss.sum(dim=1) / pos_mask.sum(dim=1)
        return -loss.mean()

    def similarity(self, h1: torch.Tensor, h2: torch.Tensor):
        h1 = F.normalize(h1)
        h2 = F.normalize(h2)
        return torch.mm(h1, h2.t())
        #return h1 @ h2.t()

class LightGCN(nn.Module):
    def __init__(self, config, feature, n_input):
        super(LightGCN, self).__init__()
        self.config = config
        self.num_users = n_input

        self.__init_weight(feature)

    def __init_weight(self, feature):

        self.num_users = self.config.n_nodes
        self.latent_dim = self.config.n_hid
        self.n_layers = self.config.nlayers
        self.keep_prob = self.config.droprate
        self.A_split = self.config.A_split
        self.embedding_user = torch.nn.Embedding(
            num_embeddings=self.num_users, embedding_dim=self.latent_dim)
        self.embedding_user.weight.data.copy_(feature)
        print('use pretarined data')
        self.f = nn.Sigmoid()
        print("lgn is already to go(dropout:{self.config.droprate})")

        # print("save_txt")

    def __dropout_x(self, x, keep_prob):
        size = x.size()
        index = x.indices().t()
        values = x.values()
        random_index = torch.rand(len(values)) + keep_prob
        random_index = random_index.int().bool()
        index = index[random_index]
        values = values[random_index] / keep_prob
        g = torch.sparse.FloatTensor(index.t(), values, size)
        return g

    def __dropout(self, keep_prob, Graph):
        if self.A_split:
            graph = []
            for g in Graph:
                graph.append(self.__dropout_x(g, keep_prob))
        else:
            graph = self.__dropout_x(Graph, keep_prob)
        return graph

    def computer(self, g):

        # propagate methods for lightGCN
        users_emb = self.embedding_user.weight
        embs = [users_emb]
        if self.config.droprate:
            if self.training:
                print("droping")
                g_droped = self.__dropout(self.keep_prob, g)
            else:
                g_droped = g
        else:
            g_droped = g

        for layer in range(self.n_layers):
            if self.A_split:
                temp_emb = []
                for f in range(len(g_droped)):
                    temp_emb.append(torch.sparse.mm(g_droped[f], users_emb))
                side_emb = torch.cat(temp_emb, dim=0)
                all_emb = side_emb
            else:
                users_emb = users_emb.float()
                all_emb = torch.sparse.mm(g_droped, users_emb)
            embs.append(all_emb)
        embs = torch.stack(embs, dim=1)
        # print(embs.size())
        # 计算每个用户和物品的嵌入向量，它是通过对 embs 张量的第一个维度（不同层的嵌入）进行均值池化得到的。
        light_out = torch.mean(embs, dim=1)
        return light_out, embs

    def forward(self, g):
        # compute embedding
        all_users, embs = self.computer(g)
        return all_users

# class CoHHN(nn.Module):
#     # def __init__(self, adjacency, adjacency_pv, adjacency_vp,adjacency_pc,adjacency_cp,adjacency_cv,adjacency_vc, n_node, n_price, n_category, lr, layers, l2, beta, dataset, num_heads=4, emb_size=100, batch_size=0):
#     def __init__(self, n_node, n_price, n_category=7, lr=0.01, layers=2, l2=1e-5, beta=0.01, num_heads=4, emb_size=128, batch_size=0):
#         super(CoHHN, self).__init__()
#         self.emb_size = emb_size
#         self.batch_size = batch_size
#         self.n_node = n_node
#         self.n_price = n_price
#         self.n_category = n_category
#         self.L2 = l2
#         self.lr = lr
#         self.layers = layers
#         self.beta = beta
#         #
#         # self.adjacency = adjacency
#         # self.adjacency_pv = adjacency_pv
#         # self.adjacency_vp = adjacency_vp
#         # self.adjacency_pc = adjacency_pc
#         # self.adjacency_cp = adjacency_cp
#         # self.adjacency_cv = adjacency_cv
#         # self.adjacency_vc = adjacency_vc
#         #
#         #
#         # self.embedding = nn.Embedding(self.n_node, self.emb_size)
#         # self.price_embedding = nn.Embedding(self.n_price, self.emb_size)
#         # self.category_embedding = nn.Embedding(self.n_category, self.emb_size)
#         #
#         #
#         # self.pos_embedding = nn.Embedding(2000, self.emb_size)
#         # self.HyperGraph = HyperConv(self.layers, dataset,self.emb_size, self.n_node, self.n_price, self.n_category)
#         #
#         # self.w_1 = nn.Linear(self.emb_size*2, self.emb_size)
#         # self.w_2 = nn.Linear(self.emb_size, 1)
#         # self.glu1 = nn.Linear(self.emb_size, self.emb_size)
#         # self.glu2 = nn.Linear(self.emb_size, self.emb_size, bias=False)
#         #
#         # # self_attention
#         # if emb_size % num_heads != 0:
#         #     raise ValueError(
#         #         "The hidden size (%d) is not a multiple of the number of attention "
#         #         "heads (%d)" % (emb_size, num_heads))
#         # # parameters setting
#         # self.num_heads = num_heads  # 4
#         # self.attention_head_size = int(emb_size / num_heads)  # 16  the dimension of attention head
#         # self.all_head_size = int(self.num_heads * self.attention_head_size)
#         # # query, key, value
#         # self.query = nn.Linear(self.emb_size , self.emb_size )  # 128, 128
#         # self.key = nn.Linear(self.emb_size , self.emb_size )
#         # self.value = nn.Linear(self.emb_size , self.emb_size )
#
#         # co-guided networks
#         # self.w_p_z = nn.Linear(self.emb_size, self.emb_size, bias=True)
#         # self.w_p_r = nn.Linear(self.emb_size, self.emb_size, bias=True)
#         # self.w_p = nn.Linear(self.emb_size, self.emb_size, bias=True)
#         #
#         # self.u_i_z = nn.Linear(self.emb_size, self.emb_size, bias=True)
#         # self.u_i_r = nn.Linear(self.emb_size, self.emb_size, bias=True)
#         # self.u_i = nn.Linear(self.emb_size, self.emb_size, bias=True)
#
#         # gate5 & gate6
#         self.w_pi_1 = nn.Linear(self.emb_size, self.emb_size, bias=True)
#         self.w_pi_2 = nn.Linear(self.emb_size, self.emb_size, bias=True)
#         self.w_c_z = nn.Linear(self.emb_size, self.emb_size, bias=True)
#         self.u_j_z = nn.Linear(self.emb_size, self.emb_size, bias=True)
#         self.w_c_r = nn.Linear(self.emb_size, self.emb_size, bias=True)
#         self.u_j_r = nn.Linear(self.emb_size, self.emb_size, bias=True)
#         self.w_p = nn.Linear(self.emb_size, self.emb_size, bias=True)
#         self.u_p = nn.Linear(self.emb_size, self.emb_size, bias=True)
#         self.w_i = nn.Linear(self.emb_size, self.emb_size, bias=True)
#         self.u_i = nn.Linear(self.emb_size, self.emb_size, bias=True)
#
#
#
#         # self.mlp_m_p_1 =  nn.Linear(self.emb_size*2, self.emb_size, bias=True)
#         # self.mlp_m_i_1 = nn.Linear(self.emb_size * 2, self.emb_size, bias=True)
#         #
#         # self.mlp_m_p_2 = nn.Linear(self.emb_size, self.emb_size, bias=True)
#         # self.mlp_m_i_2 = nn.Linear(self.emb_size, self.emb_size, bias=True)
#         #
#         # self.dropout = nn.Dropout(0.2)
#         # self.emb_dropout = nn.Dropout(0.25)
#         #
#         # self.dropout1 = nn.Dropout(0.1)
#         # self.dropout3 = nn.Dropout(0.3)
#         # self.dropout5 = nn.Dropout(0.5)
#         # self.dropout7 = nn.Dropout(0.7)
#         #
#         self.loss_function = nn.CrossEntropyLoss()
#         self.optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
#         self.init_parameters()
#
#     def init_parameters(self):
#         stdv = 1.0 / math.sqrt(self.emb_size)
#         for weight in self.parameters():
#             weight.data.uniform_(-stdv, stdv)
#
#     # def generate_sess_emb(self, item_embedding, price_embedding, session_item, price_seqs, session_len, reversed_sess_item, mask):
#     def generate_sess_emb(self, price_pre,interest_pre):
#         zeros = torch.cuda.FloatTensor(1, self.emb_size).fill_(0)
#         # zeros = torch.zeros(1, self.emb_size)  # for different GPU
#         mask = mask.float().unsqueeze(-1)
#
#         price_embedding = torch.cat([zeros, price_embedding], 0)
#         get_pri = lambda i: price_embedding[price_seqs[i]]
#         seq_pri = torch.cuda.FloatTensor(self.batch_size, list(price_seqs.shape)[1], self.emb_size).fill_(0)
#         # seq_h = torch.zeros(self.batch_size, list(reversed_sess_item.shape)[1], self.emb_size) # for different GPU
#         for i in torch.arange(price_seqs.shape[0]):
#             seq_pri[i] = get_pri(i)
#
#         # self-attention to get price preference
#         attention_mask = mask.permute(0,2,1).unsqueeze(1)  # [bs, 1, 1, seqlen]
#         attention_mask = (1.0 - attention_mask) * -10000.0
#
#         mixed_query_layer = self.query(seq_pri)  # [bs, seqlen, hid_size]
#         mixed_key_layer = self.key(seq_pri)  # [bs, seqlen, hid_size]
#         mixed_value_layer = self.value(seq_pri)  # [bs, seqlen, hid_size]
#
#         attention_head_size = int(self.emb_size / self.num_heads)
#         query_layer = self.transpose_for_scores(mixed_query_layer, attention_head_size)  # [bs, 8, seqlen, 16]
#         key_layer = self.transpose_for_scores(mixed_key_layer, attention_head_size)
#         value_layer = self.transpose_for_scores(mixed_value_layer, attention_head_size)  # [bs, 8, seqlen, 16]
#         # Take the dot product between "query" and "key" to get the raw attention scores.
#         attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
#         # [bs, 8, seqlen, 16]*[bs, 8, 16, seqlen]  ==> [bs, 8, seqlen, seqlen]
#         attention_scores = attention_scores / math.sqrt(attention_head_size)  # [bs, 8, seqlen, seqlen]
#         attention_scores = attention_scores + attention_mask
#         # add mask，set padding to -10000
#         attention_probs = nn.Softmax(dim=-1)(attention_scores)  # [bs, 8, seqlen, seqlen]
#         # This is actually dropping out entire tokens to attend to, which might
#         # seem a bit unusual, but is taken from the original Transformer paper.
#         attention_probs = self.dropout(attention_probs)
#
#         # [bs, 8, seqlen, seqlen]*[bs, 8, seqlen, 16] = [bs, 8, seqlen, 16]
#         context_layer = torch.matmul(attention_probs, value_layer)  # [bs, 8, seqlen, 16]
#         context_layer = context_layer.permute(0, 2, 1, 3).contiguous()  # [bs, seqlen, 8, 16]
#         new_context_layer_shape = context_layer.size()[:-2] + (self.emb_size,)  # [bs, seqlen, 128]
#         sa_result = context_layer.view(*new_context_layer_shape)
#         item_pos = torch.tensor(range(1, seq_pri.size()[1] + 1), device='cuda')
#         item_pos = item_pos.unsqueeze(0).expand_as(price_seqs)
#
#         item_pos = item_pos * mask.squeeze(2)
#         item_last_num = torch.max(item_pos, 1)[0].unsqueeze(1).expand_as(item_pos)
#         last_pos_t = torch.where(item_pos - item_last_num >= 0, torch.tensor([1.0], device='cuda'),
#                                  torch.tensor([0.0], device='cuda'))
#         last_interest = last_pos_t.unsqueeze(2).expand_as(sa_result) * sa_result
#         price_pre = torch.sum(last_interest, 1)
#
#         item_embedding = torch.cat([zeros, item_embedding], 0)
#         get = lambda i: item_embedding[reversed_sess_item[i]]
#         seq_h = torch.cuda.FloatTensor(self.batch_size, list(reversed_sess_item.shape)[1], self.emb_size).fill_(0)
#
#         for i in torch.arange(session_item.shape[0]):
#             seq_h[i] = get(i)
#         hs = torch.div(torch.sum(seq_h, 1), session_len)
#
#         len = seq_h.shape[1]
#         pos_emb = self.pos_embedding.weight[:len]
#         pos_emb = pos_emb.unsqueeze(0).repeat(self.batch_size, 1, 1)
#
#         hs = hs.unsqueeze(-2).repeat(1, len, 1)
#         nh = self.w_1(torch.cat([pos_emb, seq_h], -1))
#         nh = torch.tanh(nh)
#         nh = torch.sigmoid(self.glu1(nh) + self.glu2(hs))
#         beta = self.w_2(nh)
#         beta = beta * mask
#         interest_pre = torch.sum(beta * seq_h, 1)
#
#         # Co-guided Learning
#         m_c = torch.tanh(self.w_pi_1(price_pre * interest_pre))
#         m_j = torch.tanh(self.w_pi_2(price_pre + interest_pre))
#
#         r_i = torch.sigmoid(self.w_c_z(m_c) + self.u_j_z(m_j))
#         r_p = torch.sigmoid(self.w_c_r(m_c) + self.u_j_r(m_j))
#
#         m_p = torch.tanh(self.w_p(price_pre * r_p) + self.u_p((1 - r_p) * interest_pre))
#         m_i = torch.tanh(self.w_i(interest_pre * r_i) + self.u_i((1 - r_i) * price_pre))
#
#         # enriching the semantics of price and interest preferences
#         p_pre = (price_pre + m_i )* m_p
#         i_pre = (interest_pre + m_p) * m_i
#         return i_pre, p_pre
