import numpy as np
import torch

from sklearn.model_selection import train_test_split
from sklearn import preprocessing
import torch.nn.functional as F

topk = 3

#通过余弦相似构建相似图和不相似图返回带权邻接矩阵
def construt_graph(features, labels, nnodes):

    #dist = cosine_similarity(features)
    #计算节点间相似性
    dist = F.cosine_similarity(features.detach().unsqueeze(1), features.detach().unsqueeze(0), dim=-1)#表示相似度矩阵
    #print(dist)
    #weights_lp, weights_hp = torch.zeros((nnodes, nnodes)), torch.zeros((nnodes, nnodes))
    weights_lp = torch.zeros(nnodes, nnodes)
    idx_hm, idx_ht = [], []
    #获取前K个相似节点下标
    k1 = 11 #相似度
    for i in range(dist.shape[0]):
        idx = np.argpartition(dist[i, :], -(k1 + 1))[-(k1 + 1):]#存储每个节点与它最相似的3个节点的下标以及它本身相似的下标
        idx_hm.append(idx)
    #print(idx_hm)
    counter_hm = 0
    edges_hm = 0
    #计算相似图的异质性并给邻接矩阵赋值
    for i, v in enumerate(idx_hm):
        for Nv in v:
            if Nv == i:#如果刚好是与自身节点的相似度则跳过，判断下一个
                pass
            else:
                weights_lp[i][Nv] = dist[i][Nv]
                if weights_lp[Nv][i] == 0:
                    edges_hm += 1#统计总的边数
                if weights_lp[Nv][i] == 0 and labels[Nv] != labels[i]:
                    counter_hm += 1  #统计相连节点标签一致的数量



    #计算节点K个不相似邻居
    # k2 = 3
    # for i in range(dist.shape[0]):
    #     idx = np.argpartition(dist[i, :], k2)[:k2]
    #     idx_ht.append(idx)
    #
    # counter_ht = 0
    # edges_ht = 0
    # for i, v in enumerate(idx_ht):
    #     for Nv in v:
    #         if Nv == i:
    #             pass
    #         else:
    #             weights_hp[i][Nv] = dist[i][Nv]
    #             if weights_hp[Nv][i] == 0:
    #                 edges_ht += 1
    #             if weights_hp[Nv][i] == 0 and labels[Nv] == labels[i]:
    #                 counter_ht += 1


    #ht_error = counter_ht / edges_ht#不相似图判断错误的概率
    hm_error = counter_hm /edges_hm#相似图判断错误的概率
   # print(edges_ht)
    print(edges_hm)
    #print(ht_error, hm_error)
    print(hm_error)


   # return weights_lp, weights_hp
    return weights_lp


#获取 验证集和测试集
def get_split(features, labels):
    #print(torch.unique(labels))
    n = len(torch.unique(labels))#共有7个标签,0-6
    labels = labels.unsqueeze(1)#将标签进行转置

    num_samples = features.shape[0]#节点的个数
    data = torch.cat((features, labels), dim=1)#将特征与标签合并，存储在data
    trains, tests = [], []
    dx_train, dx_test, dy_train, dy_test = [], [], [], []
    for j in range(10):
        indices_test, data_test = [], []
        for i in range(0, n):#0-6
            temp = data[data[:, -1] == i]#临时存储标签为i的数据
            X = temp[:, :-1]
            y = temp[:, -1]
            indices = np.arange(X.shape[0])#存储标签为i的节点下标
            np.random.shuffle(indices)#对序列进行随机打乱
            # 当设置shuffle=False时，会出现训练集和测试集重复数据，甚至测试集中重复数据次数更多
            X_train, X_test, y_train, y_test = train_test_split(X[indices], y[indices], test_size=0.6, random_state=42)#测试集大小为0.5
            data_test.append(X_test)#测试数据
            dy_train.append(y_train.unsqueeze(0))#转置
            dx_train.append(X_train.unsqueeze(0))
            dy_test.append(y_test.unsqueeze(0))
            dx_test.append(X_test.unsqueeze(0))

        data_test = torch.cat(data_test, dim=0)

        for j in range(len(data_test)):
            for i in range(num_samples):
                if i not in indices_test:
                    if all(features[i].eq(data_test[j])):#eq比较大小
                        indices_test.append(i)
                        break
        indices_train = torch.zeros(num_samples, dtype=torch.bool)  # torch.Size([n])
        indices_train.fill_(True)
        indices_train[indices_test] = False#除了测试集以外，其他的为验证集下标
        indices_train = np.where(indices_train)[0]
        indices_test = np.array(indices_test)

        indices_train = torch.tensor(indices_train)
        indices_test = torch.tensor(indices_test)

        trains.append(indices_train.unsqueeze(1))
        tests.append(indices_test.unsqueeze(1))
    train_mask_all = torch.cat(trains, 1)#所有的验证集下标，共十次,99行
    test_mask_all = torch.cat(tests, 1)#102行
    print(train_mask_all.shape)
    X_train_mask = torch.cat(dx_train, 1)
    y_train_mask = torch.cat(dy_train, 1)
    X_test_mask = torch.cat(dx_test, 1)
    y_test_mask = torch.cat(dy_test, 1)


    # np.save('./new/X_train_mask_32.npy', X_train_mask)
    # np.save('./new/y_train_mask_32.npy', y_train_mask)
    # np.save('./new/X_test_mask_32.npy', X_test_mask)
    # np.save('./new/y_test_mask_32.npy', y_test_mask)
    #
    # np.save('./new/train_mask_32.npy', train_mask_all)
    # np.save('./new/test_mask_32.npy', test_mask_all)

    np.save('./new/X_train_mask_325.npy', X_train_mask)
    np.save('./new/y_train_mask_325.npy', y_train_mask)
    np.save('./new/X_test_mask_325.npy', X_test_mask)
    np.save('./new/y_test_mask_325.npy', y_test_mask)

    np.save('./new/train_mask_325.npy', train_mask_all)
    np.save('./new/test_mask_325.npy', test_mask_all)
    # np.save('./new/X_train_mask3.npy', X_train_mask)
    # np.save('./new/y_train_mask3.npy', y_train_mask)
    # np.save('./new/X_test_mask3.npy', X_test_mask)
    # np.save('./new/y_test_mask3.npy', y_test_mask)
    #
    # np.save('./new/train_mask3.npy', train_mask_all)
    # np.save('./new/test_mask3.npy', test_mask_all)
    return train_mask_all, test_mask_all

def load_data():

    #data = np.loadtxt('./data/ieee.csv', dtype=float)

    data = np.loadtxt('./data/github.csv', dtype=float)
    #data = np.unique(data, axis=0)

    # np.savetxt('./data/github/github.txt', data, fmt='%.6f')


    feature = data[:, :-1]#表示数据的特征，是个矩阵
    print(feature.shape)
    #归一化
    # feature = np.where(feature != 0, np.log2(feature), 0)
    # feature = preprocessing.MinMaxScaler().fit_transform(feature)
    label = data[:, -1]#表示数据的标签,1-7
    #print(label)
    #label = torch.tensor(label-1)#存储为张量，并各-1,0-6
    label = torch.tensor(label-1)
    #print(label)
    #label = torch.where(label > 3, torch.tensor(0), torch.tensor(1))
    feature = torch.tensor(feature)#存储为张量
    [nnodes, n_feat] = feature.shape#表示节点的个数以及特征的数量
    #print(nnodes,n_feat)#201行，5列
    n_class = len(torch.unique(label))#表示标签有7个

    #weights_lp, weights_hp = construt_graph(feature, label, nnodes)#将lp和hp的结果进行存储
    weights_lp = construt_graph(feature, label, nnodes)
    #idx_train, idx_test = get_split(feature, label)
    #
    # idx_train = np.load('./new/train_mask_32.npy')
    # idx_test = np.load('./new/test_mask_32.npy')
    # idx_train = np.load('./new/train_mask_325.npy')
    # idx_test = np.load('./new/test_mask_325.npy')
    # idx_train = np.load('./new/train_mask2.npy')  #200各占50
    # idx_test = np.load('./new/test_mask2.npy')
    # idx_train = np.load('./new/train_mask.npy_52.npy') #2000各占50
    # idx_test = np.load('./new/test_mask.npy_52.npy')
    # idx_train = np.load('./new/new0.95/train_mask950.npy') #200测试95
    # idx_test = np.load('./new/new0.95/test_mask950.npy')
    # idx_train = np.load('./new/new0.8/train_mask80.npy')
    # idx_test = np.load('./new/new0.8/test_mask80.npy')
    # idx_train = np.load('./new/new0.25/train_mask25.npy')
    # idx_test = np.load('./new/new0.25/test_mask25.npy')
    # idx_train = np.load('./new/new0.8/train_mask8.npy')
    # idx_test = np.load('./new/new0.8/test_mask8.npy')
    # idx_train = np.load('./new/train_mask.npy_52.npy')
    # idx_test = np.load('./new/test_mask.npy_52.npy')
    idx_train = np.load('./new/new0.95/train_mask95.npy')
    idx_test = np.load('./new/new0.95/test_mask95.npy')
    idx_train = idx_train.reshape( -1,10)
    idx_test = idx_test.reshape(-1,10)
    idx_train = torch.tensor(idx_train)
    idx_test = torch.tensor(idx_test)

    #return feature, weights_lp, weights_hp, label, idx_train,  idx_test, n_feat, n_class#特征为5，标签为7
    return feature, weights_lp, label, idx_train,  idx_test, n_feat, n_class#特征为5，标签为7
