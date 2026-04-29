import torch
import torch.nn as nn
import numpy as np
from model import *
from utils import *
import argparse
def main(args):
    data = np.loadtxt('./data/github.csv', dtype=float)
    feature = data[:, :-1]
    label = data[:, -1]
    [nnodes, n_feat] = feature.shape
    test_labels = torch.tensor(label-1)
    #label = torch.where(label > 3, torch.tensor(0), torch.tensor(1))
    test_data = torch.tensor(feature)
    if torch.cuda.is_available():
        device = torch.cuda.set_device(0)
    else:
        device = torch.device('cpu')
    # 加载保存的模型和分类器
    model = GCL(device, nlayers=args.nlayers, n_input=n_feat, n_hid=args.n_hid, n_output=int(args.n_hid/2),#n_class
                       droprate=args.droprate, sparse=args.sparse,batch_size=args.cl_batch_size,
                       enable_bias=args.enable_bias).to(device)

    classifier = GCN_Classifier(ninput=int(args.n_hid/2),  # 因为encoder1和encoder2的输出是64(args.embedding_dim = 64)
                                             nclass=len(torch.unique(label)), dropout=args.droprate).to(device)


    model.load_state_dict(torch.load('./model_save/DGA-200/best_model.pth'))
    model.eval()


    classifier.load_state_dict(torch.load('./model_save/classifier/DGA-200/best_model.pth'))
    classifier.eval()

    # 加载测试数据集




    # 定义损失函数
    criterion = nn.CrossEntropyLoss()

    # 前向传播
    with torch.no_grad():
        # 将测试数据输入模型
        model_output = model(test_data)

        # 将模型输出输入分类器
        classifier_output = classifier(model_output)

        # 计算损失和准确率
        loss = criterion(classifier_output, test_labels)
        _, predicted = torch.max(classifier_output, 1)
        accuracy = (predicted == test_labels).float().mean().item()

    print("Test Accuracy:", accuracy)
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # ESSENTIAL
    parser.add_argument('-ntrials', type=int, default=10)
    parser.add_argument('-eval_freq', type=int, default=20)#400
    parser.add_argument('-epochs', type=int, default=200)#400
    parser.add_argument('-lr_gcl', type=float, default=0.001)
    parser.add_argument('-lr_clas', type=float, default=0.001)
    parser.add_argument('-w_decay', type=float, default=0)
    parser.add_argument('-droprate', type=float, default=0.1)
    parser.add_argument('-sparse', type=int, default=1)
    parser.add_argument('-dataset', type=str, default='DGA-200')
    parser.add_argument('--enable_bias', type=bool, default=True, help='default as True')
    parser.add_argument('--A_split', type=bool, default=False, help='default as False')


    # GCN Module - Hyper-param
    parser.add_argument('-nlayers', type=int, default=2)
    parser.add_argument('-n_hid', type=int, default=256)#128
    parser.add_argument('-cl_batch_size', type=int, default=0)
    ############################################################################
    # parser.add_argument('-ntrials', type=int, default=10)
    # parser.add_argument('-eval_freq', type=int, default=20)#400
    # parser.add_argument('-epochs', type=int, default=600)#400
    # parser.add_argument('-lr_gcl', type=float, default=0.001)
    # parser.add_argument('-lr_clas', type=float, default=0.001)
    # parser.add_argument('-w_decay', type=float, default=0.0001)
    # parser.add_argument('-droprate', type=float, default=0.1)
    # parser.add_argument('-sparse', type=int, default=1)
    # parser.add_argument('-dataset', type=str, default='DGA-2000')
    # parser.add_argument('--enable_bias', type=bool, default=True, help='default as True')
    # parser.add_argument('--A_split', type=bool, default=False, help='default as False')
    #
    #
    # # GCN Module - Hyper-param
    # parser.add_argument('-nlayers', type=int, default=3)
    # parser.add_argument('-n_hid', type=int, default=256)#128
    # parser.add_argument('-cl_batch_size', type=int, default=0)

    args = parser.parse_args()

    print(args)
    main(args)
