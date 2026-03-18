import argparse
import copy
import getpass
import hashlib
import json
import os
import random
import shutil
import time
import uuid

import numpy as np
import torch
from torchvision import transforms
import torch.nn as nn
from PIL import Image
import matplotlib.pyplot as plt


from domainbed import datasets
from domainbed import hparams_registry
from domainbed import algorithms
from domainbed.lib import misc
from domainbed import command_launchers
from domainbed import networks

import tqdm
import shlex


# turn into normalized image tensor
def process_image(image1):
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return preprocess(image1)

# read image
def read_image(image_path):
    # input: image_path the path for single image
    # output: image tensor
    image1 = Image.open(image_path)
    image2 = Image.open(image_path)
    image1 = process_image(image1)

    return image1,image2

# load model
def get_model(algorithm = "PTG", dataset = "PACS", test_env = [0]):
    # output: dic{"prior":model, "posterior0":model,"posterior1":model,"posterior2":model,"posterior3":model}

    hparams = hparams_registry.default_hparams(algorithm, dataset)

    output = {}

    if algorithm == "PTG":

        prior_dir = os.path.join('./prior_dicts', 'ERM_Bayesian', dataset, str(test_env))
        posterior_dir = os.path.join('./prior_dicts', algorithm, dataset, str(test_env))
        prior_featurizer = networks.Featurizer_Bayesian((3,224,224),hparams)
        prior_featurizer.load_state_dict(torch.load(os.path.join(prior_dir, 'featurizer_dict.pkl')))
        prior_classifier = networks.Classifier(prior_featurizer.n_outputs,7)
        prior_classifier.load_state_dict(torch.load(os.path.join(prior_dir, 'classifier_dict.pkl')))

        prior = nn.Sequential(prior_featurizer, prior_classifier)
        output["prior"] = prior

        posterior_dir = os.path.join('./prior_dicts', algorithm, dataset, str(test_env))
        PTG_model = torch.load(os.path.join(posterior_dir, 'whole_model.pkl'))
        posterior0 = nn.Sequential(PTG_model.featurizers[0], PTG_model.classifier)
        posterior1 = nn.Sequential(PTG_model.featurizers[1], PTG_model.classifier)
        posterior2 = nn.Sequential(PTG_model.featurizers[2], PTG_model.classifier)
        posterior3 = nn.Sequential(PTG_model.featurizers[3], PTG_model.classifier)
        output["posterior0"] = posterior0
        output["posterior1"] = posterior1
        output["posterior2"] = posterior2
        output["posterior3"] = posterior3

    elif algorithm == "PTG_sim":

        prior_dir = os.path.join('./prior_dicts', 'ERM', dataset, str(test_env))
        posterior_dir = os.path.join('./prior_dicts', algorithm, dataset, str(test_env))
        prior_featurizer = networks.Featurizer((3,224,224),hparams)
        prior_featurizer.load_state_dict(torch.load(os.path.join(prior_dir, 'featurizer_dict.pkl')))
        prior_classifier = networks.Classifier(prior_featurizer.n_outputs,7)
        prior_classifier.load_state_dict(torch.load(os.path.join(prior_dir, 'classifier_dict.pkl')))

        prior = nn.Sequential(prior_featurizer, prior_classifier)
        output["prior"] = prior

        posterior_dir = os.path.join('./prior_dicts', algorithm, dataset, str(test_env))
        PTG_model = torch.load(os.path.join(posterior_dir, 'whole_model.pkl'))
        posterior0 = nn.Sequential(PTG_model.featurizers[0], PTG_model.classifier)
        posterior1 = nn.Sequential(PTG_model.featurizers[1], PTG_model.classifier)
        posterior2 = nn.Sequential(PTG_model.featurizers[2], PTG_model.classifier)
        posterior3 = nn.Sequential(PTG_model.featurizers[3], PTG_model.classifier)
        output["posterior0"] = posterior0
        output["posterior1"] = posterior1
        output["posterior2"] = posterior2
        output["posterior3"] = posterior3

    else:
        raise ValueError("algorithm not found")
    
    return output


# get grad on imput

class Smooth(nn.Module): # smooth conv, better visualizaiton for hotmap
    def __init__(self):
        super(Smooth, self).__init__()
        self.conv = nn.Conv2d(1, 1, kernel_size=4, padding=1, bias=False)
        self.conv.weight.data.fill_(1/16)

    def forward(self, x):
        return self.conv(x)

def get_grad_on_input(model, image1, sample_time = 5, smooth = True, resize = True):
    # input: model the model for grad
    #        input the input tensor
    # output: grad tensor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image1 = image1.unsqueeze(0).to(device)
    image1.requires_grad_()
    model = model.to(device)
    model.eval()
    scores_list = []
    for i in range(sample_time):
        scores = model(image1)
        # scores = nn.Softmax(dim=1)(scores) # seems not good for visualization
        scores_list.append(scores)
    scores = torch.mean(torch.stack(scores_list), dim=0)
    score_max_index = scores.argmax()
    score_max = scores[0, score_max_index]
    score_max.backward()
    saliency, _ = torch.max(image1.grad.data.abs(), dim=1)
    if smooth:
        smooth_model = Smooth().to(device)
        saliency = smooth_model(saliency)
    saliency =saliency.squeeze()
    if resize:
        k1 = int(0.65 * saliency.numel())
        k2 = int(0.8 * saliency.numel())
        p_value1, _ = torch.kthvalue(saliency.flatten(), k1)
        p_value2, _ = torch.kthvalue(saliency.flatten(), k1)
        saliency[saliency>p_value1 ] = saliency[saliency>p_value1]*5
        saliency[saliency>p_value2] = saliency[saliency>p_value2]*50
    return saliency.cpu().detach().numpy()


# save hotmap
def save_single_hotmap(grad_map, original_image, cmap,model_name,image_name,category_name, patha="./visualization/pic",alpha=0.5):
    # input: hotmap the hotmap tensor
    #        path the path for save
    #        model_name,category_name, image_name ,alpha for transparency
    # no output, save image for only one model
    plt.imshow(original_image)
    plt.imshow(grad_map, cmap=cmap ,alpha=alpha)
    plt.axis('off')
    folder_name  = category_name +'/' + image_name
    folder_path = os.path.join(patha,folder_name)
    if not os.path.exists(folder_path):
        # 如果不存在，则创建文件夹
        os.makedirs(folder_path)
    save_path = os.path.join(folder_path,"{}.png".format(model_name))
    # 加 bbox_inches='tight',pad_inches = 0 可去白边
    plt.savefig(save_path,dpi=100,bbox_inches='tight',pad_inches = 0)

    return None

# sweep hotmap visualization
def show_hotmap(grad_map, original_image, cmap,t,i,alpha=0.5):
    # input: hotmap the hotmap tensor
    #        path the path for save
    #        model_name,category_name, image_name ,alpha for transparency
    # no output, save image for only one model
    plt.subplot(1,t,i+1)
    plt.imshow(original_image)
    plt.imshow(grad_map, cmap=cmap ,alpha=alpha)
    plt.axis('off')

    return None

def save_total_fig(image_name,category_name, patha="./visualization/pic"):
    folder_name  = category_name
    folder_path = os.path.join(patha,folder_name)
    if not os.path.exists(folder_path):
        # 如果不存在，则创建文件夹
        os.makedirs(folder_path)
    save_path = os.path.join(folder_path,f"{image_name}_total.png")
    plt.savefig(save_path,bbox_inches='tight',pad_inches = 0)




# sweep hotmap visualization
def sweep_visualization(model_dic, env,cmap = "jet",save_path= "./visualization/pic",image_path='./data_domainbed/PACS'):
    # model_dic,env,type
    # save every image
    t = len(model_dic) # 布置图画
    env_path = os.path.join(image_path,env) # 找到对应的环境
    # 开始遍历
    for category_folder in os.listdir(env_path): # 找到类别文件夹
        category_path = os.path.join(env_path, category_folder)
        for image_file in os.listdir(category_path): # 找到图片路径
            for i,name in enumerate(model_dic): # 保存单张图
                model = model_dic[name]
                image_path = os.path.join(category_path, image_file)
                img1,img2 = read_image(image_path)
                grad_map = get_grad_on_input(model,img1)
                save_single_hotmap(grad_map,img2,cmap,name,image_file,category_folder,save_path)
            plt.clf()

            for i,name in enumerate(model_dic): # 保存连续图
                model = model_dic[name]
                image_path = os.path.join(category_path, image_file)
                img1,img2 = read_image(image_path)
                grad_map = get_grad_on_input(model,img1)
                show_hotmap(grad_map,img2,cmap,t,i)
            save_total_fig(image_file,category_folder,save_path) 
            plt.clf()  

    print(f"visualization sweep for {env} is done")




if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--algorithm', type=str, default='PTG_sim')
    parser.add_argument('--dataset', type=str, default='PACS')
    parser.add_argument('--test_envs', type=int, nargs='+', default=[0])
    parser.add_argument('--cmap', type=str, default='jet')
    args = parser.parse_args()

    # image = torch.randn(3,224,224)
    # model_dict = get_model(algorithm = "PTG_sim", dataset = "PACS", test_env = [0])
    # get_grad_on_input(model_dict["prior"], image)
    # print('done')

    ENVIRONMENTS = ["art_painting", "cartoon", "photo", "sketch"]
    env = ENVIRONMENTS[args.test_envs[0]]

    model_dict = get_model(algorithm = args.algorithm, dataset = args.dataset, test_env = args.test_envs)
    for i in model_dict: print(i)
    sweep_visualization(model_dict, env, cmap = args.cmap, save_path = f"./visualization/pic/{args.dataset}/{args.algorithm}/{env}")

