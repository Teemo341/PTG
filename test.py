import torch
from domainbed import networks

featurizers = [networks.Featurizer_Bayesian((3,224,224), {'resnet18':False,'resnet_dropout':False}) for i in range(4)]

dict = featurizers[0].state_dict()
for i in dict:
    print(i)

classifier = networks.Classifier(
            34,
            34,False)
dict = classifier.state_dict()
for i in dict:
    print(i)