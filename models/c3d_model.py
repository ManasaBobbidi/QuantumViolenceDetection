import torch
import torch.nn as nn

class C3D(nn.Module):

    def __init__(self):

        super(C3D,self).__init__()

        self.conv1 = nn.Conv3d(3,64,3,padding=1)
        self.pool1 = nn.MaxPool3d((1,2,2))

        self.conv2 = nn.Conv3d(64,128,3,padding=1)
        self.pool2 = nn.MaxPool3d(2)

        self.conv3 = nn.Conv3d(128,256,3,padding=1)
        self.pool3 = nn.MaxPool3d(2)

        self.fc = nn.Linear(256*4*4*4,2)

    def forward(self,x):

        x = torch.relu(self.conv1(x))
        x = self.pool1(x)

        x = torch.relu(self.conv2(x))
        x = self.pool2(x)

        x = torch.relu(self.conv3(x))
        x = self.pool3(x)

        x = x.view(x.size(0),-1)

        x = self.fc(x)

        return x