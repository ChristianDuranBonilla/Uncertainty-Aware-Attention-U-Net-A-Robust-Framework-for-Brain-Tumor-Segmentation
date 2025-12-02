import torch
import torch.nn as nn

class AttentionBlock(nn.Module):
    """
    Attention mechanism to focus on relevant spatial features (tumors)
    and suppress irrelevant regions (background).
    """
    def __init__(self, F_g, F_l, F_int):
        super(AttentionBlock, self).__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi

class ConvBlock(nn.Module):
    """ Standard double convolution block with Batch Norm and ReLU. """
    def __init__(self, ch_in, ch_out):
        super(ConvBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(ch_in, ch_out, kernel_size=3, padding=1),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch_out, ch_out, kernel_size=3, padding=1),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)

class AttU_Net(nn.Module):
    def __init__(self, img_ch=3, output_ch=1):
        super(AttU_Net, self).__init__()

        # Encoder
        self.Maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.Conv1 = ConvBlock(img_ch, 64)
        self.Conv2 = ConvBlock(64, 128)
        self.Conv3 = ConvBlock(128, 256)
        self.Conv4 = ConvBlock(256, 512)
        self.Conv5 = ConvBlock(512, 1024)

        # Decoder with Attention
        self.Up5 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.Att5 = AttentionBlock(F_g=1024, F_l=512, F_int=256)
        self.Up_conv5 = ConvBlock(1536, 512)

        self.Up4 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.Att4 = AttentionBlock(F_g=512, F_l=256, F_int=128)
        self.Up_conv4 = ConvBlock(768, 256)

        self.Up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.Att3 = AttentionBlock(F_g=256, F_l=128, F_int=64)
        self.Up_conv3 = ConvBlock(384, 128)

        self.Up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.Att2 = AttentionBlock(F_g=128, F_l=64, F_int=32)
        self.Up_conv2 = ConvBlock(192, 64)

        self.Conv_1x1 = nn.Conv2d(64, output_ch, kernel_size=1, stride=1, padding=0)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Encoder path
        x1 = self.Conv1(x)
        x2 = self.Maxpool(x1)
        x3 = self.Conv2(x2)
        x4 = self.Maxpool(x3)
        x5 = self.Conv3(x4)
        x6 = self.Maxpool(x5)
        x7 = self.Conv4(x6)
        x8 = self.Maxpool(x7)
        x9 = self.Conv5(x8)

        # Decoder path with Attention Gates
        d5 = self.Up5(x9)
        x7_att = self.Att5(g=d5, x=x7) 
        d5 = torch.cat((x7_att, d5), dim=1)
        d5 = self.Up_conv5(d5)

        d4 = self.Up4(d5)
        x5_att = self.Att4(g=d4, x=x5)
        d4 = torch.cat((x5_att, d4), dim=1)
        d4 = self.Up_conv4(d4)

        d3 = self.Up3(d4)
        x3_att = self.Att3(g=d3, x=x3)
        d3 = torch.cat((x3_att, d3), dim=1)
        d3 = self.Up_conv3(d3)

        d2 = self.Up2(d3)
        x1_att = self.Att2(g=d2, x=x1)
        d2 = torch.cat((x1_att, d2), dim=1)
        d2 = self.Up_conv2(d2)

        return self.sigmoid(self.Conv_1x1(d2))