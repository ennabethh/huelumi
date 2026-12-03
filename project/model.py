"""Physics-informed residual U-Net, input encoding and loss."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SIZE = 128
WALL_LOSS_24 = np.array([0.0, 3.0, 6.0, 18.0], np.float32)
DBM_MIN, DBM_MAX = -90.0, -30.0


# ---------- input / output encoding ----------
def make_input(material, router_xy, sigma=2.0):
    """material uint8 [H,W], router (x,y) -> float32 [3,H,W]
    ch0 wall attenuation (dB/18), ch1 Gaussian router blob, ch2 distance to router (normalised)."""
    H, W = material.shape
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    rx, ry = router_xy
    d2 = (xs - rx) ** 2 + (ys - ry) ** 2
    att = WALL_LOSS_24[material] / 18.0
    blob = np.exp(-d2 / (2 * sigma ** 2))
    dist = np.sqrt(d2) / (np.sqrt(2) * max(H, W))
    return np.stack([att, blob, dist]).astype(np.float32)


def dbm_to_target(dbm):
    return (dbm - DBM_MIN) / (DBM_MAX - DBM_MIN)           # -> [0, 1]


def target_to_dbm(t):
    return t * (DBM_MAX - DBM_MIN) + DBM_MIN


# ---------- network ----------
class ResBlock(nn.Module):
    """(Conv -> BN -> LeakyReLU) x2 with a residual shortcut."""
    def __init__(self, cin, cout):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.LeakyReLU(0.2, True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout))
        self.skip = nn.Identity() if cin == cout else nn.Conv2d(cin, cout, 1, bias=False)
        self.act = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        return self.act(self.body(x) + self.skip(x))


class Down(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.pool = nn.Conv2d(cin, cin, 3, stride=2, padding=1, bias=False)   # learned downsampling
        self.block = ResBlock(cin, cout)

    def forward(self, x):
        return self.block(self.pool(x))


class Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.block = ResBlock(cin + cskip, cout)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, skip], 1))       # skip connection keeps sharp walls


class WiFiUNet(nn.Module):
    def __init__(self, in_ch=3, base=16, depth=4):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth + 1)]   # 16,32,64,128,256
        self.stem = ResBlock(in_ch, ch[0])
        self.downs = nn.ModuleList(Down(ch[i], ch[i + 1]) for i in range(depth))
        self.mid = ResBlock(ch[-1], ch[-1])               # 8x8 bottleneck: global context
        self.ups = nn.ModuleList(Up(ch[i + 1], ch[i], ch[i]) for i in reversed(range(depth)))
        self.head = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        skips = [self.stem(x)]
        for d in self.downs:
            skips.append(d(skips[-1]))
        h = self.mid(skips.pop())
        for u in self.ups:
            h = u(h, skips.pop())
        return self.head(h)


# ---------- physics-informed loss ----------
class PhysicsLoss(nn.Module):
    """L1 pixel loss + Sobel gradient loss (keeps sharp drops behind concrete walls)."""
    def __init__(self, grad_weight=1.0):
        super().__init__()
        kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]) / 8.0
        self.register_buffer("k", torch.stack([kx, kx.T])[:, None])   # [2,1,3,3]
        self.w = grad_weight

    def grad(self, x):
        return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), self.k)

    def forward(self, pred, target):
        l1 = F.l1_loss(pred, target)
        g = F.l1_loss(self.grad(pred), self.grad(target))
        return l1 + self.w * g, l1.detach(), g.detach()


def load_model(path="wifi_unet.pth", device="cpu"):
    ck = torch.load(path, map_location=device)
    net = WiFiUNet(**ck.get("cfg", {})).to(device).eval()
    net.load_state_dict(ck["state_dict"])
    return net


@torch.no_grad()
def predict(net, material, router_xy, device="cpu"):
    x = torch.from_numpy(make_input(material, router_xy))[None].to(device)
    return target_to_dbm(net(x)[0, 0].clamp(0, 1)).cpu().numpy()
