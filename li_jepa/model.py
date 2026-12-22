"""LI-JEPA for two LIBERO camera planes. State keys match the released EMA policy."""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

NUM_PLANS = 6
HORIZON = 10
HISTORY = 5
ACTION_DIM = 7
INTENT_DIM = 128
PARAMETERS = 542_595_574


def mlp(inputs: int, hidden: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(inputs, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, outputs)
    )


class Block(nn.Module):
    """Residual block used by the first three ResNet-18 stages."""

    def __init__(self, src: int, dst: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(src, dst, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(dst)
        self.conv2 = nn.Conv2d(dst, dst, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(dst)
        self.downsample = (
            nn.Identity()
            if src == dst
            else nn.Sequential(nn.Conv2d(src, dst, 1, stride, bias=False), nn.BatchNorm2d(dst))
        )

    def forward(self, x: Tensor) -> Tensor:
        y = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.downsample(x) + self.bn2(self.conv2(y)))


class Vision(nn.Module):
    """Shared trunk, one 8x8 token grid and 48 soft keypoints per camera."""

    def __init__(self, d: int):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = nn.Sequential(Block(64, 64), Block(64, 64))
        self.layer2 = nn.Sequential(Block(64, 128, 2), Block(128, 128))
        self.layer3 = nn.Sequential(Block(128, 256, 2), Block(256, 256))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]))
        self.key = nn.Conv2d(128, 48, 1)
        self.proj = nn.Sequential(nn.Linear(256, d), nn.LayerNorm(d))
        self.view = nn.Parameter(0.02 * torch.randn(1, 2, 1, d))
        grid = torch.linspace(-1, 1, 16)
        xy = torch.stack(torch.meshgrid(grid, grid, indexing="ij"), -1)
        self.register_buffer("xy", xy.view(256, 2))

    def forward(self, img: Tensor) -> tuple[Tensor, Tensor]:
        x = (img.reshape(-1, 128, 128, 3) - self.mean) / self.std
        x = self.conv1(x.permute(0, 3, 1, 2))
        x = F.max_pool2d(F.relu(self.bn1(x)), 3, 2, 1)
        x = self.layer2(self.layer1(x))
        heat = self.key(x).flatten(2).float().softmax(-1)
        points = (heat @ self.xy).reshape(-1, 192)
        tokens = self.layer3(x).flatten(2).transpose(1, 2)
        tokens = self.proj(tokens).reshape(-1, 2, 64, self.view.shape[-1])
        return (tokens + self.view).flatten(1, 2), points


class Events(nn.Module):
    """Pool valid actions and their relative order into a 128-D context."""

    def __init__(self, d: int):
        super().__init__()
        self.inp = mlp(8, d, d)
        self.out = mlp(2 * d, 2 * d, INTENT_DIM)

    def forward(self, h: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        count = mask.sum(1, keepdim=True).clamp_min(1)
        rank = mask.float().cumsum(1) / count.float()
        x = self.inp(torch.cat([h, rank.unsqueeze(-1)], -1))
        events = x * mask[..., None]
        mean = events.sum(1) / count
        peak = x.masked_fill(~mask[..., None], -1e3).amax(1) * mask.any(1, keepdim=True)
        return events, self.out(torch.cat([mean, peak], 1))


class Lines(nn.Module):
    """Mix rows, columns and horizontally reflected features within each view."""

    def __init__(self, d: int):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.row = nn.Linear(8, 8, bias=False)
        self.col = nn.Linear(8, 8, bias=False)
        self.mirror = nn.Linear(d, d, bias=False)
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d)
        )

    def forward(self, x: Tensor) -> Tensor:
        grid = self.norm(x).reshape(-1, 2, 8, 8, x.shape[-1])
        rows = self.row(grid.transpose(3, 4)).transpose(3, 4)
        cols = self.col(grid.transpose(2, 4)).transpose(2, 4)
        x = x + (rows + cols + self.mirror(grid.flip(3))).flatten(1, 3)
        return x + self.ff(x)


class WideLI(nn.Module):
    """Duet Relay with a latent intention predictor. Released width multiplier is 16."""

    def __init__(self, w: int = 16):
        super().__init__()
        d = 96 * w
        self.vision = Vision(d)
        self.text = mlp(768, 256 * w, 128)
        self.state = mlp(12, 192 * w, 128)
        self.events = Events(d)
        self.condition = nn.Linear(256, 2 * d)
        self.address = nn.Linear(d, d)
        self.write = nn.Linear(d, d, bias=False)
        self.plan = nn.Sequential(
            mlp(d + 384, 256 * w, NUM_PLANS * d), nn.Unflatten(-1, (NUM_PLANS, d)), nn.LayerNorm(d)
        )
        self.match = nn.Linear(d, d)
        self.intent = nn.Linear(NUM_PLANS, d)
        self.broadcast = nn.Linear(d, d)
        self.revise = Lines(d)
        self.squeeze = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 12 * w))
        self.pool = mlp(12 * w * 128 + 192, 512 * w, 384 * w)
        self.head = nn.Sequential(
            mlp(384 * w + 384, 640 * w, 512 * w),
            nn.LayerNorm(512 * w),
            nn.SiLU(),
            nn.Linear(512 * w, HORIZON * ACTION_DIM),
        )
        self.predict = mlp(384 * w + 384, 384 * w, INTENT_DIM)
        self.kv = nn.Linear(32, 2 * d)
        self.proj = nn.Linear(d, 384 * w)

    def forward(self, img: Tensor, q: Tensor, h: Tensor, lang: Tensor) -> tuple[Tensor, Tensor]:
        """Use RGB in [0,1], standardized state/history and a unit language embedding.

        Input shapes: (B,2,128,128,3), (B,12), (B,5,7), (B,768).
        Returns raw (B,10,7) action predictions and (B,128) intent vectors.
        """
        x, points = self.vision(img)
        text = self.text(lang)
        state = self.state(q)
        events, hist = self.events(h, h[:, :, 6].abs() > 0.5)
        ctx = torch.cat([state, text, hist], 1)
        scale, bias = self.condition(ctx[:, :256]).chunk(2, 1)
        x = x * (1 + scale[:, None]) + bias[:, None]
        divisor = math.sqrt(x.shape[-1])
        affinity = ((self.address(x) @ events.mT) / divisor).tanh()
        # The trained policy divides by sqrt(6), even for its five-action history.
        x = x + self.write(affinity @ events) / math.sqrt(NUM_PLANS)
        plan = self.plan(torch.cat([x.mean(1), ctx], 1))
        scores = self.match(x) @ plan.mT / divisor
        x = self.revise(x + self.intent(scores.tanh()) + self.broadcast(plan.mean(1))[:, None])
        features = self.pool(torch.cat([self.squeeze(x).flatten(1), points], 1))

        # Six plan queries read four 32-D chunks of the predicted latent.
        z = self.predict(torch.cat([features, ctx], 1))
        keys, values = self.kv(F.layer_norm(z, (INTENT_DIM,)).view(-1, 4, 32)).chunk(2, -1)
        attention = ((plan @ keys.mT) / divisor).softmax(-1)
        features = features + self.proj((attention @ values).mean(1))
        actions = self.head(torch.cat([features, ctx], 1))
        return actions.reshape(-1, HORIZON, ACTION_DIM), z
