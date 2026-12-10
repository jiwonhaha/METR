"""Export the single-primate METR inference path for ONNX Runtime Web."""
import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50

SIZE = 384
SCALES = (48, 24, 12, 6)  # ResNet strides 8, 16, 32 and the extra neck level


def loaded(module, state, prefix):
    module.load_state_dict({k: state[prefix + '.' + k] for k in module.state_dict()})
    return module


def mlp(state, prefix, widths):
    layers = []
    for i, (a, b) in enumerate(zip(widths, widths[1:])):
        if i:
            layers.append(nn.ReLU())
        layers.append(nn.Linear(a, b))
    return loaded(nn.Sequential(*layers), state, prefix)


class DeformableAttention(nn.Module):
    def __init__(self, state, prefix, pose):
        super().__init__()
        self.pose = pose
        self.points = 17 if pose else 4
        self.value_proj = nn.Linear(256, 256)
        self.output_proj = nn.Linear(256, 256)
        self.sampling_offsets = nn.Linear(256, 8 * 4 * self.points * 2)
        self.attention_weights = nn.Linear(256, 8 * 4 * self.points)
        loaded(self, state, prefix)

    def forward(self, query, memory, reference):
        # Batch size one. Each head samples all four feature maps.
        n = query.shape[0]
        value = self.value_proj(memory).reshape(-1, 8, 32)
        offsets = self.sampling_offsets(query).reshape(n, 8, 4, self.points, 2)
        weights = self.attention_weights(query).reshape(n, 8, -1).softmax(-1)
        weights = weights.reshape(n, 8, 4, self.points)
        centers = reference.reshape(n, -1, 2)
        if self.pose:
            span = (centers.amax(1) - centers.amin(1)).clamp_min(1e-4)
        sampled = []
        for level, (side, block) in enumerate(zip(SCALES, value.split([s*s for s in SCALES]))):
            feature = block.permute(1, 2, 0).reshape(8, 32, side, side)
            delta = offsets[:, :, level]
            if self.pose:
                delta = delta * span[:, None, None, :] * 0.5
            else:
                delta = delta / side
            grid = (centers[:, None] + delta).permute(1, 0, 2, 3) * 2 - 1
            pixels = F.grid_sample(feature, grid, align_corners=False)
            pixels = pixels.permute(2, 0, 3, 1)
            sampled.append((pixels * weights[:, :, level, :, None]).sum(2))
        return self.output_proj(sum(sampled).reshape(n, 256))


class TransformerLayer(nn.Module):
    def __init__(self, state, prefix, decoder=False, pose=False):
        super().__init__()
        self.self_attn = None
        if decoder:
            self.self_attn = loaded(nn.MultiheadAttention(256, 8), state, prefix + '.attentions.0.attn')
        self.deform = DeformableAttention(state, prefix + f'.attentions.{int(decoder)}', pose)
        self.norms = loaded(nn.ModuleList(nn.LayerNorm(256) for _ in range(2 + int(decoder))),
                            state, prefix + '.norms')
        self.ff1 = loaded(nn.Linear(256, 1024), state, prefix + '.ffns.0.layers.0.0')
        self.ff2 = loaded(nn.Linear(1024, 256), state, prefix + '.ffns.0.layers.1')

    def forward(self, x, pos, memory, reference):
        if self.self_attn is not None:
            q = x + pos
            # Explicit attention keeps the exported graph portable across runtimes.
            wq, wk, wv = self.self_attn.in_proj_weight.chunk(3)
            bq, bk, bv = self.self_attn.in_proj_bias.chunk(3)
            def heads(t):
                return t.reshape(-1, 8, 32).transpose(0, 1)
            affinity = heads(F.linear(q, wq, bq)) @ heads(F.linear(q, wk, bk)).transpose(1, 2)
            mixed = (affinity / math.sqrt(32)).softmax(-1) @ heads(F.linear(x, wv, bv))
            x = self.norms[0](x + self.self_attn.out_proj(mixed.transpose(0, 1).reshape(-1, 256)))
        x = self.norms[-2](x + self.deform(x + pos, memory, reference))
        return self.norms[-1](x + self.ff2(F.relu(self.ff1(x))))


class METR(nn.Module):
    """ResNet-50, four feature levels, pose decoder and joint refinement."""
    def __init__(self, state):
        super().__init__()
        self.backbone = resnet50(weights=None)
        self.backbone.fc = nn.Identity()
        loaded(self.backbone, state, 'backbone')
        self.neck = nn.ModuleList()
        for i, channels in enumerate((512, 1024, 2048, 2048)):
            extra = i == 3
            prefix = 'neck.extra_convs.0' if extra else f'neck.convs.{i}'
            conv = nn.Conv2d(channels, 256, 3 if extra else 1, stride=2 if extra else 1,
                             padding=int(extra), bias=False)
            self.neck.append(nn.Sequential(loaded(conv, state, prefix + '.conv'),
                                           loaded(nn.GroupNorm(32, 256), state, prefix + '.gn')))
        head = 'bbox_head.'
        tr = head + 'transformer.'
        self.encoder = nn.ModuleList(TransformerLayer(state, tr + f'encoder.layers.{i}') for i in range(6))
        self.decoder = nn.ModuleList(TransformerLayer(state, tr + f'decoder.layers.{i}', True, True) for i in range(3))
        self.refine = nn.ModuleList(TransformerLayer(state, tr + f'refine_decoder.layers.{i}', True) for i in range(2))
        self.proposal = nn.Sequential(loaded(nn.Linear(256, 256), state, tr + 'enc_output'),
                                      loaded(nn.LayerNorm(256), state, tr + 'enc_output_norm'))
        self.classify = loaded(nn.Linear(256, 1), state, head + 'cls_branches.2')
        self.rank = loaded(nn.Linear(256, 1), state, head + 'cls_branches.3')
        self.pose_heads = nn.ModuleList(mlp(state, head + f'kpt_branches.{i}', (256, 512, 512, 512, 34))
                                        for i in range(4))
        self.joint_heads = nn.ModuleList(mlp(state, head + f'refine_kpt_branches.{i}', (256, 256, 256, 2))
                                         for i in range(2))
        self.register_buffer('pose_query', state[head + 'query_embedding.weight'])
        self.register_buffer('joint_query', state[tr + 'refine_query_embedding.weight'])
        coords, positions = [], []
        frequency = 10000 ** (2 * (torch.arange(128) // 2) / 128)
        for level, side in enumerate(SCALES):
            centers = (torch.arange(side) + 0.5) / side
            y, x = torch.meshgrid(centers, centers, indexing='ij')
            coords.append(torch.stack((x, y), -1).reshape(-1, 2))
            phase = torch.stack((y, x), -1).reshape(-1, 2, 1) * (2 * math.pi) / frequency
            pos = torch.stack((phase[..., ::2].sin(), phase[..., 1::2].cos()), -1)
            positions.append(pos.reshape(-1, 256) + state[tr + 'level_embeds'][level])
        self.register_buffer('centers', torch.cat(coords))
        self.register_buffer('pos', torch.cat(positions))

    def forward(self, image):
        net = self.backbone
        stem = net.maxpool(net.relu(net.bn1(net.conv1(image))))
        c3 = net.layer2(net.layer1(stem))
        c4 = net.layer3(c3)
        c5 = net.layer4(c4)
        memory = torch.cat([neck(x).flatten(2)[0].T for neck, x in zip(self.neck, (c3, c4, c5, c5))])
        for layer in self.encoder:
            memory = layer(memory, self.pos, memory, self.centers)
        # All centers for this static resolution are inside the proposal validity bounds (0.01, 0.99).
        features = self.proposal(memory)
        indices = self.rank(features).flatten().topk(300).indices
        reference = (self.pose_heads[3](features[indices]) + self.centers[indices].logit().repeat(1, 17)).sigmoid()
        pos, x = self.pose_query.chunk(2, dim=1)
        for layer, head in zip(self.decoder, self.pose_heads):
            x = layer(x, pos, memory, reference)
            reference = (head(x) + reference.logit(eps=1e-5)).sigmoid()
        scores = self.classify(x).flatten().sigmoid()
        score, best = scores.topk(1)
        reference = reference[best].reshape(17, 2)
        pos, x = self.joint_query.chunk(2, dim=1)
        for layer, head in zip(self.refine, self.joint_heads):
            x = layer(x, pos, memory, reference)
            reference = (head(x) + reference.logit(eps=1e-5)).sigmoid()
        return reference, score


def export(checkpoint, destination):
    weights = torch.load(checkpoint, weights_only=True, map_location='cpu')['state_dict']
    model = METR(weights).eval()
    with TemporaryDirectory() as tmp:
        full = Path(tmp) / 'fp32.onnx'
        torch.onnx.export(model, torch.zeros(1, 3, SIZE, SIZE), full, opset_version=17,
                          input_names=['image'], output_names=['keypoints', 'score'])
        graph = onnx.load(full)
    # Store large weights at half precision; perform every operation in float32 on WASM.
    casts = []
    for tensor in graph.graph.initializer:
        if tensor.data_type != TensorProto.FLOAT or len(tensor.raw_data) < 4096:
            continue
        name = tensor.name
        packed = numpy_helper.to_array(tensor).astype(np.float16)
        tensor.CopyFrom(numpy_helper.from_array(packed, name + '_fp16'))
        casts.append(helper.make_node('Cast', [tensor.name], [name], to=TensorProto.FLOAT))
    nodes = list(graph.graph.node)
    del graph.graph.node[:]
    graph.graph.node.extend(casts + nodes)
    onnx.checker.check_model(graph)
    onnx.save(graph, destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    export(args.checkpoint, args.output)
