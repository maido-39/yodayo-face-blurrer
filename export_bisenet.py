"""zllrunning/face-parsing.PyTorch 폴더에서 실행. 가중치 res/cp/79999_iter.pth(그 저장소 README 링크).
출력: bisenet_face_parsing.onnx (입력 1x3x512x512, 출력 1x19x512x512 = 첫 출력만)."""
import torch
from model import BiSeNet

net = BiSeNet(n_classes=19)
net.load_state_dict(torch.load("res/cp/79999_iter.pth", map_location="cpu"))
net.eval()


class Out0(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(x)[0]


torch.onnx.export(Out0(net), torch.randn(1, 3, 512, 512), "bisenet_face_parsing.onnx", opset_version=17,
                  input_names=["input"], output_names=["logits"])
