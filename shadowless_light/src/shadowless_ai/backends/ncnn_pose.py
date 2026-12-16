"""CPU inference for a three-output SimCC exported by pnnx."""
from pathlib import Path
import numpy as np


class NCNNPose:
    def __init__(self, param: Path, threads: int):
        import ncnn
        self.ncnn = ncnn
        self.net = ncnn.Net()
        self.net.opt.num_threads = threads
        self.net.opt.use_vulkan_compute = False
        if self.net.load_param(str(param)) or self.net.load_model(str(param.with_suffix('.bin'))):
            raise RuntimeError(f'Failed to load {param}')
        self.input_name, = self.net.input_names()
        if sorted(self.net.output_names()) != ['out0','out1','out2']:
            raise ValueError('Expected pnnx SimCC outputs out0, out1, out2')

    def run(self, _, feed):
        image = np.ascontiguousarray(feed[self.input_name][0], dtype=np.float32)
        with self.net.create_extractor() as ex:
            if ex.input(self.input_name, self.ncnn.Mat(image)):
                raise RuntimeError('NCNN input failed')
            outputs = []
            for name in ('out0','out1','out2'):
                status, mat = ex.extract(name)
                if status:
                    raise RuntimeError(f'Failed to extract {name}')
                outputs.append(np.array(mat, copy=True)[None])
        return outputs
