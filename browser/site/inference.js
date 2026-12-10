import * as ort from './vendor/ort.wasm.min.mjs';

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL('./vendor/', import.meta.url).href;
let session;
self.onmessage = async ({data: {ticket, pixels}}) => {
  const progress = message => self.postMessage({type: 'progress', ticket, message});
  try {
    if (!session) {
      progress('Loading the 88 MB model…');
      session = await ort.InferenceSession.create(new URL('./model.onnx', import.meta.url).href,
        {executionProviders: ['wasm']});
    }
    progress('Estimating landmarks…');
    const side = 384, area = side * side;
    const values = new Float32Array(area * 3);
    const mean = [123.675, 116.28, 103.53], std = [58.395, 57.12, 57.375];
    for (let channel = 0; channel < 3; channel++) {
      for (let i = 0; i < area; i++) {
        values[channel * area + i] = (pixels[4 * i + channel] - mean[channel]) / std[channel];
      }
    }
    const image = new ort.Tensor('float32', values, [1, 3, side, side]);
    const {keypoints, score} = await session.run({image});
    const points = [];
    for (let i = 0; i < keypoints.data.length; i += 2) points.push([keypoints.data[i], keypoints.data[i+1]]);
    self.postMessage({type: 'result', ticket, points, score: score.data[0]});
    image.dispose();
    keypoints.dispose();
    score.dispose();
  } catch (error) {
    self.postMessage({type: 'error', ticket, message: error.message});
  }
};
