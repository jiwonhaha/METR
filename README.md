# METR

METR estimates 17 anatomical landmarks on a non-human primate. Jiwon Park’s 2023 BSc thesis adapted PETR from human pose estimation to OpenMonkeyChallenge. It reports 80.7% test mAP and 92.8% mean PCK@0.2.

[Live pose explorer](https://jiwonhaha.github.io/metr/) · [Thesis (PDF)](https://jiwonhaha.github.io/resources/thesis.pdf)

## Thesis summary

The study asks whether a transformer trained on human joints can learn non-human primate anatomy. PETR starts with human-pose weights from COCO 2017 and learns the OpenMonkeyChallenge landmark definitions from 66,916 training images. Validation performance leveled off at epoch 12. Across 22,306 held-out images, METR reached 80.7% mAP and 92.8% mean PCK@0.2. The strongest convolutional baseline in the thesis reached 78.5% mAP. The tail was the least accurate landmark (84.6% PCK@0.2). It has no human counterpart and can be hard to distinguish from branches.

## Architecture

1. **Backbone.** ResNet-50 and a channel mapper produce four feature maps with 256 channels each. They preserve both small anatomical details and the animal’s overall shape.
2. **Visual encoder.** Six deformable-attention layers gather evidence at learned locations across the four scales and produce a shared representation of the image.
3. **Pose decoder.** Three layers update 300 candidate pose queries. Each query predicts a detection score and 17 initial landmark locations.
4. **Joint decoder.** Two refinement layers update one query per landmark for the selected pose. Each query attends to other landmarks and image features before predicting an offset to its coordinates.

[Architecture diagram and explanation](https://jiwonhaha.github.io/metr/#architecture)

## Browser inference

Start a local server from the repository root and open <http://localhost:8000/browser/site/>. The examples load immediately. **Run METR** downloads the model on first use and processes the selected photograph locally. **Choose photo** opens an image from your device. The explorer shows the highest-scoring primate when its score reaches 0.3.

```sh
python3 -m http.server 8000 --bind 127.0.0.1
```

The browser export uses the published 12-epoch fine-tuned checkpoint (epoch 112 including pretraining), fixed 384 × 384 RGB inputs, float16 weight storage and float32 inference. The thesis evaluated aspect-ratio-preserving inputs with the research configuration. Archived predictions can be compared with the test annotations before running a new prediction. The four example photos and annotations come from OpenMonkeyChallenge.

After downloading the checkpoint linked below, rebuild the ONNX model in a Python 3.10 environment.

```sh
python -m pip install torch==2.3.1 torchvision==0.18.1 onnx==1.17.0 "numpy<2"
python browser/export_model.py epoch_112.pth browser/site/model.onnx
```

Checkpoint SHA-256 is `168c7dd544900c7d5a55838ad8aaa831d42736a2d467dc75fe1c4654a4c2d580`. The site bundles ONNX Runtime Web 1.22.0 with its notices in `browser/site/vendor/`.

## Research environment

The original training and evaluation code uses Linux, CUDA, PyTorch and the pinned MMCV and MMDetection submodules. The browser demo above runs independently of this environment. In a compatible PyTorch environment, install the research dependencies from the repository root.

```sh
git submodule update --init --recursive
MMCV_WITH_OPS=1 python -m pip install -e third_party/mmcv
python -m pip install -e third_party/mmdetection
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Getting Started

### Download dataset

- [Open Monkey Challenge Dataset](https://competitions.codalab.org/competitions/34342#learn_the_details)

### Download annotation file which is converted to COCO keypoint format

- [Training Annotation File](https://drive.google.com/file/d/1-8c652RrCyKI0mAor_KPlI_WQ8EMQPYV/view?usp=share_link)

- [Validation Annotation File](https://drive.google.com/file/d/1DZcVRiXCpGsbrfZz9ABFUFs68PNSfgx8/view?usp=share_link)

- [Test Annotation File](https://drive.google.com/file/d/1AiU1KqqPLhGWDnKPvfNiTQuSY4hBUsYt/view?usp=share_link)


### Download checkpoint

- [Checkpoint with 12 epochs](https://drive.google.com/file/d/1OwBYLV7y5illjyWfspIq6u76iS0CP568/view?usp=share_link)

Place the three annotation files and the train, val and test image directories under `monkey_dataset/`.


### Single-image inference

```sh
python demo/image_demo.py photo.jpg configs/petr/petr_r50_monkey_coco.py epoch_112.pth --out-file pose.jpg
```

### Fine-tuning and evaluation

Start a new 12-epoch run using the human-pose PETR ResNet-50 checkpoint. The training script updates pose-head parameters with AdamW at a learning rate of 0.00002. Replace the checkpoint path with your local PETR weights.

```sh
python tools/train.py configs/petr/petr_r50_monkey_coco.py --work-dir monkeyDir --cfg-options load_from=/path/to/pretrained_petr.pth
```

Evaluate the published METR checkpoint on the test split and write the predictions to `results/metr.keypoints.json`.

```sh
mkdir -p results
python tools/test.py configs/petr/petr_r50_monkey_coco.py epoch_112.pth --eval keypoints --eval-options jsonfile_prefix=results/metr
```

### Reproduce the test metrics

Use the [archived predictions](https://drive.google.com/file/d/1W-qtnWe2NGpxMymXJvCQEFFZ8TsD1wAJ/view?usp=share_link) and the test annotation file above. The evaluator matches instances by image ID. Use the following command to print per-landmark PCK and COCO keypoint AP.

```sh
python tools/evaluate_metr.py monkey_dataset/cocoMonkeyTest.json PredictedTest.json --ap
```

The original evaluation script normalizes distance by the square root of the annotated area, reproducing Table 2 (0.9279 before rounding). Equation 4 describes bounding-box width. Pass `--normalization bbox-width` to evaluate that definition (0.9253).

## Acknowledgement

This project is an open source project built upon [Opera (PETR)](https://github.com/hikvision-research/opera) and [OpenMMLab](https://github.com/open-mmlab/). Thanks to all the contributors of Opera and OpenMMLab.


## License

This project is released under the [Apache 2.0 license](LICENSE).

