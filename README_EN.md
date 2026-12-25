[简体中文](./README.md) | [English](./README_EN.md)

## Introduction to SOPHON-DEMO

## Introduction
SOPHON-DEMO is developed based on the SOPHONSDK interface and provides a series of samples for mainstream algorithms. It includes model compilation and quantization based on TPU-NNTC and TPU-MLIR, inference engine porting based on BMRuntime, and pre and post-processing algorithm migration based on BMCV/OpenCV.

SOPHONSDK is a custom deep learning SDK of SOPHGO based on its self-developed AI processor, covering model optimization, efficient runtime support, and other capabilities required for the inference phase of neural networks, providing an easy-to-use and efficient full-stack solution for deep learning application development and deployment. It is currently compatible with BM1684/BM1684X/BM1688(CV186X).

## Directory Structure and Description.
The examples provided by SOPHON-DEMO are divided into three modules: `tutorial`, `sample`, and `application`, the `tutorial` module stores some examples of basic interfaces, the `sample` module stores some serial examples of classic algorithms on SOPHONSDK, and the `application` module stores some typical applications in typical scenarios.


| tutorial                                                                 | introduction                                                                   | supported hardware                                                            |
| ---                                                                      | ---                                                                           | ---                                                                           |
| [resize](./tutorial/resize/README.md)                                    | resize api usage, rescale image data.                                          | BM1684/BM1684X/BM1688/CV186X                                                  |
| [crop](./tutorial/crop/README.md)                                        | crop api usage, crop the target area from input image.                         |BM1684/BM1684X/BM1688/CV186X                                                   |
| [crop_and_resize_padding](./tutorial/crop_and_resize_padding/README.md)  | crop target area from input image, and resize the crop, and padding in another image, fill the padding with a pix which can be customly set. | BM1684/BM1684X/BM1688/CV186X |
| [ocv_jpubasic](./tutorial/ocv_jpubasic/README.md)                        | decoding and encoding jpgs using sophon-opencv which is hardware accelerated.                                 | BM1684/BM1684X/BM1688/CV186X                   |
| [ocv_vidbasic](./tutorial/ocv_vidbasic/README.md)                        | decoding video using sophon-opencv which is hardware accelerated, recording frames as jpgs or pngs.             | BM1684/BM1684X/BM1688/CV186X                 |
| [blend](./tutorial/blend/README.md)                                      | blend two pictures.                                                  | BM1688/CV186X                                                                           |
| [stitch](./tutorial/stitch/README.md)                                    | stitch two pictures.                                                  | BM1684X/BM1688/CV186X                                                                  |
| [avframe_ocv](./tutorial/avframe_ocv/README.md)                          | from avframe to cv::Mat.                                                  | BM1684/BM1684X                                                                     |
| [ocv_avframe](./tutorial/ocv_avframe/README.md)                          | from bgr cv::mat to yuv420p avframe.                                      | BM1684/BM1684X/BM1688/CV186X                                                       |
| [bm1688_2core2task_yolov5](./tutorial/bm1688_2core2task_yolov5/README.md)| yolov5 deployment using the 2core-2task feature of bm1688.                | BM1688                                                                             |
| [mmap](./tutorial/mmap/README.md)                                        | mmap api, map TPU memory to CPU.                                          | BM1684X/BM1688/CV186X                                                              |
| [video_encode](./tutorial/video_encode/README.md)                        | video encode and stream push.                                             | BM1684/BM1684X/BM1688/CV186X                                                       |
| [yolov8_ffmpeg_encode](./tutorial/yolov8_ffmpeg_encode/README.md)        | ffmpeg decode + yolov8 inference + bmcv rectangle + ffmpeg encode         | BM1684X |
| [DPU](./tutorial/DPU/README.md)                                          | 1688 DPU API test case                                                    | BM1688/CV186X |
| [DWA](./tutorial/DWA/README.md)                                          | 1688 DWA API test case                                                    | BM1688/CV186X |

| contents                                                      | category                           | code       |  BModel        | supported hardware           |
|---                                                            |---                                 |---         | ---            | ---                          |
| [LPRNet](./sample/LPRNet/README.md)                           | License Plate Recognition          | C++/Python | FP32/FP16/INT8 | BM1684/BM1684X/CV84X6/BM1688/CV186X |
| [ResNet](./sample/ResNet/README.md)                           | Image classification               | C++/Python | FP32/FP16/INT8 | BM1684/BM1684X/CV84X6/BM1688/CV186X |
| [Recognize-Anything](./sample/Recognize-Anything/README.md)   | Image classification               | C++/Python | FP32/FP16/INT8 | BM1684X/CV84X6                      |
| [YOLOv8_plus_cls](./sample/YOLOv8_plus_cls/README.md)              | Image classification               | C++/Python | FP32/FP16/INT8 | BM1684X/CV84X6/BM1688/CV186X        |
| [MobileNetV4](./sample/MobileNetV4/README.md)                | Image classification               | C++/Python | FP32/FP16/INT8 | BM1684X/BM1688/CV186X        |
| [DINOv2](./sample/DINOv2/README.md)                          | Image classification               | C++/Python | FP32/FP16/INT8 | BM1684X/BM1688/CV186X        |
| [RetinaFace](./sample/RetinaFace/README.md)                   | Face Detection                     | C++/Python | FP32/FP16/INT8 | BM1684/BM1684X/CV84X6/BM1688        |
| [SCRFD](./sample/SCRFD/README.md)                             | Face Detection                     | C++/Python | FP32/FP16/INT8 | BM1684/BM1684X/CV84X6/BM1688/CV186X |
| [ArcFace](./sample/ArcFace/README.md)                       | Face Recognition                  | C++/Python | FP32/FP16/INT8 | BM1684X/CV84X6                      |
| [segformer](./sample/segformer/README.md)                     | Semantic Segmentation              | C++/Python | FP32/FP16/INT8 | BM1684/BM1684X/CV84X6/BM1688/CV186X |
| [YOLO26_sem](./sample/YOLO26_sem/README.md)                   | Semantic Segmentation              | C++/Python | FP32/FP16/INT8 | BM1684X/BM1688               |
| [SAM](./sample/SAM/README.md)                                 | Semantic Segmentation              | C++/Python | FP32/FP16/INT8 | BM1684X/CV84X6                      |
| [SAM2](./sample/SAM2/README.md)                               | Semantic Segmentation              | C++/Python | FP32/FP16/INT8 | BM1684X/CV84X6/BM1688               |
| [SAM3](./sample/SAM3/README.md)                               | Semantic Segmentation              | C++/Python | FP32/FP16      | BM1684X/CV84X6/BM1688        |
| [Unet](./sample/Unet/README.md)                             | Semantic Segmentation              | C++/Python | FP32/FP16/INT8 | BM1684/BM1684X               |
| [yolact](./sample/yolact/README.md)                           | Instance Segmentation              | C++/Python | FP32/FP16/INT8 | BM1684/BM1684X/CV84X6               |
| [YOLOv8_plus_seg](./sample/YOLOv8_plus_seg/README.md)         | Instance Segmentation              | C++/Python | FP32/FP16/INT8 | BM1684X/CV84X6/BM1688        |
| [YOLOv8_plus_seg_fuse](./sample/YOLOv8_plus_seg_fuse/README.md)| Instance Segmentation(TPU Postprocess) | C++/Python | INT8      | BM1684X/BM1688        |
| [YOLOv9_seg](./sample/YOLOv9_seg/README.md)              | Instance Segmentation              | C++/Python | FP32/FP16/INT8 | BM1684X/BM1688        |
| [YOLO26_seg](./sample/YOLO26_seg/README.md)                   | Instance Segmentation              | C++/Python | FP32/FP16/INT8 | BM1684X/CV84X6/BM1688        |
| [PP-OCR](./sample/PP-OCR/README.md)                           | OCR                                | C++/Python | FP32/FP16/INT8 | BM1684/BM1684X/CV84X6/BM1688/CV186X |
| [Unlimited-OCR](./sample/Unlimited-OCR/README.md)                           | OCR                                | Python     | BF16/W4BF16    | BM1688                       |
| [wechat_qrcode](./sample/wechat_qrcode/README.md)             | QR Code Detection & Recognition    | C++/Python | FP32/FP16      | BM1684X/BM1688/CV186X        |
| [OpenPose](./sample/OpenPose/README.md)                       | Keypoint Detection                 | C++/Python | FP32/FP16/INT8 | BM1684/BM1684X/CV84X6/BM1688        |
| [YOLOv8_pose](./sample/YOLOv8_pose/README.md)                 | Keypoint Detection                 | C++/Python | FP32/FP16/INT8 | BM1684/BM1684X/CV84X6/BM1688/CV186X |
| [YOLO26_pose](./sample/YOLO26_pose/README.md)                 | Keypoint Detection                 | C++/Python | FP32/FP16/INT8 | BM1684X/BM1688/CV186X |
| [HRNet_pose](./sample/HRNet_pose/README.md)                   | Keypoint Detection                 | C++/Python | FP32/FP16/INT8 | BM1684X/CV84X6/BM1688/CV186X        |
| [C3D](./sample/C3D/README.md)                                 | Video Recognition                  | C++/Python | FP32/FP16/INT8 | BM1684/BM1684X/CV84X6/BM1688/CV186X |
| [SlowFast](./sample/SlowFast/README.md)                       | Video Recognition                  | C++/Python | FP32/FP16/INT8 | BM1684X/CV84X6/BM1688               |
| [DeepSORT](./sample/DeepSORT/README.md)                       | Object Tracking                    | C++/Python | FP32/FP16/INT8 | BM1684/BM1684X/CV84X6/BM1688/CV186X |
| [ByteTrack](./sample/ByteTrack/README.md)                     | Object Tracking                    | C++/Python | FP32/FP16/INT8 | BM1684/BM1684X/CV84X6/BM1688/CV186X |
| [TAPNextPP](./sample/TAPNextPP/README.md)                             | Object Tracking                    | C++/Python | FP16           | BM1688/CV84X6                |
| [FearTracker](./sample/FearTracker/README.md)               | Single Object Tracking             | C++/Python | FP16           | BM1684X/CV84X6/BM1688               |
| [CenterNet](./sample/CenterNet/README.md)                     | Object Detection + Pose Estimation | C++/Python | FP32/FP16/INT8 | BM1684/BM1684X/CV84X6/BM1688        |
| [YOLOv5](./sample/YOLOv5/README.md)                           | Object Detection                   | C++/Python | FP32/FP16/INT8 | BM1684/BM1684X/CV84X6/BM1688/CV186X |
| [YOLOv34](./sample/YOLOv34/README.md)                         | Object Detection                   | C++/Python | FP32/INT8      | BM1684/BM1684X/CV84X6/BM1688        |
| [YOLOX](./sample/YOLOX/README.md)                             | Object Detection                   | C++/Python | FP32/INT8      | BM1684/BM1684X/CV84X6/BM1688/CV186X |
| [SSD](./sample/SSD/README.md)                                 | Object Detection                   | C++/Python | FP32/INT8      | BM1684/BM1684X               |
| [YOLOv7](./sample/YOLOv7/README.md)                           | Object Detection                   | C++/Python | FP32/FP16/INT8 | BM1684/BM1684X/CV84X6/BM1688/CV186X |
| [YOLOv8_det](./sample/YOLOv8_plus_det/README.md)              | Object Detection                   | C++/Python | FP32/FP16/INT8 | BM1684X/CV84X6/BM1688/CV186X        |
| [YOLOv9_det](./sample/YOLOv9_det/README.md)              | Object Detection                   | C++/Python | FP32/FP16/INT8 | BM1684X/BM1688/CV186X        |
| [YOLOv11_det](./sample/YOLOv11_det/README.md)             | Object Detection                   | C++/Python | FP32/FP16/INT8 | BM1684X/BM1688/CV186X        |
| [YOLOv12_det](./sample/YOLOv12_det/README.md)             | Object Detection                   | C++/Python | FP32/FP16/INT8 | BM1684X/BM1688/CV186X        |
| [YOLO26_det](./sample/YOLO26/README.md)                       | Object Detection                   | C++/Python | FP32/FP16/INT8 | BM1684X/CV84X6/BM1688/CV186X        |
| [YOLO26_depth](./sample/YOLO26_depth/README.md)                       | Monocular Depth Estimation         | C++/Python | FP32/FP16/INT8 | BM1684X/BM1688/CV186X        |
| [YOLOv5_opt](./sample/YOLOv5_opt/README.md)                   | Object Detection                   | C++/Python | FP32/FP16/INT8 | BM1684X/CV84X6                      |
| [YOLOv5_fuse](./sample/YOLOv5_fuse/README.md)                 | Object Detection                   | C++/Python | FP32/FP16/INT8 | BM1684X/BM1688/CV186X        |
| [YOLOv10](./sample/YOLOv10/README.md)                         | Object Detection                   | C++/Python | FP32/FP16/INT8 | BM1684X/CV84X6/BM1688/CV186X        |
| [ppYOLOv3](./sample/ppYOLOv3/README.md)                       | Object Detection                   | C++/Python | FP32/FP16/INT8 | BM1684/BM1684X/CV84X6/BM1688/CV186X |
| [ppYoloe](./sample/ppYoloe/README.md)                         | Object Detection                   | C++/Python | FP32/FP16/INT8 | BM1684/BM1684X/CV84X6/BM1688/CV186X |
| [YOLO-world](./sample/YOLO_world/README.md)                   | Object Detection                   | C++/Python | FP32/FP16/INT8 | BM1684X/CV84X6/BM1688/CV186X        |
| [YOLO_world_v2](./sample/YOLO_world_v2/README.md)             | Open-Vocabulary Object Detection   | C++/Python | FP32/FP16/INT8 | BM1684X/CV84X6                      |
| [D-FINE](./sample/D-FINE/README.md)                           | Object Detection                   | C++/Python | FP16/INT8      | BM1684X/CV84X6/BM1688/CV186X        |
| [YOLOv8_obb](./sample/YOLOv8_obb/README.md)              | Oriented Object Detection          | C++/Python | FP32/FP16/INT8  | BM1684X/BM1688/CV186X        |
| [YOLOv11_obb](./sample/YOLOv11_obb/README.md)            | Oriented Object Detection          | C++/Python | FP32/FP16/INT8  | BM1684X/BM1688/CV186X        |
| [YOLO26_obb](./sample/YOLO26_obb/README.md)              | Oriented Object Detection          | C++/Python | FP32/FP16/INT8  | BM1684X/CV84X6/BM1688/CV186X        |
| [YOLOv8_plus_obb](./sample/YOLOv8_plus_obb/README.md)                 | Oriented Object Detection          | C++/Python | FP32/FP16      | BM1684X/CV84X6/BM1688/CV186X |
| [WeNet](./sample/WeNet/README.md)                             | Speech Recognition                 | C++/Python | FP32/FP16/INT8 | BM1684/BM1684X/CV84X6/BM1688/CV186X |
| [Whisper](./sample/Whisper/README.md)                         | Speech Recognition                 | Python     | FP16           | BM1684X/CV84X6                      |
| [Seamless](./sample/Seamless/README.md)                       | Speech Recognition                 | Python     | FP32/FP16      | BM1684X/CV84X6/BM1688               |
| [SeACoParaformer](./sample/SeAcoParaformer/README.md)       | Speech Recognition                 | C++/Python | FP32           | BM1684X/CV84X6                      |
| [FunASR_Nano](./sample/FunASR_Nano/README.md)                         | Speech Recognition                 | Python     | FP32/FP16      | BM1688/CV84X6                |
| [BERT](./sample/BERT/README.md)                               | Language                           | C++/Python | FP32/FP16/INT8 | BM1684/BM1684X/CV84X6/BM1688/CV186X |
| [ChatGLM2](./sample/ChatGLM2/README.md)                       | Large Language Model               | C++/Python | FP16/INT8/INT4 | BM1684X                      |
| [Llama2](./sample/Llama2/README.md)                           | Large Language Model               | Python | FP16/INT8/INT4 | BM1684X                      |
| [ChatGLM3](./sample/ChatGLM3/README.md)                       | Large Language Model               | Python     | FP16/INT8/INT4 | BM1684X/BM1688               |
| [Qwen](./sample/Qwen/README.md)                               | Large Language Model               | C++/Python | FP16/INT8/INT4 | BM1684X/CV84X6/BM1688/CV186X        |
| [MiniCPM](./sample/MiniCPM/README.md)                         | Large Language Model               | C++        | INT8/INT4      | BM1684X/BM1688/CV186X        |
| [Baichuan2](./sample/Baichuan2/README.md)                     | Large Language Model               | Python     | INT8/INT4      | BM1684X                      |
| [ChatGLM4](./sample/ChatGLM4/README.md)                       | Large Language Model               | Python     | FP16/INT8/INT4 | BM1684X                      |
| [MiniCPM3](./sample/MiniCPM3/README.md)                       | Large Language Model               | Python     | INT8/INT4      | BM1684X        |
| [DeepSeek](./sample/DeepSeek/README.md)                       | Large Language Model               | Python     | INT4           | BM1684X/BM1688               |
| [Janus](./sample/Janus/README.md)                             | Large Language Model               | Python     | INT4           | BM1684X/BM1688               |
| [MiniCPM4](./sample/MiniCPM4/README.md)                       | Large Language Model               | C++/Python | INT4           | BM1684X/CV84X6/BM1688/CV186X        |
| [StableDiffusionV1.5](./sample/StableDiffusionV1_5/README.md) | Image Generation                   | Python     | FP32/FP16      | BM1684X/CV84X6                      |
| [StableDiffusionXL](./sample/StableDiffusionXL/README.md)     | Image Generation                   | Python     | FP32/FP16      | BM1684X/CV84X6                      |
| [FLUX.1](./sample/FLUX.1/README.md)                           | Image Generation                   | Python     | FP32/INT4      | BM1684X/CV84X6                      |
| [GroundingDINO](./sample/GroundingDINO/README.md)             | MultiModal Object Detection        | C++/Python | FP16           | BM1684X/CV84X6/BM1688/CV186X        |
| [Qwen-VL-Chat](./sample/Qwen-VL-Chat/README.md)               | Large Vision Language Model        | Python     | FP16/INT8      | BM1684X                      |
| [Qwen2-VL](./sample/Qwen2-VL/README.md)                       | Large Vision Language Model        | Python     | INT4           | BM1684X                      |
| [Qwen2.5-VL](./sample/Qwen2_5-VL/README.md)                   | Large Vision Language Model        | Python     | INT4            | BM1684X/CV84X6/BM1688             |
| [Qwen3-VL](./sample/Qwen3-VL/README.md)                     | Large Vision Language Model        | Python     | INT4            | BM1684X/CV84X6/BM1688             |
| [WeVisOne-VL](./sample/WeVisOne-VL/README.md)                 | Vision-language model (localization/matting) | Python     | W4BF16/F16/BF16 | CV84X6/BM1684X/BM1688/CV186X       |
| [InternVL2](./sample/InternVL2/README.md)                     | Large Vision Language Model        | Python     | INT4           | BM1684X/BM1688               |
| [InternVL3](./sample/InternVL3/README.md)                     | Large Vision Language Model        | Python     | INT4           | BM1684X/CV84X6/BM1688               |
| [Vila](./sample/Vila/README.md)                               | Large Vision Language Model        | C++/Python | INT8/INT4      | BM1684X/BM1688              |
| [Llama3_2_Vision](./sample/Llama3_2_Vision/README.md)         | Large Vision Language Model        | Python     | INT8/INT4      | BM1684X                     |
| [LFM2-VL](./sample/LFM2-VL/README.md)                         | Large Vision Language Model        | C++        | W4BF16         | BM1684X/BM1688              |
| [MiniCPMV](./sample/MiniCPMV/README.md)                       | Large Vision Language Model        | Python     | INT4            | BM1684X/CV84X6                     |
| [PaddleOCR-VL](./sample/PaddleOCR-VL/README.md)               | Large Vision Language Model        | C++/Python | BF16            | BM1684X/BM1688              |
| [Phi4mm](./sample/Phi4mm/README.md)                           | Multimodal Large Language Model    | Python     | INT4           | BM1684X/BM1688              |
| [VITA1_5](./sample/VITA1_5/README.md)                         | Multimodal Large Language Model    | Python     | INT4           | BM1684X/BM1688              |
| [Qwen3.5](./sample/Qwen3_5/README.md)                         | Multimodal Large Language Model    | Python     | INT4            | BM1684X/CV84X6/BM1688             |
| [Pi0.5](./sample/Pi0_5/README.md)                             | Vision-Language-Action (VLA)       | C++        | W8BF16/BF16     | BM1684X                     |
| [Real-ESRGAN](./sample/Real-ESRGAN/README.md)                 | Super Resolution                   | C++/Python | FP32/FP16/INT8 | BM1684X/CV84X6/BM1688/CV186X        |
| [GLC](./sample/GLC/README.md)                                 | Image Compression                  | Python     | FP32/BF16      | BM1684X/BM1688               |
| [P2PNet](./sample/P2PNet/README.md)                           | Crowd Counting                     | C++/Python | FP32/FP16/INT8 | BM1684/BM1684X/CV84X6/BM1688/CV186X |
| [CLIP](./sample/CLIP/README.md)                               | Image Captioning                   | C++/Python | FP16/INT8      | BM1684X/CV84X6/BM1688/CV186X        |
| [BLIP](./sample/BLIP/README.md)                               | Large Image-Text Model             | C++/Python | FP32           | BM1684/BM1684X/CV84X6/BM1688        |
| [SuperGlue](./sample/SuperGlue/README.md)                     | Keypoint Matching                  | C++        | FP32/FP16      | BM1684X/CV84X6/BM1688/CV186X        |
| [VITS_CHINESE](./sample/VITS_CHINESE/README.md)               | Text To Speech                     | C++/Python | FP32/FP16      | BM1684X/CV84X6/BM1688/CV186X        |
| [ChatTTS](./sample/ChatTTS/README.md)                         | Text To Speech                     | Python     | BF16/INT8/INT4 | BM1684X/CV84X6/BM1688        |
| [DirectMHP](./sample/DirectMHP/README.md)                     | Head pose estimation               | C++/Python | FP32/FP16/INT8 | BM1684X/CV84X6/BM1688/CV186X        |
| [CAM++](./sample/CAM++/README.md)                             | Speaker Recogition                 | C++/Python | FP32           | BM1684X/CV84X6/BM1688/CV186X        |
| [FaceFormer](./sample/FaceFormer/README.md)                   | Speech-Driven 3D Facial Animation  | Python     | FP32           | BM1684X/CV84X6        |
| [MP_SENet](./sample/MP_SENet/README.md)                       | Speech Enhancement                 | C++/Python | FP32/BF16      | BM1684X        |
| [Silero](./sample/Silero/README.md)                         | Voice Activity Detection           | C++/Python | FP16           | BM1684X/CV84X6                      |
| [LightStereo](./sample/LightStereo/README.md)                 | Stereo                             | C++/Python | FP32/FP16/INT8 | BM1684X/CV84X6/BM1688/CV186X        |
| [TTM](./sample/TTM/README.md)                                 | Time Series Forecasting            | C++/Python | FP32/FP16      | CV186X/BM1688/BM1684X        |

| application                                                              | scenarios                                         | code        | supported hardware           |
|---                                                                       |---                                                |---          | ---                          | 
| [VLPR](./application/VLPR/README.md)                                     | Multi-streams Vehicle License Plate Recognition   | C++/Python  | BM1684/BM1684X/BM1688/CV186X | 
| [YOLOv5_multi](./application/YOLOv5_multi/README.md)                     | Multi-streams Object Detection                    | C++         | BM1684/BM1684X/BM1688        | 
| [YOLOv5_multi_QT](./application/YOLOv5_multi_QT/README.md)               | Multi-streams Object Detection + QT_HDMI display  | C++         | BM1684X                      | 
| [Grounded-sam](./application/Grounded-sam/README.md)                     | Automatic image detection and segmentation system | Python      | BM1684X                      | 
| [cv-demo](./application/cv-demo/README.md)                               | Bilingual Fisheye and Wide-angle Stitching        | C++         | BM1688                       | 
| [YOLOv5_fuse_multi_QT](./application/YOLOv5_fuse_multi_QT/README.md)     | Multi-streams Object Detection + QT_HDMI display  | C++         | BM1688/CV186X                | 
| [YOLOv8_multi_QT](./application/YOLOv8_multi_QT/README.md)               | 多路目标检测+QT_HDMI显示    | C++         | BM1684X/BM1688/CV186X               |
| [ChatDoc](./application/ChatDoc/README.md)                               | Extract contents from documents for Q&A           | Python      | BM1684X/BM1688              |
| [LLM_api_server](./application/LLM_api_server/README.md)                 | Openai_api-like LLM Service                       | Python      | BM1684X/BM1688              |
| [Audio_assistant](./application/Audio_assistant/README.md)               | Audio assistant                                   | C++/Python  | BM1684X/BM1688              |
| [meeting_summary](./application/meeting_summary/README.md)               | Meeting Summary                                   | Python      | BM1684X                      |
| [CV_VLM_Refine](./application/CV_VLM_Refine/README.md)                   | Multi-stream CV Detection + VLM Refinement (4B 1+3 / 9B 2+2) | C++/Python  | CV84X6                       |

## Release Notes
| version | description | 
|---|---|
| 0.3.13 | Fix documentation and other issues. Release new sample YOLO26_pose. |
| 0.3.12 | Fix documentation and other issues. Release new sample YOLO26_sem. |
| 0.3.11 | Fix documentation and other issues. Release new samples ArcFace/FearTracker/MobileNetV4/SeACoParaformer/Silero/Unet/YOLO_world_v2, new application meeting_summary. Some samples add int8 bmodel. |
| 0.3.10 | Fix documentation and other issues. Remove FCENet sample. Add C++ inference for VITS_CHINESE. Release new sample LFM2-VL. |
| 0.3.9  | Fix documentation and other issues. Release new samples YOLO26/YOLO26_seg/YOLO26_obb/PaddleOCR-VL. |
| 0.3.8  | Fix documentation and other issues. PP-OCR supports ppocr-v5. |
| 0.3.7  | Fix documentation and other issues. Release new sample Qwen3-VL. A few samples add example test video for watch. SAM2 supports box labeling. |
| 0.3.6  | Fix documentation and other issues. Release new sample MiniCPMV, new application YOLOv8_multi_QT.  |
| 0.3.5  | Fix documentation and other issues. SAM supports mobilesam, ByteTrack supports yolov5_fuse as detector.  |
| 0.3.4  | Fix documentation and other issues. CLIP supports mobileclip. Qwen2.5-VL supports sample_head and dynamic models. SuperGlue support int8 models. GroundingDINO support models with better performance  |
| 0.3.3  | Fix documentation and other issues. Release new sample D-FINE/MiniCPM4/VITA1_5. |
| 0.3.2  | Fix documentation and other issues. The Qwen sample newly supports deep-thinking switch and penalty_sample. Release new sample InternVL3, new tutorial DWA.|
| 0.3.1  | Fix documentation and other issues. The Qwen sample newly supports Qwen3, Qwen2.5-VL newly supports AWQ-quantization model and penalty_sample head. Release new samples YOLOv11_obb/Phi4mm, new tutorial DPU.|
| 0.3.0  | Fix documentation and other issues. The Qwen sample supports QWQ32B. Release new samples Recognize-Anything/YOLOv8_plus_cls. Optimize Real-ESRGAN postprocess and Qwen2.5-VL's preprocess, YOLOv8_plus_det supports models which's output not transposed.|
| 0.2.10  | Fix documentation and other issues. Qwen supports C++, Release new samples including YOLOv12_det/YOLOv8_plus_seg_fuse/Janus/Qwen2.5-VL, new tutorial yolov8_ffmpeg_encode. |
| 0.2.9  | Fix documentation and other issues. **The sample Qwen supports deepseek-r1-distill-qwen2-1.5b and deepseek-r1-distill-qwen2-7b**. Release new sample Llama3_2_Vision. Refactor YOLOv8_det/YOLOv9_det/YOLOv11_det to YOLOv8_det, YOLOv8_seg/YOLOv9_seg to YOLOv8_plus_seg. |
| 0.2.8  | Fix documentation and other issues. Release new samples including MiniCPM3/LightStereo/Qwen2-VL/YOLO-world. |
| 0.2.7  | Fix documentation and other issues. Release new samples including CAM++/ChatTTS/FaceFormer/MP_SENet/Vila, new applications ChatDoc/LLM_api_server/Audio_assistant.|
| 0.2.6  |Fix documentation and other issues. Release new samples including YOLOv11_det/FLUX.1/SlowFast/YOLOv8_obb. |
| 0.2.5  | Fix documentation and other issues. Remove all samples' common dependencies. Release new samples including SAM2/HRNet_pose/InternVL2/BLIP/DirectMHP/VITS_CHINESE, new applications cv-demo,YOLOv5_fuse_multi_QT. |
| 0.2.4  | Fix documentation and other issues. **Fix host memory leak in VideoDecFFM**. Release new samples including YOLOv8_pose/Qwen-VL-Chat, new application Grounded-sam. |
| 0.2.3  | Fix documentation and other issues. Release new samples including StableDiffusionXL/ChatGLM4/Seamless/YOLOv10, new tutorials including mmap/video_encode. |
| 0.2.2  | Fix documentation and other issues, some examples support CV186X. Release new samples including Whisper/Real-ESRGAN/SCRFD/P2PNet/MiniCPM/CLIP/SuperGlue/YOLOv5_fuse/YOLOv8_seg/YOLOv9_seg/Baichuan2, new tutorials including avframe_ocv/ocv_avframe/bm1688_2core2task_yolov5. |
| 0.2.1  | Fix documentation and other issues, some examples support CV186X, sample/YOLOv5 support SG2042, release new samples GroundingDINO and Qwen1_5, StableDiffusionV1_5 newly support multilize resolution models, Qwen/Llama2/ChatGLM3 add web and multi-session support. tutorial module add blend and stitch examples. |
| 0.2.0  |  Fix documentation and other issues, release application/tutorial modules, release new samples ChatGLM3 and Qwen, add a web ui in SAM, BERT/ByteTrack/C3D support BM1688, YOLOv8 is renamed to YOLOv8_det and add cpp postproces acceleration, optimize auto_test in commonly used samples, upgrade TPU-MLIR installation to pip |
| 0.1.10 | Fix documentation and other issues, add ppYoloe/YOLOv8_seg/StableDiffusionV1.5/SAM, refactor yolact, CenterNet/YOLOX/YOLOv8 support BM1688, YOLOv5/ResNet/PP-OCR/DeepSORT add BM1688 performance statis, WeNet provide C++ cross compile option. |
| 0.1.9	 | Fix documentation and other issues, add segformer/YOLOv7/Llama2, refactor YOLOv34/YOLOv5/ResNet/PP-OCR/DeepSORT/LPRNet/RetinaFace/YOLOv34/WeNet support BM1688, OpenPose postprocess acceleration, chatglm2 support int8/int4 and add compile method in readme.|
| 0.1.8  | Fix documentation and other issues, added BERT/ppYOLOv3/ChatGLM2, refactor YOLOX, added beam search to PP-OCR, added tpu-kernel post-processing acceleration to OpenPose, and updated the SFTP download method.|
| 0.1.7	 | Fix documentation and other issues, some demos support BM1684 mlir, refactor PP-OCR/CenterNet, sail support YOLOv5. |
| 0.1.6	 | Fix documentation and other issues, add ByteTrack/YOLOv5_opt/WeNet samples. |
| 0.1.5	 | Fix documentation and other issues, add DeepSORT sample, refactor ResNet/LPRNet samples. |
| 0.1.4 | Fix documentation and other issues, add C3D and YOLOv8 samples |
| 0.1.3 | Add OpenPose sample, refactor YOLOv5 sample (including supporting arm PCIe, supporting TPU-MLIR to compile BM1684X model, using ffmpeg component to replace opencv decoding, etc.) |
| 0.1.2 | Fix documentation and other issues, refactor SSD related samples, LPRNet/cpp/lprnet_bmcv use ffmpeg component to replace opencv decoding |
| 0.1.1 | Fix documentation and other issues, refactor LPRNet/cpp/lprnet_bmcv with BMNN related classes | 0.1.0 | Fix documentation and other issues, refactor LPRNet/cpp/lprnet_bmcv with BMNN related classes.
| 0.1.0 | Provide LPRNet and other 10 samples, support BM1684X (x86 PCIe, SoC), BM1684 (x86 PCIe, SoC) |

## Environment dependencies
SOPHON-DEMO mainly depends on TPU-MLIR, LIBSOPHON, SOPHON-FFMPEG, SOPHON-OPENCV, SOPHON-SAIL, for BM1684/BM1684X SOPHONSDK, version requirements are as follows:  
|SOPHON-DEMO|TPU-MLIR  |LIBSOPHON|SOPHON-FFMPEG|SOPHON-OPENCV|SOPHON-SAIL| SOPHONSDK   |
|-------- |------------|---------|---------    |----------   | ------    | --------  |
| 0.3.13 | >=1.15      | >=0.5.0 | >=0.7.3     | >=0.7.3     | >=3.8.0   | >=v24.04.01|
| 0.3.12 | >=1.15      | >=0.5.0 | >=0.7.3     | >=0.7.3     | >=3.8.0   | >=v24.04.01|
| 0.3.11 | >=1.15      | >=0.5.0 | >=0.7.3     | >=0.7.3     | >=3.8.0   | >=v24.04.01|
| 0.3.10 | >=1.15      | >=0.5.0 | >=0.7.3     | >=0.7.3     | >=3.8.0   | >=v24.04.01|
| 0.3.9  | >=1.15      | >=0.5.0 | >=0.7.3     | >=0.7.3     | >=3.8.0   | >=v24.04.01|
| 0.3.8  | >=1.15      | >=0.5.0 | >=0.7.3     | >=0.7.3     | >=3.8.0   | >=v24.04.01|
| 0.3.7  | >=1.15      | >=0.5.0 | >=0.7.3     | >=0.7.3     | >=3.8.0   | >=v24.04.01|
| 0.3.6  | >=1.15      | >=0.5.0 | >=0.7.3     | >=0.7.3     | >=3.8.0   | >=v24.04.01|
| 0.3.5  | >=1.15      | >=0.5.0 | >=0.7.3     | >=0.7.3     | >=3.8.0   | >=v24.04.01|
| 0.3.4  | >=1.15      | >=0.5.0 | >=0.7.3     | >=0.7.3     | >=3.8.0   | >=v24.04.01|
| 0.3.3  | >=1.15      | >=0.5.0 | >=0.7.3     | >=0.7.3     | >=3.8.0   | >=v24.04.01|
| 0.3.2  | >=1.15      | >=0.5.0 | >=0.7.3     | >=0.7.3     | >=3.8.0   | >=v24.04.01|
| 0.3.1  | >=1.15      | >=0.5.0 | >=0.7.3     | >=0.7.3     | >=3.8.0   | >=v24.04.01|
| 0.3.0  | >=1.15      | >=0.5.0 | >=0.7.3     | >=0.7.3     | >=3.8.0   | >=v24.04.01|
| 0.2.10 | >=1.15      | >=0.5.0 | >=0.7.3     | >=0.7.3     | >=3.8.0   | >=v24.04.01|
| 0.2.9  | >=1.15      | >=0.5.0 | >=0.7.3     | >=0.7.3     | >=3.8.0   | >=v24.04.01|
| 0.2.8  | >=1.10      | >=0.5.0 | >=0.7.3     | >=0.7.3     | >=3.8.0   | >=v24.04.01|
| 0.2.7  | >=1.10      | >=0.5.0 | >=0.7.3     | >=0.7.3     | >=3.8.0   | >=v24.04.01|
| 0.2.6  | >=1.10      | >=0.5.0 | >=0.7.3     | >=0.7.3     | >=3.8.0   | >=v24.04.01|
| 0.2.5  | >=1.9       | >=0.5.0 | >=0.7.3     | >=0.7.3     | >=3.7.0   | >=v24.04.01|
| 0.2.4  | >=1.9       | >=0.5.0 | >=0.7.3     | >=0.7.3     | >=3.7.0   | >=v24.04.01|
| 0.2.3  | >=1.8       | >=0.5.0 | >=0.7.3     | >=0.7.3     | >=3.7.0   | >=v24.04.01|
| 0.2.2  | >=1.8       | >=0.5.0 | >=0.7.3     | >=0.7.3     | >=3.7.0   | >=v23.10.01|
| 0.2.1  | >=1.7       | >=0.5.0 | >=0.7.3     | >=0.7.3     | >=3.7.0   | >=v23.10.01|
| 0.2.0  | >=1.6       | >=0.5.0 | >=0.7.3     | >=0.7.3     | >=3.7.0   | >=v23.10.01|
| 0.1.10 | >=1.2.2     | >=0.4.6 | >=0.6.0     | >=0.6.0     | >=3.7.0   | >=v23.07.01|
| 0.1.9  | >=1.2.2     | >=0.4.6 | >=0.6.0     | >=0.6.0     | >=3.7.0   | >=v23.07.01|
| 0.1.8  | >=1.2.2     | >=0.4.6 | >=0.6.0     | >=0.6.0     | >=3.6.0   | >=v23.07.01|
| 0.1.7  | >=1.2.2     | >=0.4.6 | >=0.6.0     | >=0.6.0     | >=3.6.0   | >=v23.07.01|
| 0.1.6  | >=0.9.9     | >=0.4.6 | >=0.6.0     | >=0.6.0     | >=3.4.0   | >=v23.05.01|
| 0.1.5  | >=0.9.9     | >=0.4.6 | >=0.6.0     | >=0.6.0     | >=3.4.0   | >=v23.03.01|
| 0.1.4  | >=0.7.1     | >=0.4.4 | >=0.5.1     | >=0.5.1     | >=3.3.0   | >=v22.12.01|
| 0.1.3  | >=0.7.1     | >=0.4.4 | >=0.5.1     | >=0.5.1     | >=3.3.0   |    -      |
| 0.1.2  | Not support | >=0.4.3 | >=0.5.0     | >=0.5.0     | >=3.2.0   |    -      |
| 0.1.1  | Not support | >=0.4.2 | >=0.4.0     | >=0.4.0     | >=3.1.0   |    -      |
| 0.1.0  | Not support | >=0.3.0 | >=0.2.4     | >=0.2.4     | >=3.1.0   |    -      |

For BM1688/CV186AH SOPHONSDK, version requirements are as follows:  
|SOPHON-DEMO|TPU-MLIR  |LIBSOPHON|SOPHON-FFMPEG|SOPHON-OPENCV|SOPHON-SAIL| SOPHONSDK   |
|-------- |------------|---------|---------    |----------   | ------    | --------  |
| 0.3.13 | >=1.15      | >=0.4.9 | >=1.7.0     | >=1.7.0     | >=3.8.0   | >=v1.7.0  |
| 0.3.12 | >=1.15      | >=0.4.9 | >=1.7.0     | >=1.7.0     | >=3.8.0   | >=v1.7.0  |
| 0.3.11 | >=1.15      | >=0.4.9 | >=1.7.0     | >=1.7.0     | >=3.8.0   | >=v1.7.0  |
| 0.3.10 | >=1.15      | >=0.4.9 | >=1.7.0     | >=1.7.0     | >=3.8.0   | >=v1.7.0  |
| 0.3.9  | >=1.15      | >=0.4.9 | >=1.7.0     | >=1.7.0     | >=3.8.0   | >=v1.7.0  |
| 0.3.8  | >=1.15      | >=0.4.9 | >=1.7.0     | >=1.7.0     | >=3.8.0   | >=v1.7.0  |
| 0.3.7  | >=1.15      | >=0.4.9 | >=1.7.0     | >=1.7.0     | >=3.8.0   | >=v1.7.0  |
| 0.3.6  | >=1.15      | >=0.4.9 | >=1.7.0     | >=1.7.0     | >=3.8.0   | >=v1.7.0  |
| 0.3.5  | >=1.15      | >=0.4.9 | >=1.7.0     | >=1.7.0     | >=3.8.0   | >=v1.7.0  |
| 0.3.4  | >=1.15      | >=0.4.9 | >=1.7.0     | >=1.7.0     | >=3.8.0   | >=v1.7.0  |
| 0.3.3  | >=1.15      | >=0.4.9 | >=1.7.0     | >=1.7.0     | >=3.8.0   | >=v1.7.0  |
| 0.3.2  | >=1.15      | >=0.4.9 | >=1.7.0     | >=1.7.0     | >=3.8.0   | >=v1.7.0  |
| 0.3.1  | >=1.15      | >=0.4.9 | >=1.7.0     | >=1.7.0     | >=3.8.0   | >=v1.7.0  |
| 0.3.0  | >=1.15      | >=0.4.9 | >=1.7.0     | >=1.7.0     | >=3.8.0   | >=v1.7.0  |
| 0.2.10 | >=1.15      | >=0.4.9 | >=1.7.0     | >=1.7.0     | >=3.8.0   | >=v1.7.0  |
| 0.2.9  | >=1.15      | >=0.4.9 | >=1.7.0     | >=1.7.0     | >=3.8.0   | >=v1.7.0  |
| 0.2.8  | >=1.10      | >=0.4.9 | >=1.7.0     | >=1.7.0     | >=3.8.0   | >=v1.7.0  |
| 0.2.7  | >=1.10      | >=0.4.9 | >=1.7.0     | >=1.7.0     | >=3.8.0   | >=v1.7.0  |
| 0.2.6  | >=1.10      | >=0.4.9 | >=1.7.0     | >=1.7.0     | >=3.8.0   | >=v1.7.0  |
| 0.2.5  | >=1.9       | >=0.4.9 | >=1.7.0     | >=1.7.0     | >=3.8.0   | >=v1.7.0  |
| 0.2.4  | >=1.9       | >=0.4.9 | >=1.7.0     | >=1.7.0     | >=3.8.0   | >=v1.7.0  |
| 0.2.3  | >=1.8       | >=0.4.9 | >=1.7.0     | >=1.7.0     | >=3.8.0   | >=v1.7.0  |
| 0.2.2  | >=1.8       | >=0.4.9 | >=1.6.0     | >=1.6.0     | >=3.8.0   | >=v1.6.0  |
| 0.2.1  | >=1.7       | >=0.4.9 | >=1.5.0     | >=1.5.0     | >=3.8.0   | >=v1.5.0  |
| 0.2.0  | >=1.6       | >=0.4.9 | >=1.5.0     | >=1.5.0     | >=3.7.0   | >=v1.5.0  |

> **Note**: 
> 1. The version requirements may vary from sample to sample, depending on the README of the routine, and other third-party libraries may need to be installed.
> 2. SDK for BM1688(CV186X) is not the same as BM1684/BM1684X, it is distinguished on our official site, please pay attention.

## Technical Data

Please get the related documents, materials and video tutorials through [Technical Materials](https://developer.sophgo.com/site/index.html) on the official website of SOPHGO.

## Community

The SOPHGO community encourages developers to communicate and learn together. Developers can communicate and learn through the following channels.

SOPHGO community website: https://www.sophgo.com/

SOPHGO Developer Forum: https://developer.sophgo.com/forum/index.html


## Contribution

Contributions are welcome. For more details, please refer to our [Contributor Wiki](./CONTRIBUTING_EN.md).

## License
[Apache License 2.0](./LICENSE)