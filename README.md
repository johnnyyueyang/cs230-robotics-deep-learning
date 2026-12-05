[![EgoVerse training examples, followed by robot success and failure. Click to watch the full-resolution video.](egoverse_final/media/readme_demo.gif)](egoverse_final/media/final_demo.mp4)

[Watch the full-resolution video](egoverse_final/media/final_demo.mp4) · [Video credits](egoverse_final/media/CREDITS.txt)

# What helps a robot place an object when its destination moves?

This Stanford CS230 project tests how much a robot gains from observing the first half of a human movement and from locating a moved bin with a camera. We learn transport motion from EgoVerse hand tracks. We then test the learned motion and camera-based goal updates in a contact simulation of a Franka robot arm.

## Reproduce the study

Clone this repository and install NumPy in Python 3.11. Run:

```shell
python reproduce.py --output run
cd run/egoverse_final
```

The bootstrap verifies the saved human data and model weights. It unpacks the runnable source archive and joins checksum-verified camera-data shards into the original arrays. The revised study includes 4,800 corrected training images and 960 validation images in addition to the original calibration data. Use `python reproduce.py --output path/to/empty/directory` to choose a separate working tree. The unpacked `egoverse_final/README.md` documents the training entry points. The package includes frozen scene definitions and held-out predictions. Isaac Sim 4.5 uses a separate Python 3.10 environment.

The method compares two neural motion architectures with a straight path from the last observed hand position to the goal. It also compares learned bin localization with classical color segmentation. All derived human data retain the EgoVerse source license, Creative Commons Attribution-ShareAlike 4.0. The MIT license in this repository applies to the code. The NVIDIA simulator and robot asset are obtained from their respective official distributions.

[EgoVerse dataset and paper](https://egoverse.ai/)

The revised paper is in [egoverse_final/report/main.pdf](egoverse_final/report/main.pdf). Its main text uses five pages of the supplied CS230 template. The [Overleaf archive](egoverse_final_overleaf.zip) includes the exact style and the figures. The [supplementary video](egoverse_final/media/final_demo.mp4) begins with actual human training footage, then shows the final model's success and failure. The looping preview above preserves the full 28.5-second sequence at reduced resolution.

Explore [motion learning](egoverse_final/src/learning), [camera estimation](egoverse_final/src/vision), and [Isaac simulation](egoverse_final/src/sim). The complete result comparisons are indexed in [the study guide](egoverse_final/README.md).
