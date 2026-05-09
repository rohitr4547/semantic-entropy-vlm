# Sample Outputs - Hallucination Examples

COCO val2017 images used as qualitative examples in the paper and slides.

| File | Entropy | Clusters | Label | What happens |
|---|---|---|---|---|
| `toilet_confident.jpg` | H=0.00 | 1 | Low entropy ✓ | All 8 captions agree: "glitter toilet" |
| `fish_chaos.jpg` | H=2.92 | 8 | High entropy 🔴 | 8 meanings: reef / aquarium / cactus / lettuce... |
| `dog_shadow.jpg` | H=2.55 | 6 | High entropy 🔴 | Dog? Shadow? Frisbee? All of the above. |
| `vase_madness.jpg` | H=2.74 | 7 | High entropy 🔴 | Face? Flowers? Christmas? Yes. |
| `woman_chaos.jpg` | H=2.70 | 7 | High entropy 🔴 | Same woman: 7 different stories |
| `woman_laptop.jpg` | H=2.63 | 7 | High entropy 🔴 | Laptop / phone / TV / tree |
| `microwave.jpg` | H=0.20 | 2 | **False negative ⚠️** | Low entropy, NOT flagged — but caption says "kitchen islands are in style" |
| `surfer.jpg` | H=0.00 | 1 | Low entropy ✓ | Confident and correct |

Images are from MS COCO val2017 (CC BY 4.0).
